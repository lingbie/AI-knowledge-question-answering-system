"""向量建库（Day 12）

读取 document_chunks -> 调用 Embedding 批量编码 -> 写入 Qdrant -> 回填 vector_point_id。
供建库脚本（scripts/build_vector_index.py）与文档入库后自动索引（Day 14）复用。

容错策略：编码按 batch 进行，单 batch 失败则降级逐条重试，仍失败的条目跳过（返回 None），
保证个别异常 chunk（如超出模型上限的 OCR 代码/公式乱码）不会拖垮整库建库。

point_id 采用 UUID（与 document_chunks.vector_point_id 字段类型/注释一致）：
- 首次建库为每个 chunk 生成 UUID 并回填
- 已建过库的 chunk 复用其 UUID，upsert 天然覆盖（幂等）
- reindex 时先按 document_id 删除旧向量并清空 UUID，再全部重建
"""
from __future__ import annotations

import logging
import uuid

from qdrant_client.models import PointStruct
from sqlalchemy.orm import Session
from sqlalchemy.orm.exc import StaleDataError

from app.models import Document, DocumentChunk
from app.services.retrieval.embedding import MAX_BATCH_SIZE, EmbeddingService
from app.services.retrieval.qdrant_service import QdrantService

logger = logging.getLogger(__name__)


def _encode_safely(
    embedding: EmbeddingService, texts: list[str]
) -> list[list[float] | None]:
    """分批编码：单批失败则逐条重试，仍失败的条目返回 None（与输入位置一一对应）。

    EmbeddingService.encode 内部失败会抛 EmbeddingError，若直接向上冒落，
    一条坏 chunk 就会让整库零向量（进而 BM25 也没建、导致全量误拒答）。
    """
    size = max(1, int(getattr(embedding, "max_batch", MAX_BATCH_SIZE) or MAX_BATCH_SIZE))
    out: list[list[float] | None] = [None] * len(texts)
    for start in range(0, len(texts), size):
        batch = texts[start : start + size]
        try:
            vecs = embedding.encode(batch)
            out[start : start + len(batch)] = list(vecs[: len(batch)])
            continue
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "embedding 批量编码失败（起=%d 条数=%d），降级逐条重试：%s", start, len(batch), exc
            )
        for j, text in enumerate(batch):
            try:
                out[start + j] = embedding.encode([text])[0]
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "跳过无法编码的文本（序号=%d 长度=%d）：%s", start + j, len(text or ""), exc
                )
    return out


def _build_payload(chunk: DocumentChunk, kb_id: int) -> dict:
    """构造 Qdrant point 的 payload（chunk_type=parent 不建向量，parent_chunk_id 供追溯）。"""
    return {
        "kb_id": kb_id,
        "document_id": chunk.document_id,
        "chunk_id": chunk.id,
        "parent_chunk_id": chunk.parent_chunk_id,
        "chunk_no": chunk.chunk_no,
        "page_no": chunk.page_no,
        "section_title": chunk.section_title,
        "content": chunk.content,
    }


def index_document_chunks(
    db: Session,
    document_id: int,
    *,
    reindex: bool = False,
    embedding: EmbeddingService | None = None,
    qdrant: QdrantService | None = None,
) -> int:
    """对单个文档的全部 child chunk 建向量索引，返回写入的向量数。

    - 父子双层（P0-1）：仅 chunk_type=child 参与向量建库，parent 不编码不写 Qdrant
      （存量单层 chunk 迁移后均为 child，行为与单层时代一致）
    - reindex=True：先删除该文档旧向量并清空 vector_point_id，再全部重建
    - 编码走 batch（EmbeddingService 内部按 <=32 自动分批，顺序与输入一致）
    - 单条编码失败只跳过该 chunk，不中断整文档建库
    - 成功后回填 document_chunks.vector_point_id 并提交事务
    """
    embedding = embedding or EmbeddingService()
    qdrant = qdrant or QdrantService()

    doc = db.get(Document, document_id)
    if doc is None:
        raise ValueError(f"文档不存在 document_id={document_id}")
    kb_id = doc.kb_id

    chunks = (
        db.query(DocumentChunk)
        .filter(
            DocumentChunk.document_id == document_id,
            DocumentChunk.chunk_type == "child",
        )
        .order_by(DocumentChunk.chunk_no)
        .all()
    )
    if not chunks:
        logger.warning("文档无 chunk，跳过建库 document_id=%s", document_id)
        return 0

    if reindex:
        qdrant.delete_by_document_id(document_id)
        for c in chunks:
            c.vector_point_id = None

    # 为每个 chunk 确定 point_id（复用已有 UUID 或新建）
    for c in chunks:
        if not c.vector_point_id:
            c.vector_point_id = str(uuid.uuid4())

    # 批量编码（失败降级逐条、仍失败则置 None 跳过）
    vectors = _encode_safely(embedding, [c.content for c in chunks])

    # 编码耗时较长（外部 API），期间文档可能已被用户删除（级联清 chunks）：
    # 绕过会话缓存重查一次，文档已不存在则放弃写入，避免孤儿向量与 StaleDataError
    if db.query(Document.id).filter(Document.id == document_id).first() is None:
        db.rollback()
        logger.warning("文档建库期间已被删除，跳过向量写入 document_id=%s", document_id)
        return 0

    pairs = [(c, vec) for c, vec in zip(chunks, vectors) if vec is not None]
    skipped = len(chunks) - len(pairs)
    if skipped:
        logger.warning(
            "文档建库跳过 %d 个无法编码的 chunk document_id=%s（BM25 仍覆盖这些片段）",
            skipped, document_id,
        )
        # 未写入向量的 chunk 不能残留 UUID，否则库里挂着指向不存在点的 id
        encoded = {c.id for c, _ in pairs}
        for c in chunks:
            if c.id not in encoded:
                c.vector_point_id = None

    points = [
        PointStruct(id=c.vector_point_id, vector=vec, payload=_build_payload(c, kb_id))
        for c, vec in pairs
    ]
    written = qdrant.upsert_vectors(points) if points else 0

    # 回填 vector_point_id（文档若在 upsert 后、提交前被删除，chunk 行已不存在，
    # 提交会抛 StaleDataError：回滚放弃回填即可，upsert 的少量向量会被删除接口的
    # delete_by_document_id 兜底清掉）
    try:
        db.commit()
    except StaleDataError:
        db.rollback()
        logger.warning("回填 vector_point_id 时文档已被删除，放弃回填 document_id=%s", document_id)
        return 0
    logger.info("文档建库完成 document_id=%s，写入向量=%d", document_id, written)
    return written


def index_kb(
    db: Session,
    kb_id: int,
    *,
    reindex: bool = False,
    embedding: EmbeddingService | None = None,
    qdrant: QdrantService | None = None,
) -> int:
    """对整个知识库的所有文档建向量索引，返回累计写入向量数。

    reindex=True 时先按 kb_id 整体删除旧向量，再逐文档重建（各文档不再单独删）。
    """
    embedding = embedding or EmbeddingService()
    qdrant = qdrant or QdrantService()

    if reindex:
        qdrant.delete_by_kb_id(kb_id)

    doc_ids = [
        d.id for d in db.query(Document).filter(Document.kb_id == kb_id).all()
    ]
    total = 0
    for did in doc_ids:
        # kb 级 reindex 已整体删除，文档级不再重复删（reindex=False）
        total += index_document_chunks(
            db, did, reindex=False, embedding=embedding, qdrant=qdrant
        )
    logger.info("知识库建库完成 kb_id=%s，累计写入向量=%d", kb_id, total)
    return total
