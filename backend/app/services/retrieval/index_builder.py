"""向量建库（Day 12）

读取 document_chunks -> 调用 Embedding 批量编码 -> 写入 Qdrant -> 回填 vector_point_id。
供建库脚本（scripts/build_vector_index.py）与文档入库后自动索引（Day 14）复用。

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

from app.models import Document, DocumentChunk
from app.services.retrieval.embedding import EmbeddingService
from app.services.retrieval.qdrant_service import QdrantService

logger = logging.getLogger(__name__)


def _build_payload(chunk: DocumentChunk, kb_id: int) -> dict:
    """构造 Qdrant point 的 payload。"""
    return {
        "kb_id": kb_id,
        "document_id": chunk.document_id,
        "chunk_id": chunk.id,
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
    """对单个文档的全部 chunk 建向量索引，返回写入的向量数。

    - reindex=True：先删除该文档旧向量并清空 vector_point_id，再全部重建
    - 编码走 batch（EmbeddingService 内部按 <=32 自动分批，顺序与输入一致）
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
        .filter(DocumentChunk.document_id == document_id)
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

    # 批量编码（返回顺序与 chunks 一致）
    vectors = embedding.encode([c.content for c in chunks])

    points = [
        PointStruct(id=c.vector_point_id, vector=vec, payload=_build_payload(c, kb_id))
        for c, vec in zip(chunks, vectors)
    ]
    written = qdrant.upsert_vectors(points)

    # 回填 vector_point_id
    db.commit()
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
