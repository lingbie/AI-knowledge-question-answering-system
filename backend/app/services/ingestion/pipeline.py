"""文档入库流水线（Day 10 入库串联；Day 14 自动向量建库；Day 17 自动 BM25 建库）

上传 -> 解析 -> 清洗 -> Chunk -> 入库 -> Embedding + Qdrant 向量建库 + BM25 稀疏索引，
串联为可被 FastAPI BackgroundTasks 调用的任务。后台任务运行在请求响应之后，
请求级 DB 会话已关闭，因此这里自建独立会话。

BM25 为知识库级索引（IDF 依赖全库语料），故文档级入库后按 kb_id 整库重建。
同时提供 reindex_kb_task：知识库级重建索引（重建 BM25 -> 删旧向量 -> 重新编码写入）。
两类任务都会把进度写入 Redis（index_status），并在成功后递增 kb.version 使 QA 缓存失效，
同时走 versioning.bump_version 留下一条版本流水（谁、因何、从 vN 到 vN+1）。

阶段顺序：先 BM25 后向量。BM25 仅依赖本地 jieba、几乎不会失败，若把它放在向量之后，
一旦 Embedding/Qdrant 异常就会连带 BM25 也没建，两路召回同时为空会触发硬拒答、导致全量误拒。
"""
from __future__ import annotations

import logging

from app.core.database import SessionLocal
from app.models import Document, KnowledgeBase
from app.services.ingestion.chunker import run_chunking
from app.services.retrieval import index_status
from app.services.retrieval.bm25_retriever import build_bm25_index
from app.services.retrieval.index_builder import index_document_chunks, index_kb
from app.services.ingestion.versioning import bump_version

logger = logging.getLogger(__name__)


def process_document(document_id: int, operator_id: int | None = None) -> None:
    """后台任务入口：对指定文档执行 解析->清洗->切分->入库->向量建库 全流程。

    - 自建 SessionLocal（不复用请求会话）
    - run_chunking 内部已处理切分状态流转：processing -> completed / failed
    - 切分成功后自动触发 BM25 稀疏索引 + Embedding/Qdrant 向量建库，进度写入 Redis
    - BM25 与向量两阶段各自独立容错：向量失败不影响已建好的关键词索引
    - 建库失败不影响已入库的 chunks（文档仍为 completed），仅在 Redis 标记 failed
    - 任何异常都被吞掉并记录，避免 BackgroundTasks 抛出未捕获异常

    operator_id 由上传接口传入（后台任务无请求上下文），用于版本流水的操作者归属。
    """
    db = SessionLocal()
    try:
        doc = db.get(Document, document_id)
        if doc is None:
            logger.warning("后台入库跳过：文档不存在 document_id=%s", document_id)
            return

        chunks = run_chunking(db, doc)
        n_parent = sum(1 for c in chunks if c.chunk_type == "parent")
        n_child = len(chunks) - n_parent
        logger.info(
            "文档切分完成 document_id=%s，parent=%d / child=%d", document_id, n_parent, n_child
        )

        db.refresh(doc)
        kb_id = doc.kb_id
        filename = doc.filename
        if doc.status != "completed":
            # 切分阶段已置 failed，这里仅登记索引状态
            index_status.set_doc_status(
                document_id, index_status.FAILED, chunk_count=len(chunks), error="切分未完成"
            )
            return

        # 先建 BM25（本地 jieba，不依赖外部 API），再建向量（Day 17 / Day 14）
        index_status.set_doc_status(document_id, index_status.INDEXING, chunk_count=len(chunks))
        bm25_n = 0
        try:
            # BM25 为知识库级索引（IDF 依赖全库语料），新增文档后按 kb_id 整库重建
            bm25_n = build_bm25_index(db, doc.kb_id)
            bump_version(
                db,
                kb_id,
                action="document_add",
                detail=f"新增文档「{filename}」：切片 {n_parent} 父块 / {n_child} 子块，BM25 索引 {bm25_n} 条",
                operator_id=operator_id,
                document_id=document_id,
            )
        except Exception:  # noqa: BLE001
            logger.exception("BM25 索引重建失败 kb_id=%s", doc.kb_id)

        try:
            written = index_document_chunks(db, document_id)
            index_status.set_doc_status(
                document_id, index_status.COMPLETED, chunk_count=len(chunks), vector_count=written
            )
            logger.info(
                "文档建库完成 document_id=%s，向量=%d，BM25 chunk=%d", document_id, written, bm25_n
            )
        except Exception:  # noqa: BLE001
            logger.exception("文档向量建库失败 document_id=%s", document_id)
            index_status.set_doc_status(
                document_id,
                index_status.FAILED,
                chunk_count=len(chunks),
                error=f"向量建库失败（BM25 已建 {bm25_n} 条）",
            )
    except Exception:  # noqa: BLE001
        # run_chunking 失败时已把状态置为 failed，这里仅记录并登记索引状态
        logger.exception("文档入库失败 document_id=%s", document_id)
        index_status.set_doc_status(document_id, index_status.FAILED, error="入库异常")
    finally:
        db.close()


def reindex_kb_task(kb_id: int, operator_id: int | None = None) -> None:
    """后台任务：重建整个知识库的索引（先 BM25，再删旧向量重新编码写入）。

    由 POST /api/kb/{kb_id}/reindex 触发；进度写入 Redis，成功后递增 kb.version 并记版本流水。
    BM25 与向量阶段独立容错：向量异常时仍保留已重建的关键词索引。
    """
    db = SessionLocal()
    try:
        kb = db.get(KnowledgeBase, kb_id)
        if kb is None:
            logger.warning("重建索引跳过：知识库不存在 kb_id=%s", kb_id)
            index_status.set_kb_status(kb_id, index_status.FAILED, error="知识库不存在")
            return

        doc_count = db.query(Document).filter(Document.kb_id == kb_id).count()
        index_status.set_kb_status(kb_id, index_status.INDEXING, doc_count=doc_count)

        bm25_n = 0
        try:
            bm25_n = build_bm25_index(db, kb_id)  # 先同步重建 BM25 稀疏索引
            bump_version(
                db,
                kb_id,
                action="reindex",
                detail=f"重建索引：文档 {doc_count} 个，BM25 索引 {bm25_n} 条",
                operator_id=operator_id,
            )
        except Exception:  # noqa: BLE001
            logger.exception("BM25 索引重建失败 kb_id=%s", kb_id)

        try:
            total = index_kb(db, kb_id, reindex=True)
        except Exception:  # noqa: BLE001
            logger.exception("向量重建失败 kb_id=%s", kb_id)
            index_status.set_kb_status(
                kb_id, index_status.FAILED, error=f"向量重建异常（BM25 已建 {bm25_n} 条）"
            )
            return

        index_status.set_kb_status(
            kb_id, index_status.COMPLETED, total_vectors=total, doc_count=doc_count
        )
        logger.info(
            "知识库重建索引完成 kb_id=%s，写入向量=%d，BM25 chunk=%d", kb_id, total, bm25_n
        )
    except Exception:  # noqa: BLE001
        logger.exception("知识库重建索引失败 kb_id=%s", kb_id)
        index_status.set_kb_status(kb_id, index_status.FAILED, error="重建异常")
    finally:
        db.close()
