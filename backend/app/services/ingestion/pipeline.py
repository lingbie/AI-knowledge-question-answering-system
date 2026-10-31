"""文档入库流水线（Day 10）

将 上传 -> 解析 -> 清洗 -> Chunk -> 入库 串联为可被 FastAPI BackgroundTasks 调用的任务。
后台任务运行在请求响应之后，请求级 DB 会话已关闭，因此这里自建独立会话。
"""
from __future__ import annotations

import logging

from app.core.database import SessionLocal
from app.models import Document
from app.services.ingestion.chunker import run_chunking

logger = logging.getLogger(__name__)


def process_document(document_id: int) -> None:
    """后台任务入口：对指定文档执行完整入库流程。

    - 自建 SessionLocal（不复用请求会话）
    - run_chunking 内部已处理状态流转：processing -> completed / failed
    - 任何异常都被吞掉并记录，避免 BackgroundTasks 抛出未捕获异常
    """
    db = SessionLocal()
    try:
        doc = db.get(Document, document_id)
        if doc is None:
            logger.warning("后台入库跳过：文档不存在 document_id=%s", document_id)
            return
        chunks = run_chunking(db, doc)
        logger.info("文档入库完成 document_id=%s，chunk 数=%d", document_id, len(chunks))
    except Exception:  # noqa: BLE001
        # run_chunking 失败时已把状态置为 failed，这里仅记录
        logger.exception("文档入库失败 document_id=%s", document_id)
    finally:
        db.close()
