"""检索日志服务（Day 24）：把一次检索的各阶段结果与延迟落库 retrieval_logs

将 Day 22 RetrievalResult（含 rrf_hits / chunks / 分段延迟 / degraded / top_score）转为
results_json 快照并写入 retrieval_logs 表，供实验分析与论文引用（四阶段架构记忆要求
"检索日志完整记录各阶段结果和延迟"）。

设计：检索（retrieval_pipeline.retrieve）与日志（本模块）解耦——retrieve 是纯函数不碰 DB，
日志需 message_id（问答上下文）。故 Day 24 实现记录能力，Day 26+ 问答流程创建 Message 后调用
log_retrieval(db, message_id=..., query=..., result=...) 完成集成。

results_json 只存摘要与 content 预览（前 N 字符），避免快照过大撑爆行存储。
"""
from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from app.models import RetrievalLog
from app.services.retrieval.retrieval_pipeline import RetrievalResult

logger = logging.getLogger(__name__)

_PREVIEW_CHARS = 100  # results_json 中 content 预览长度
_QUERY_MAX = 500      # 对齐 RetrievalLog.query 的 String(500)


def build_results_snapshot(result: RetrievalResult, *, preview_chars: int = _PREVIEW_CHARS) -> dict:
    """把 RetrievalResult 转为 results_json 快照（各阶段结果摘要 + 分段延迟 + 降级标志）。

    - final：Reranker 精排后的 Top-N 证据（chunk_id/score/元数据/content 预览）
    - rrf_chunk_ids：RRF Top-M 候选的 chunk_id 列表（Reranker 的输入）
    - latency：hybrid / rerank / total 分段延迟（ms）
    - degraded / top_score：降级标志与最终首条相关分（Day 29 拒答参考）
    """
    final = [
        {
            "chunk_id": c.chunk_id,
            "score": round(c.score, 4),
            "document_id": c.document_id,
            "chunk_no": c.chunk_no,
            "page_no": c.page_no,
            "section_title": c.section_title,
            "source": c.source,
            "preview": (c.content or "")[:preview_chars],
        }
        for c in result.chunks
    ]
    return {
        "final_count": len(result.chunks),
        "final": final,
        "rrf_count": len(result.rrf_hits),
        "rrf_chunk_ids": [c.chunk_id for c in result.rrf_hits],
        "latency": {
            "hybrid_ms": round(result.hybrid_ms, 1),
            "rerank_ms": round(result.rerank_ms, 1),
            "total_ms": round(result.total_ms, 1),
        },
        "degraded": result.degraded,
        "top_score": round(result.top_score, 4) if result.top_score is not None else None,
    }


def log_retrieval(
    db: Session,
    *,
    message_id: int,
    query: str,
    result: RetrievalResult,
    retriever_type: str = "hybrid_rerank",
) -> RetrievalLog:
    """把一次检索的 RetrievalResult 写入 retrieval_logs（关联 message_id），返回持久化对象。

    - retriever_type 默认 "hybrid_rerank"（Day 22 完整链路）；降级信息记在 results_json.degraded
    - latency_ms 取端到端 total_ms；query 截断至 String(500)
    - 由调用方（Day 26+ 问答流程）持有 db session 并保证 message 已存在
    """
    log = RetrievalLog(
        message_id=message_id,
        query=(query or "")[:_QUERY_MAX],
        retriever_type=retriever_type,
        results_json=build_results_snapshot(result),
        latency_ms=int(round(result.total_ms)),
    )
    db.add(log)
    db.commit()
    db.refresh(log)
    logger.info(
        "检索日志已记录 log_id=%s message_id=%s type=%s latency=%dms final=%d degraded=%s",
        log.id, message_id, retriever_type, log.latency_ms or 0,
        len(result.chunks), result.degraded,
    )
    return log
