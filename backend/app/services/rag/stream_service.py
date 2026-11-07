"""SSE 流式答案生成（Day 29）：检索 -> 拒答判定 -> 流式生成 -> 引用 -> 统计

串联 Day 22 检索管道、Day 27 RAG Prompt、Day 28 引用构造、Day 26 LLM 流式接口，产出可流式
消费的「事件」序列（供 api/chat.py 经 sse-starlette 下发）。每个事件为 {"event", "data"}：

- status    ：阶段进度（retrieving / retrieved / generating / error），前端显示状态消息
- token     ：答案内容增量（逐段），前端打字机拼接
- citations ：引用列表（Day 28 build_citations 结构），前端渲染引用卡片
- done      ：结束统计（refused / 证据数 / 引用数 / top_score / degraded / 分段延迟 / 字符数）

两层拒答（refusal.py）：
- 硬拒答：无证据或精排成功但 top_score<阈值 -> 直接下发 REFUSAL_TEXT token + 空 citations +
  done(refused=True, reason)，短路不调 LLM。
- 软拒答：正常流式后，对拼接出的完整答案做拒答标志检测，done 事件回填 refused。

持久化（缺陷修复）：本模块仍只负责生成事件；会话/消息落库与 QA 缓存由上层编排
chat_service.ask_stream() 完成。传入 message_id 时，本模块会把本次检索写入 retrieval_logs
（与 Day 30 generate_answer 同语义：日志失败不阻断问答）。
llm / dense_retriever / reranker / db 均可注入（测试用 mock 与独立 collection）。
"""
from __future__ import annotations

import logging
import time
from typing import Iterator

from sqlalchemy.orm import Session

from app.core.config import settings
from app.services.llm.siliconflow_service import LLMService
from app.services.rag.citation_service import build_citations
from app.services.rag.rag_service import (
    _resolve_doc_names,
    build_context,
    build_rag_messages,
)
from app.services.rag.refusal import REFUSAL_TEXT, is_refusal_answer, should_hard_refuse
from app.services.rerank.reranker_service import RerankerService
from app.services.retrieval.dense_retriever import DenseRetriever
from app.services.retrieval.retrieval_logger import log_retrieval
from app.services.retrieval.retrieval_pipeline import retrieve

logger = logging.getLogger(__name__)

_default_llm = LLMService()


def _ev(event: str, data) -> dict:
    """构造一个流式事件（供 SSE 层序列化为 data JSON）。"""
    return {"event": event, "data": data}


def answer_stream(
    query: str,
    kb_id: int | None = None,
    *,
    db: Session | None = None,
    llm: LLMService | None = None,
    dense_retriever: DenseRetriever | None = None,
    reranker: RerankerService | None = None,
    top_n: int | None = None,
    message_id: int | None = None,
) -> Iterator[dict]:
    """RAG 流式答案生成：yield {"event", "data"} 序列（status/token/citations/done）。

    message_id 非空且 db 非空时，将本次检索各阶段结果落 retrieval_logs（关联该 assistant 消息）。
    """
    query = (query or "").strip()
    if not query:
        yield _ev("token", REFUSAL_TEXT)
        yield _ev("citations", [])
        yield _ev("done", {"refused": True, "reason": "empty_query", "evidence_count": 0})
        return

    # 阶段一：检索
    yield _ev("status", {"stage": "retrieving", "message": "正在检索知识库…"})
    retrieval = retrieve(
        query, kb_id, dense_retriever=dense_retriever, reranker=reranker, top_n=top_n
    )
    chunks = retrieval.chunks
    # 检索日志（与 generate_answer 同序：拒答判定之前记录，拒答的检索过程同样可分析）
    if message_id is not None and db is not None:
        try:
            log_retrieval(db, message_id=message_id, query=query, result=retrieval)
        except Exception:  # noqa: BLE001 - 日志失败不阻断问答
            logger.warning("SSE 检索日志写入失败 message_id=%s", message_id, exc_info=True)
    yield _ev("status", {
        "stage": "retrieved",
        "evidence_count": len(chunks),
        "degraded": retrieval.degraded,
        "top_score": retrieval.top_score,
        "retrieval_ms": round(retrieval.total_ms, 1),
    })

    # 第一层 硬拒答：无证据 / 精排成功但 top_score 过低 -> 直接拒答，不调 LLM
    if should_hard_refuse(retrieval, settings.REFUSAL_TOP_SCORE_THRESHOLD):
        reason = "no_evidence" if not chunks else "low_score"
        logger.info(
            "SSE 硬拒答 query=%r kb_id=%s reason=%s 证据=%d top_score=%s degraded=%s",
            query, kb_id, reason, len(chunks), retrieval.top_score, retrieval.degraded,
        )
        yield _ev("token", REFUSAL_TEXT)
        yield _ev("citations", [])
        yield _ev("done", {
            "refused": True,
            "reason": reason,
            "evidence_count": 0,
            "top_score": retrieval.top_score,
            "degraded": retrieval.degraded,
        })
        return

    # 证据就绪：解析文档名 + 构造引用（供 citations 事件）
    doc_names = _resolve_doc_names(db, chunks)
    citations = build_citations(chunks, doc_names)

    # 阶段二：流式生成
    yield _ev("status", {"stage": "generating", "message": "正在生成答案…"})
    context = build_context(chunks, doc_names)
    messages = build_rag_messages(query, context)
    svc = llm or _default_llm

    parts: list[str] = []
    t0 = time.perf_counter()
    try:
        for piece in svc.stream(messages):
            parts.append(piece)
            yield _ev("token", piece)
    except Exception as exc:  # noqa: BLE001 - 流式中断/网络异常：下发错误状态并收尾
        llm_ms = (time.perf_counter() - t0) * 1000
        logger.warning("SSE 流式生成中断 query=%r kb_id=%s: %s", query, kb_id, exc)
        yield _ev("status", {"stage": "error", "message": "生成中断，请稍后重试"})
        yield _ev("citations", citations)
        yield _ev("done", {
            "refused": False,
            "error": True,
            "evidence_count": len(chunks),
            "citations_count": len(citations),
            "retrieval_ms": round(retrieval.total_ms, 1),
            "llm_ms": round(llm_ms, 1),
        })
        return

    llm_ms = (time.perf_counter() - t0) * 1000
    answer = "".join(parts)
    # 第二层 软拒答：对拼接出的完整答案做拒答标志检测
    refused = is_refusal_answer(answer)

    yield _ev("citations", citations)
    yield _ev("done", {
        "refused": refused,
        "answer_chars": len(answer),
        "evidence_count": len(chunks),
        "citations_count": len(citations),
        "top_score": retrieval.top_score,
        "degraded": retrieval.degraded,
        "retrieval_ms": round(retrieval.total_ms, 1),
        "llm_ms": round(llm_ms, 1),
    })
    logger.info(
        "SSE 生成完成 query=%r kb_id=%s 证据=%d 引用=%d refused=%s degraded=%s "
        "检索=%.1fms 生成=%.1fms",
        query, kb_id, len(chunks), len(citations), refused, retrieval.degraded,
        retrieval.total_ms, llm_ms,
    )
