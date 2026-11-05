"""引用溯源服务（Day 28）：把检索证据转为可展示的引用列表

引用数据结构（对齐 Message.citations_json 注释与实施计划）：
    {chunk_id, document_name, page_no, section_title, snippet, relevance_score}

两条来源：
1. 生成时：build_citations(AnswerResult.chunks, doc_names) —— 由 RAG 答案生成阶段调用，
   结果写入 Message.citations_json（Day 29/30 落库），供前端引用卡片直接渲染。
2. 事后还原：citations_from_snapshot(retrieval_logs.results_json) —— 从 Day 24 检索日志快照
   还原引用（final[].document_id 回表 MySQL 解析 filename），用于历史消息未存 citations_json 时兜底。

设计约束（承接 Day 27）：
- RetrievedChunk / Qdrant payload / BM25 meta / 检索日志快照均只存 document_id，无 filename；
  引用的 document_name 必须回表 MySQL Document.filename 解析（缺失时退化为「文档{id}」占位）。
- relevance_score 取 Reranker 精排分（降级时为 RRF 分，量纲不同但仅作展示排序参考）。
- snippet 为证据正文预览（截断），避免整段 chunk 撑大响应体。
"""
from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from app.models import Document, Message, RetrievalLog
from app.services.retrieval.dense_retriever import RetrievedChunk

logger = logging.getLogger(__name__)

SNIPPET_CHARS = 200  # 引用片段预览长度（前端卡片展示用）

# citations 来源标识：stored=消息已存 citations_json；retrieval_log=从检索日志快照还原；none=无
SOURCE_STORED = "stored"
SOURCE_LOG = "retrieval_log"
SOURCE_NONE = "none"


def _fallback_doc_name(document_id: int | None) -> str:
    """文档名缺失时的占位（与 rag_service.build_context 退化策略一致）。"""
    return f"文档{document_id}" if document_id is not None else "未知文档"


def _make_snippet(content: str | None, section_title: str | None, snippet_chars: int) -> str:
    """构造引用片段预览（去除与所属章节标题重复的首行后再截断）。

    PDF / 带标题解析下，切分器会把章节标题作为 chunk 正文首行，同时它又是
    section_title，导致前端引用卡片「章节」与「片段首行」重复。仅当正文确以标题
    起始时才剥离开头标题（标题独占整块、无后续正文时保留原标题）。
    """
    text = content or ""
    title = (section_title or "").strip()
    if title:
        lead = text.lstrip()
        if lead.startswith(title):
            rest = lead[len(title):].lstrip(" \t\r\n\u3000")
            if rest:
                text = rest
    return text[:snippet_chars]


def _resolve_doc_names_by_ids(db: Session | None, doc_ids: set[int]) -> dict[int, str]:
    """批量回表解析 document_id -> filename；db 为空或无有效 id 时返回 {}。"""
    if db is None or not doc_ids:
        return {}
    rows = (
        db.query(Document.id, Document.filename)
        .filter(Document.id.in_(list(doc_ids)))
        .all()
    )
    return {int(rid): name for rid, name in rows}


def build_citations(
    chunks: list[RetrievedChunk],
    doc_names: dict[int, str] | None = None,
    *,
    snippet_chars: int = SNIPPET_CHARS,
) -> list[dict]:
    """由 Top-N 检索证据构造引用列表（生成时调用，结果存 Message.citations_json）。

    - chunks 已按相关性降序（Reranker 精排后），引用保持同序
    - document_name 优先取 doc_names（AnswerResult 已回表解析），缺失退化为「文档{id}」
    - snippet 截断至 snippet_chars；relevance_score 保留 4 位小数
    """
    doc_names = doc_names or {}
    citations: list[dict] = []
    for c in chunks:
        name = doc_names.get(c.document_id) or _fallback_doc_name(c.document_id)
        citations.append(
            {
                "chunk_id": c.chunk_id,
                "document_name": name,
                "page_no": c.page_no,
                "section_title": c.section_title,
                "snippet": _make_snippet(c.content, c.section_title, snippet_chars),
                "relevance_score": round(c.score, 4),
            }
        )
    return citations


def citations_from_snapshot(snapshot: dict | None, db: Session | None = None) -> list[dict]:
    """从检索日志 results_json 快照的 final 数组还原引用（document_id 回表解析文档名）。

    快照 final[] 结构见 retrieval_logger.build_results_snapshot：
        {chunk_id, score, document_id, chunk_no, page_no, section_title, source, preview}
    映射为引用结构：score->relevance_score、preview->snippet、document_id->document_name（回表）。
    """
    if not snapshot:
        return []
    final = snapshot.get("final") or []
    doc_ids = {item.get("document_id") for item in final if item.get("document_id") is not None}
    doc_names = _resolve_doc_names_by_ids(db, doc_ids)
    citations: list[dict] = []
    for item in final:
        doc_id = item.get("document_id")
        name = doc_names.get(doc_id) or _fallback_doc_name(doc_id)
        score = item.get("score")
        citations.append(
            {
                "chunk_id": item.get("chunk_id"),
                "document_name": name,
                "page_no": item.get("page_no"),
                "section_title": item.get("section_title"),
                "snippet": _make_snippet(item.get("preview"), item.get("section_title"), SNIPPET_CHARS),
                "relevance_score": round(score, 4) if isinstance(score, (int, float)) else None,
            }
        )
    return citations


def get_message_citations(db: Session, message: Message) -> tuple[list[dict], str]:
    """取一条消息的引用列表，返回 (citations, source)。

    优先级：
    1. message.citations_json 非 None（生成时已落库，含空列表=拒答无证据）-> source=stored
    2. 否则回退到该消息最新一条检索日志快照还原 -> source=retrieval_log
    3. 都无 -> ([], none)
    """
    if message.citations_json is not None:
        return list(message.citations_json), SOURCE_STORED

    log = (
        db.query(RetrievalLog)
        .filter(RetrievalLog.message_id == message.id)
        .order_by(RetrievalLog.id.desc())
        .first()
    )
    if log is not None and log.results_json:
        return citations_from_snapshot(log.results_json, db), SOURCE_LOG

    return [], SOURCE_NONE
