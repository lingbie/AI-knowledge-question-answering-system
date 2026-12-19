"""RAG 答案生成（Day 27）：检索证据 -> Context 组装 -> RAG Prompt -> DeepSeek-V3 生成

串联 Day 22 检索管道（retrieve 四阶段 Top-N 证据）与 Day 26 LLM 服务（DeepSeek-V3），
实现 RAG「检索增强生成」：把 Top-N 证据按相关性格式化注入 Prompt，约束模型只基于证据
作答、按 [文档名-页码] 标注引用、证据不足时拒答，产出可溯源的专业问答答案。

设计要点：
- RAG Prompt 模板：system 定义回答规则（只基于证据 / 引用格式 / 拒答），user 拼装 Context + 问题
- Context 组装：Top-N 证据编号 + 文档名/页码/章节元信息 + 正文；文档名由 document_id 查 MySQL 解析
  （Qdrant payload 与 BM25 meta 均只存 document_id，不含 filename，故引用需回表解析文档名）
- 父子双层 Chunk（加分项 P0-1，已落地）：检索/打分/日志保持在 Child 层口径；答案生成前经
  expand_to_parents 由命中的 Child 回查 Parent，用 Parent 正文组装 Context（同 Parent 多 Child
  命中去重，保留最高分），引用卡片的页码/章节/片段随 Parent；存量单层 chunk（parent_chunk_id
  为 NULL）原样透传，行为与单层时代一致
- 两层拒答（Day 29，见 refusal.py）：硬拒答=无证据或精排成功但 top_score<阈值时短路（不调 LLM）；
  生成后后处理检测模型输出的拒答标志（软拒答）置 refused=True。阈值取保守低值且 degraded=True 时不套用
- generate_answer 编排全链路，返回结构化 AnswerResult（答案 + 证据 + 文档名 + 分数 + 延迟 + Token），
  供 Day 28 引用溯源、Day 29 拒答/SSE、Day 30 会话缓存直接复用
- llm / dense_retriever / reranker 可注入（测试用 mock 与独立 Qdrant collection）
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.dependencies import get_public_kb_ids
from app.models import Document, DocumentChunk
from app.services.llm.siliconflow_service import LLMService
from app.services.rag.refusal import (
    REFUSAL_TEXT,
    is_refusal_answer,
    should_hard_refuse,
)
from app.services.rerank.reranker_service import RerankerService
from app.services.retrieval.dense_retriever import DenseRetriever, RetrievedChunk
from app.services.retrieval.retrieval_logger import log_retrieval
from app.services.retrieval.query_rewriter import contextualize_query
from app.services.retrieval.retrieval_pipeline import RetrievalResult, retrieve

logger = logging.getLogger(__name__)

# RAG system prompt：只基于证据、引用格式 [文档名-页码]、证据不足拒答（Day 27 任务 1）
RAG_SYSTEM_PROMPT = (
    "你是人工智能工程技术专业的知识问答助手。请严格依据用户提供的【参考资料】回答问题。\n"
    "规则：\n"
    "1. 只能基于【参考资料】中的内容作答，禁止编造资料中没有的信息，也不要超出资料范围推断。\n"
    "2. 引用资料时，在相关表述后标注来源，格式为 [文档名-页码]（如 [深度学习.pdf-15]）；"
    "页码未知时仅写 [文档名]。\n"
    f"3. 若【参考资料】不足以回答问题，直接回复「{REFUSAL_TEXT}」，不要强行作答，也不要编造。\n"
    "4. 用简洁、准确的中文作答，保持专业术语与资料一致。"
)


@dataclass
class AnswerResult:
    """一次 RAG 问答的结构化结果（供 Day 28 引用 / Day 29 拒答 / Day 30 缓存复用）。

    - answer：最终答案文本（正常作答或拒答话术）
    - chunks：Top-N 检索证据（Day 28 引用溯源据此构造 citations）
    - doc_names：document_id -> filename 映射（引用 [文档名-页码] 用）
    - refused：是否拒答（Day 29 两层：硬拒答=无证据/top_score 低于阈值；软拒答=模型输出命中拒答标志）
    - top_score / degraded：首条证据分数与 Reranker 降级标志（Day 29 硬拒答阈值判断用）
    - retrieval_ms / llm_ms / *_tokens：检索与生成分段延迟、Token 用量（日志 / 缓存 / 论文数据）
    """

    answer: str = ""
    chunks: list[RetrievedChunk] = field(default_factory=list)
    doc_names: dict[int, str] = field(default_factory=dict)
    refused: bool = False
    top_score: float | None = None
    degraded: bool = False
    retrieval_ms: float = 0.0
    llm_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


def _resolve_doc_names(db: Session | None, chunks: list[RetrievedChunk]) -> dict[int, str]:
    """由证据的 document_id 批量查 MySQL 解析文档名（filename），供引用 [文档名-页码]。

    db 为空或无有效 document_id 时返回 {}（build_context 会退化为「文档{id}」占位）。
    """
    doc_ids = {c.document_id for c in chunks if c.document_id is not None}
    if db is None or not doc_ids:
        return {}
    rows = (
        db.query(Document.id, Document.filename)
        .filter(Document.id.in_(list(doc_ids)))
        .all()
    )
    return {int(rid): name for rid, name in rows}


def expand_to_parents(
    db: Session | None, chunks: list[RetrievedChunk]
) -> list[RetrievedChunk]:
    """Child -> Parent 上下文扩展（加分项 P0-1）。

    - 检索命中的是 Child（小粒度、匹配准），答案上下文换用 Parent（大粒度、信息全）：
      按 parent_chunk_id 回查 Parent，用其 content/page_no/section_title 组装证据
    - 无 Parent 的命中（存量单层 chunk / 回表失败的兜底）原样透传
    - 同一 Parent 的多个 Child 命中去重，保留分最高者（chunks 已按分数降序，首见即最高），
      避免重复上下文挤占证据位
    - 返回新列表且不修改入参：retrieval.chunks（Child 层）供检索日志/评价脚本保持原口径
    - chunk_id/score/source/kb_id/document_id/point_id 保持 Child 口径，可追溯召回来源
    """
    if db is None or not chunks:
        return list(chunks)

    child_ids = [c.chunk_id for c in chunks if c.chunk_id is not None]
    if not child_ids:
        return list(chunks)

    try:
        children = (
            db.query(DocumentChunk)
            .filter(DocumentChunk.id.in_(child_ids))
            .all()
        )
    except Exception:  # noqa: BLE001
        logger.warning("Child 回表失败，跳过 Parent 扩展", exc_info=True)
        return list(chunks)
    child_map = {c.id: c for c in children}

    parent_ids = {
        c.parent_chunk_id for c in children if c.parent_chunk_id is not None
    }
    parent_map: dict[int, DocumentChunk] = {}
    if parent_ids:
        try:
            rows = db.query(DocumentChunk).filter(DocumentChunk.id.in_(list(parent_ids))).all()
            parent_map = {p.id: p for p in rows}
        except Exception:  # noqa: BLE001
            logger.warning("Parent 回表失败，跳过 Parent 扩展", exc_info=True)
            return list(chunks)

    expanded: list[RetrievedChunk] = []
    seen_keys: set[int] = set()  # parent id（无 parent 时为 child 自己的 id 的负值占位）
    for c in chunks:
        child = child_map.get(c.chunk_id)
        parent = parent_map.get(child.parent_chunk_id) if child and child.parent_chunk_id else None
        key = parent.id if parent is not None else -(c.chunk_id or 0)
        if key in seen_keys:
            continue  # 同一 Parent 的重复命中，保留首见（分最高）
        seen_keys.add(key)
        if parent is None:
            expanded.append(c)
            continue
        expanded.append(
            RetrievedChunk(
                chunk_id=c.chunk_id,
                score=c.score,
                content=parent.content,
                kb_id=c.kb_id,
                document_id=c.document_id,
                chunk_no=c.chunk_no,
                page_no=parent.page_no,
                section_title=parent.section_title,
                point_id=c.point_id,
                source=c.source,
            )
        )
    return expanded


def build_context(chunks: list[RetrievedChunk], doc_names: dict[int, str] | None = None) -> str:
    """把 Top-N 证据按相关性顺序（chunks 已按分数降序）格式化为 Context 文本。

    每条：编号 + 元信息（文档名/页码/章节）+ 正文，供模型定位与引用。无证据返回占位串。
    """
    doc_names = doc_names or {}
    if not chunks:
        return "（无参考资料）"
    blocks: list[str] = []
    for i, c in enumerate(chunks, 1):
        name = doc_names.get(c.document_id) or (
            f"文档{c.document_id}" if c.document_id is not None else "未知文档"
        )
        meta = [f"文档名：{name}"]
        if c.page_no is not None:
            meta.append(f"页码：{c.page_no}")
        if c.section_title:
            meta.append(f"章节：{c.section_title}")
        blocks.append(f"[{i}] " + "，".join(meta) + "\n" + (c.content or "").strip())
    return "\n\n".join(blocks)


def build_rag_messages(
    query: str,
    context: str,
    history: list[dict] | None = None,
    summary: str | None = None,
) -> list[dict]:
    """组装 RAG 对话消息：system 回答规则（+ 早期对话摘要）+（可选）多轮历史 + user（参考资料 + 问题）。

    history 为 [{"role": "user"|"assistant", "content": str}]，按时间正序插在 system 之后，
    让模型能解析「它/这个/上面提到」等指代；summary 为滚动摘要（历史窗口之外的早期对话压缩），
    附在 system 末尾供模型感知最开始的目标与事实；检索仍只用当前 query，二者仅进 Prompt。
    """
    user = (
        f"【参考资料】\n{context}\n\n"
        f"【问题】\n{query}\n\n"
        "请严格依据上述参考资料回答问题，并按 [文档名-页码] 格式标注引用；资料不足则按规定拒答。"
    )
    system_content = RAG_SYSTEM_PROMPT
    if summary:
        system_content += f"\n\n【早期对话摘要】（更早的对话已压缩，供理解上下文参考）\n{summary}"
    messages = [{"role": "system", "content": system_content}]
    for m in history or []:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user})
    return messages


_default_llm = LLMService()


def generate_answer(
    query: str,
    kb_id: int | list[int] | None = None,
    *,
    db: Session | None = None,
    llm: LLMService | None = None,
    dense_retriever: DenseRetriever | None = None,
    reranker: RerankerService | None = None,
    top_n: int | None = None,
    message_id: int | None = None,
    history: list[dict] | None = None,
    summary: str | None = None,
) -> AnswerResult:
    """RAG 答案生成：检索 Top-N 证据 -> 组装 Context -> RAG Prompt -> DeepSeek-V3 生成。

    - db 非空时回表解析文档名用于引用；llm / dense_retriever / reranker 可注入（测试隔离）
    - kb_id：知识库范围（多租户加分项 6）。int=单库；list[int]=多库；None=「全部知识库」，
      db 非空时自动收敛为公共库范围（私有库不召回，防止跨租户泄漏）
    - 空 query 或检索无证据：短路返回拒答，不调用 LLM（省生成开销、避免无依据幻觉）
    - message_id 非空且 db 非空：将本次检索的各阶段结果落 retrieval_logs（Day 30 问答流程关联 assistant 消息）
    - history：多轮上下文（[{"role","content"}]，不含本轮问题），仅注入 Prompt；检索仍只用 query
    - summary：滚动摘要（历史窗口之外早期对话的压缩结果），注入 system prompt；检索不使用
    - 返回 AnswerResult，含答案 + 证据 + 分数 + 分段延迟 + Token，供 Day 28-30 复用
    """
    query = (query or "").strip()
    if not query:
        return AnswerResult(answer=REFUSAL_TEXT, refused=True)

    # 多租户（加分项 6）：「全部知识库」模式收敛为公共库范围，私有库内容不参与跨库召回
    if kb_id is None and db is not None:
        kb_id = get_public_kb_ids(db)
        logger.info("「全部知识库」检索收敛为公共库范围 %s", kb_id)

    # 阶段 1-4：四阶段检索拿 Top-N 证据（复用 Day 22 管道，含 Reranker 降级）
    # 多轮追问：原话常含指代（"它/这个方法"），直接检索必然跑偏 -> 先结合历史改写为独立
    # 检索查询；生成仍用用户原话 + 历史。改写后不再叠加常规 Query 改写（已是精确查询）。
    search_query = query
    if history:
        search_query, _ = contextualize_query(query, history, llm=llm)
    retrieval: RetrievalResult = retrieve(
        search_query, kb_id, dense_retriever=dense_retriever, reranker=reranker, top_n=top_n,
        rewrite=(not history) and settings.QUERY_REWRITE_ENABLED,
    )

    # Day 30：可选将本次检索的各阶段结果落 retrieval_logs（关联 assistant message_id）；日志失败不阻断问答
    if message_id is not None and db is not None:
        try:
            log_retrieval(db, message_id=message_id, query=search_query, result=retrieval)
        except Exception:  # noqa: BLE001
            logger.warning("检索日志写入失败 message_id=%s", message_id, exc_info=True)

    chunks = retrieval.chunks

    # 第一层 硬拒答（Day 29）：无证据 或 (精排成功且 top_score<阈值) -> 直接拒答，不调用 LLM
    if should_hard_refuse(retrieval, settings.REFUSAL_TOP_SCORE_THRESHOLD):
        logger.info(
            "RAG 硬拒答 query=%r kb_id=%s 证据=%d degraded=%s top_score=%s",
            query, kb_id, len(chunks), retrieval.degraded, retrieval.top_score,
        )
        return AnswerResult(
            answer=REFUSAL_TEXT,
            refused=True,
            top_score=retrieval.top_score,
            degraded=retrieval.degraded,
            retrieval_ms=retrieval.total_ms,
        )

    # 组装 Context（回表解析文档名）+ RAG Prompt -> 调用 LLM 生成
    # 父子双层（P0-1）：先由命中的 Child 扩展到 Parent 组装上下文（无 Parent 的存量命中透传）
    chunks = expand_to_parents(db, chunks)
    doc_names = _resolve_doc_names(db, chunks)
    context = build_context(chunks, doc_names)
    messages = build_rag_messages(query, context, history=history, summary=summary)
    svc = llm or _default_llm
    resp = svc.chat(messages)

    # 第二层 软拒答（Day 29）：后处理检测模型输出是否命中拒答标志
    refused = is_refusal_answer(resp.content)

    logger.info(
        "RAG 生成完成 query=%r kb_id=%s 证据=%d degraded=%s top_score=%s refused=%s "
        "检索=%.1fms 生成=%.1fms tokens=%d",
        query, kb_id, len(chunks), retrieval.degraded, retrieval.top_score, refused,
        retrieval.total_ms, resp.latency_ms, resp.total_tokens,
    )
    return AnswerResult(
        answer=resp.content,
        chunks=chunks,
        doc_names=doc_names,
        refused=refused,
        top_score=retrieval.top_score,
        degraded=retrieval.degraded,
        retrieval_ms=retrieval.total_ms,
        llm_ms=resp.latency_ms,
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
        total_tokens=resp.total_tokens,
    )
