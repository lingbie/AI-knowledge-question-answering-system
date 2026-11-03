"""会话与问答编排服务（Day 30）

- 会话 CRUD：创建 / 列表 / 详情 / 删除（Conversation 隶属用户与知识库）
- ask：一次问答的完整落库编排——
    用户消息入库 -> QA 缓存命中判断 ->（未命中）generate_answer 生成并按 assistant message_id 写检索日志
    -> assistant 消息回填（答案 + citations_json + latency_ms）-> 写缓存
  引用构造、拒答判定、检索日志均复用既有模块（Day 24 log_retrieval / Day 27 generate_answer /
  Day 28 build_citations / Day 29 refusal），本模块只负责会话状态与缓存编排。
"""
from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from app.models import Conversation, KnowledgeBase, Message
from app.services.llm.siliconflow_service import LLMService
from app.services.rag import qa_cache
from app.services.rag.citation_service import build_citations
from app.services.rag.rag_service import AnswerResult, generate_answer
from app.services.rerank.reranker_service import RerankerService
from app.services.retrieval.dense_retriever import DenseRetriever

logger = logging.getLogger(__name__)

DEFAULT_TITLE = "新会话"


def create_conversation(db: Session, user_id: int, kb_id: int, title: str = "") -> Conversation:
    """在指定知识库下为用户创建会话；标题留空用默认「新会话」。"""
    conv = Conversation(user_id=user_id, kb_id=kb_id, title=(title or DEFAULT_TITLE)[:200])
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return conv


def list_conversations(db: Session, user_id: int) -> list[Conversation]:
    """返回某用户的会话，按创建时间倒序。"""
    return (
        db.query(Conversation)
        .filter(Conversation.user_id == user_id)
        .order_by(Conversation.created_at.desc())
        .all()
    )


def get_conversation(db: Session, conv_id: int) -> Conversation | None:
    return db.get(Conversation, conv_id)


def delete_conversation(db: Session, conv: Conversation) -> None:
    """删除会话；messages 经 ORM/DB 级联清除（retrieval_logs / feedbacks 随消息级联）。"""
    db.delete(conv)
    db.commit()


def _kb_version(db: Session, kb_id: int) -> int:
    kb = db.get(KnowledgeBase, kb_id)
    return (kb.version if kb is not None else 1) or 1


def ask(
    db: Session,
    conversation: Conversation,
    query: str,
    *,
    llm: LLMService | None = None,
    dense_retriever: DenseRetriever | None = None,
    reranker: RerankerService | None = None,
) -> dict:
    """一次问答：落库用户/assistant 消息 + 引用 + 检索日志 + QA 缓存。

    返回编排结果 dict（供 API 映射为 AskResult）：
      conversation_id / user_message_id / assistant_message_id / answer / refused / cache_hit /
      citations(list[dict]) / top_score / degraded / retrieval_ms / llm_ms / total_tokens
    """
    query = (query or "").strip()
    kb_id = conversation.kb_id
    version = _kb_version(db, kb_id)

    # 首个提问且标题仍为默认 -> 用问题作会话标题
    first = db.query(Message).filter(Message.conversation_id == conversation.id).count() == 0
    if first and (conversation.title or DEFAULT_TITLE) == DEFAULT_TITLE:
        conversation.title = query[:200] or DEFAULT_TITLE

    user_msg = Message(conversation_id=conversation.id, role="user", content=query)
    db.add(user_msg)
    db.commit()
    db.refresh(user_msg)

    cached = qa_cache.get(query, kb_id, version)
    if cached is not None:
        citations = cached.get("citations") or []
        a_msg = Message(
            conversation_id=conversation.id, role="assistant",
            content=cached.get("answer", ""), citations_json=citations,
        )
        db.add(a_msg)
        db.commit()
        db.refresh(a_msg)
        logger.info("QA 缓存命中 conv=%s kb=%s ver=%s", conversation.id, kb_id, version)
        return {
            "conversation_id": conversation.id,
            "user_message_id": user_msg.id,
            "assistant_message_id": a_msg.id,
            "answer": a_msg.content,
            "refused": bool(cached.get("refused")),
            "cache_hit": True,
            "citations": citations,
            "top_score": cached.get("top_score"),
            "degraded": bool(cached.get("degraded", False)),
            "retrieval_ms": 0.0,
            "llm_ms": 0.0,
            "total_tokens": 0,
        }

    # 占位 assistant 消息（先提交拿 message_id，供 generate_answer 内 log_retrieval 关联）
    a_msg = Message(conversation_id=conversation.id, role="assistant", content="", citations_json=None)
    db.add(a_msg)
    db.commit()
    db.refresh(a_msg)

    ans: AnswerResult = generate_answer(
        query, kb_id, db=db, llm=llm, dense_retriever=dense_retriever,
        reranker=reranker, message_id=a_msg.id,
    )
    citations = build_citations(ans.chunks, ans.doc_names)
    a_msg.content = ans.answer
    a_msg.citations_json = citations
    a_msg.latency_ms = int(round(ans.llm_ms)) if ans.llm_ms else None
    db.commit()
    db.refresh(a_msg)

    qa_cache.set(query, kb_id, version, {
        "answer": ans.answer,
        "citations": citations,
        "refused": ans.refused,
        "top_score": ans.top_score,
        "degraded": ans.degraded,
    })

    return {
        "conversation_id": conversation.id,
        "user_message_id": user_msg.id,
        "assistant_message_id": a_msg.id,
        "answer": ans.answer,
        "refused": ans.refused,
        "cache_hit": False,
        "citations": citations,
        "top_score": ans.top_score,
        "degraded": ans.degraded,
        "retrieval_ms": ans.retrieval_ms,
        "llm_ms": ans.llm_ms,
        "total_tokens": ans.total_tokens,
    }
