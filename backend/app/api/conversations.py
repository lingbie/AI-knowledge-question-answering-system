"""会话路由（Day 30）

POST   /api/conversations                ：创建会话
GET    /api/conversations                ：当前用户会话列表
GET    /api/conversations/{id}           ：会话详情（含消息列表）
DELETE /api/conversations/{id}           ：删除会话
POST   /api/conversations/{id}/messages  ：会话内提问 -> 落库问答 + 引用 + 检索日志 + QA 缓存
"""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.dependencies import assert_kb_visible, get_current_active_user
from app.models import Conversation, KnowledgeBase, Message, User
from app.schemas.conversation import (
    AskRequest,
    AskResult,
    ConversationCreate,
    ConversationDetail,
    ConversationOut,
    MessageOut,
)
from app.schemas.message import CitationOut
from app.services.chat import chat_service

router = APIRouter(prefix="/conversations", tags=["conversations"])


def _get_owned_conv_or_raise(db: Session, conv_id: int, current_user: User) -> Conversation:
    """取会话并做归属校验：不存在 404；非本人且非管理员 403。"""
    conv = db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"会话不存在 (id={conv_id})")
    if conv.user_id != current_user.id and current_user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="无权访问该会话")
    return conv


def _conv_out(db: Session, conv: Conversation) -> ConversationOut:
    count = db.query(func.count(Message.id)).filter(Message.conversation_id == conv.id).scalar()
    out = ConversationOut.model_validate(conv)
    out.message_count = int(count or 0)
    return out


def _msg_out(m: Message) -> MessageOut:
    return MessageOut(
        id=m.id,
        role=m.role,
        content=m.content,
        citations=[CitationOut(**c) for c in (m.citations_json or [])],
        latency_ms=m.latency_ms,
        created_at=m.created_at,
    )


@router.post("", response_model=ConversationOut, status_code=status.HTTP_201_CREATED, summary="创建会话")
def create_conversation(
    payload: ConversationCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> ConversationOut:
    kb = db.get(KnowledgeBase, payload.kb_id)
    if kb is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"知识库不存在 (id={payload.kb_id})")
    # 多租户（加分项 6）：私有库非创建者不可发起会话问答
    assert_kb_visible(kb, current_user)
    conv = chat_service.create_conversation(db, current_user.id, payload.kb_id, payload.title)
    return _conv_out(db, conv)


@router.get("", response_model=list[ConversationOut], summary="会话列表")
def list_conversations(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> list[ConversationOut]:
    convs = chat_service.list_conversations(db, current_user.id)
    return [_conv_out(db, c) for c in convs]


@router.get("/{conv_id}", response_model=ConversationDetail, summary="会话详情")
def get_conversation(
    conv_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> ConversationDetail:
    conv = _get_owned_conv_or_raise(db, conv_id, current_user)
    msgs = (
        db.query(Message)
        .filter(Message.conversation_id == conv.id)
        .order_by(Message.id.asc())
        .all()
    )
    base = _conv_out(db, conv).model_dump()
    return ConversationDetail(**{**base, "messages": [_msg_out(m) for m in msgs]})


@router.delete("/{conv_id}", summary="删除会话")
def delete_conversation(
    conv_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> dict:
    conv = _get_owned_conv_or_raise(db, conv_id, current_user)
    chat_service.delete_conversation(db, conv)
    return {"detail": "会话已删除", "id": conv_id}


@router.post("/{conv_id}/messages", response_model=AskResult, summary="会话内提问（落库 + 缓存）")
def ask_message(
    conv_id: int,
    payload: AskRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> AskResult:
    conv = _get_owned_conv_or_raise(db, conv_id, current_user)
    result = chat_service.ask(db, conv, payload.query)
    return AskResult(**{**result, "citations": [CitationOut(**c) for c in result["citations"]]})
