"""消息路由（Day 28 引用溯源）

GET /api/messages/{message_id}/citations：查询某条回答的引用溯源列表

引用来源优先级（见 citation_service.get_message_citations）：
1. message.citations_json（生成时已落库）；2. 最新检索日志快照还原；3. 无。
归属校验：仅消息所属会话的拥有者或管理员可访问，否则 403。
"""
import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.dependencies import get_current_active_user
from app.models import Conversation, Message, User
from app.schemas.message import CitationOut, MessageCitationsOut
from app.services.rag.citation_service import get_message_citations

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/messages", tags=["messages"])


def _get_owned_message_or_raise(
    db: Session, message_id: int, current_user: User
) -> Message:
    """取消息并校验归属：不存在 404；非拥有者且非管理员 403。"""
    msg = db.get(Message, message_id)
    if msg is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"消息不存在 (id={message_id})",
        )
    conv = db.get(Conversation, msg.conversation_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"会话不存在 (id={msg.conversation_id})",
        )
    if conv.user_id != current_user.id and current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="无权访问该消息",
        )
    return msg


@router.get(
    "/{message_id}/citations",
    response_model=MessageCitationsOut,
    summary="查询回答的引用溯源",
)
def get_message_citations_api(
    message_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> MessageCitationsOut:
    """返回某条回答引用的证据列表（文档名/页码/章节/片段/相关性分数）与来源标识。"""
    msg = _get_owned_message_or_raise(db, message_id, current_user)
    citations, source = get_message_citations(db, msg)
    logger.info(
        "查询引用 message_id=%s source=%s count=%d user=%s",
        message_id, source, len(citations), current_user.id,
    )
    return MessageCitationsOut(
        message_id=msg.id,
        source=source,
        count=len(citations),
        citations=[CitationOut(**c) for c in citations],
    )
