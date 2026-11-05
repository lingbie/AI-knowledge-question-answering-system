"""反馈路由（Day 33 用户反馈）

POST /api/feedbacks             ：提交/更新某条助手消息的反馈（按 message_id upsert，一条消息一条反馈）
GET  /api/feedbacks/{message_id}：查询某条消息的反馈（无则返回 null）

归属校验与 messages.py 一致：仅消息所属会话的拥有者或管理员可操作，否则 403；消息不存在 404。
仅助手（assistant）消息可被评价，用户消息返回 400。
"""
import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.dependencies import get_current_active_user
from app.models import Conversation, Feedback, Message, User
from app.schemas.feedback import FeedbackCreate, FeedbackOut

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/feedbacks", tags=["feedbacks"])


def _get_owned_message_or_raise(db: Session, message_id: int, current_user: User) -> Message:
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


@router.post("", response_model=FeedbackOut, status_code=status.HTTP_201_CREATED, summary="提交/更新反馈")
def upsert_feedback(
    payload: FeedbackCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> FeedbackOut:
    """对助手回答评价：同一条消息重复提交则更新分值与评论（upsert）。"""
    msg = _get_owned_message_or_raise(db, payload.message_id, current_user)
    if msg.role != "assistant":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="只能对助手回答进行评价")

    fb = db.query(Feedback).filter(Feedback.message_id == msg.id).first()
    if fb is None:
        fb = Feedback(message_id=msg.id, score=payload.score, comment=payload.comment)
        db.add(fb)
    else:
        fb.score = payload.score
        fb.comment = payload.comment
    db.commit()
    db.refresh(fb)
    logger.info("反馈保存 message_id=%s score=%s user=%s", msg.id, fb.score, current_user.id)
    return FeedbackOut.model_validate(fb)


@router.get("/{message_id}", response_model=FeedbackOut | None, summary="查询消息反馈")
def get_feedback(
    message_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> FeedbackOut | None:
    """返回某条消息的反馈；尚未评价时返回 null（data=None）。"""
    msg = _get_owned_message_or_raise(db, message_id, current_user)
    fb = db.query(Feedback).filter(Feedback.message_id == msg.id).first()
    return FeedbackOut.model_validate(fb) if fb is not None else None
