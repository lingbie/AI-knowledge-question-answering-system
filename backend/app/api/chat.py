"""问答路由（Day 29；缺陷修复：流式问答落库会话与消息）

POST /api/chat/stream：以 SSE 逐事件下发 meta/status/token/citations/done
（事件序列见 chat_service.ask_stream 与 stream_service.answer_stream）。

说明：
- 认证用 Bearer JWT（get_current_active_user）；新建会话时对请求 kb_id 过 assert_kb_visible
  （多租户加分项 6：私有库非创建者 403）。
- conversation_id 为空 -> 自动为当前用户新建会话（kb_id 取请求 kb_id，可为 None=全部公共知识库，
  检索范围在 chat_service._scope 收敛为公共库）；非空 -> 校验归属（非本人且非管理员 403、不存在 404），
  并以**会话的 kb_id 为准**（前端切换知识库时应另起新会话，故不沿用请求里的 kb_id）。
- 会话解析在响应开始前同步完成，使上述鉴权/不存在错误以标准 HTTP 状态码返回，而非混进事件流。
- SSE 在响应体内流式产出，get_db 依赖会在响应开始前结束 session，故生成器内自持独立 SessionLocal。
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterator

from fastapi import APIRouter, Depends, HTTPException, status
from sse_starlette.sse import EventSourceResponse

from app.core.dependencies import assert_kb_visible, get_current_active_user
from app.core.database import SessionLocal
from app.models import Conversation, KnowledgeBase, User
from app.schemas.chat import ChatRequest
from app.services.chat.chat_service import ask_stream, create_conversation

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])


def _resolve_conversation_id(payload: ChatRequest, current_user: User) -> int:
    """定位或新建会话，返回会话 id；在流开始前同步执行以便抛标准 HTTP 错误。"""
    db = SessionLocal()
    try:
        if payload.conversation_id is not None:
            conv = db.get(Conversation, payload.conversation_id)
            if conv is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"会话不存在 (id={payload.conversation_id})",
                )
            if conv.user_id != current_user.id and current_user.role != "admin":
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN, detail="无权访问该会话",
                )
            return conv.id
        if payload.kb_id is not None:
            kb = db.get(KnowledgeBase, payload.kb_id)
            if kb is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND, detail=f"知识库不存在 (id={payload.kb_id})",
                )
            # 多租户（加分项 6）：私有库非创建者不可发起问答
            assert_kb_visible(kb, current_user)
        conv = create_conversation(db, current_user.id, payload.kb_id)
        logger.info("SSE 自动新建会话 conv=%s user=%s kb=%s", conv.id, current_user.id, payload.kb_id)
        return conv.id
    finally:
        db.close()


def _stream_events(conv_id: int, query: str) -> Iterator[dict]:
    """编排入口：自持 session + 取会话 + ask_stream（测试可整体替换以避开 DB）。"""
    db = SessionLocal()
    try:
        conv = db.get(Conversation, conv_id)
        yield from ask_stream(db, conv, query)
    finally:
        db.close()


@router.post("/stream", summary="SSE 流式问答（落库会话与消息）")
def chat_stream(
    payload: ChatRequest,
    current_user: User = Depends(get_current_active_user),
) -> EventSourceResponse:
    """流式返回会话标识、检索状态、答案增量、引用列表与结束统计，并落库本次问答。"""
    conv_id = _resolve_conversation_id(payload, current_user)

    def event_gen():
        # SSE 在响应体内流式产出，故在生成器内自持独立 session（见 _stream_events）
        for ev in _stream_events(conv_id, payload.query):
            yield {
                "event": ev["event"],
                "data": json.dumps(ev["data"], ensure_ascii=False),
            }

    return EventSourceResponse(event_gen())
