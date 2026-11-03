"""问答路由（Day 29）：SSE 流式答案生成

POST /api/chat/stream：以 SSE 逐事件下发 status/token/citations/done（见 stream_service.answer_stream）。

说明：
- 认证用 Bearer JWT（get_current_active_user）；范围校验：请求 kb_id 时不校验归属（检索只读）。
- 消息/会话落库与 QA 缓存在 Day 30 补充；本接口为无状态流式问答。
- SSE 在响应体内流式产出，get_db 依赖会在响应开始前结束 session，故生成器内自持独立 SessionLocal。
"""
import json
import logging

from fastapi import APIRouter, Depends
from sse_starlette.sse import EventSourceResponse

from app.core.dependencies import get_current_active_user
from app.core.database import SessionLocal
from app.models import User
from app.schemas.chat import ChatRequest
from app.services.rag.stream_service import answer_stream

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/stream", summary="SSE 流式问答")
def chat_stream(
    payload: ChatRequest,
    _: User = Depends(get_current_active_user),
) -> EventSourceResponse:
    """流式返回检索状态、答案增量、引用列表与结束统计。"""

    def event_gen():
        # 流式期间需回表解析文档名，自持一个独立 session（不依赖请求级 get_db 生命周期）
        db = SessionLocal()
        try:
            for ev in answer_stream(payload.query, payload.kb_id, db=db):
                yield {
                    "event": ev["event"],
                    "data": json.dumps(ev["data"], ensure_ascii=False),
                }
        finally:
            db.close()

    return EventSourceResponse(event_gen())
