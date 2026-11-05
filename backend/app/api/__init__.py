"""API 路由聚合

业务路由统一注册到 api_router，由 main.py 挂载到 settings.API_PREFIX（/api）下。
健康检查（/health）单独挂载在根路径，见 main.py。
已注册：auth / kb / documents / messages / chat / conversations / feedbacks
"""
from fastapi import APIRouter

from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.conversations import router as conversations_router
from app.api.documents import router as documents_router
from app.api.feedbacks import router as feedbacks_router
from app.api.kb import router as kb_router
from app.api.messages import router as messages_router

api_router = APIRouter()
api_router.include_router(auth_router)
api_router.include_router(kb_router)
api_router.include_router(documents_router)
api_router.include_router(messages_router)
api_router.include_router(chat_router)
api_router.include_router(conversations_router)
api_router.include_router(feedbacks_router)
