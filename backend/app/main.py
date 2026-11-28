"""FastAPI 应用入口

启动方式（在 backend 目录下）：
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import api_router
from app.api.health import router as health_router
from app.core.config import settings

app = FastAPI(
    title=settings.APP_NAME,
    description="基于混合检索（BM25 + Dense + RRF）与 Cross-Encoder 重排序的知识问答系统，支持引用溯源、拒答兜底与 SSE 流式输出",
    version="0.10.0",
    debug=settings.APP_DEBUG,
)

# ---------- CORS ----------
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- 路由 ----------
app.include_router(health_router)                      # GET /health（根路径）
app.include_router(api_router, prefix=settings.API_PREFIX)  # /api/* 业务路由


@app.get("/", tags=["root"], summary="根路径")
def root() -> dict:
    return {"app": settings.APP_NAME, "docs": "/docs", "health": "/health"}
