"""问答 / SSE 流式相关 Schema（Day 29）"""
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """流式问答请求体"""

    query: str = Field(..., min_length=1, max_length=2000, description="用户问题")
    kb_id: int | None = Field(default=None, description="限定知识库 id；为空则全库检索")
