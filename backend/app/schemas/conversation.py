"""会话 / 消息 / 问答相关 Schema（Day 30）"""
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.message import CitationOut


class ConversationCreate(BaseModel):
    """创建会话请求体"""
    kb_id: int | None = Field(default=None, description="所属知识库 id；为空则为不限定库的全库会话")
    title: str = Field(default="", max_length=200, description="会话标题，留空则取首个提问")


class ConversationOut(BaseModel):
    """会话概要"""
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    kb_id: int | None
    title: str
    created_at: datetime
    message_count: int = 0


class MessageOut(BaseModel):
    """单条消息（含引用列表，由 citations_json 解析）"""
    model_config = ConfigDict(from_attributes=True)

    id: int
    role: str
    content: str
    citations: list[CitationOut] = Field(default_factory=list)
    latency_ms: int | None = None
    created_at: datetime


class ConversationDetail(ConversationOut):
    """会话详情：概要 + 消息列表（按 id 升序）"""
    messages: list[MessageOut] = Field(default_factory=list)


class AskRequest(BaseModel):
    """会话内提问请求体"""
    query: str = Field(..., min_length=1, max_length=2000, description="用户提问")


class AskResult(BaseModel):
    """一次问答的编排结果"""
    conversation_id: int
    user_message_id: int
    assistant_message_id: int
    answer: str
    refused: bool
    cache_hit: bool
    citations: list[CitationOut] = Field(default_factory=list)
    top_score: float | None = None
    degraded: bool = False
    retrieval_ms: float = 0.0
    llm_ms: float = 0.0
    total_tokens: int = 0
