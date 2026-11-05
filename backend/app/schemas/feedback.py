"""反馈相关 Schema（Day 33 用户反馈）"""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class FeedbackCreate(BaseModel):
    """提交/更新反馈请求体"""
    message_id: int = Field(..., description="被评价的助手消息 id")
    score: Literal[1, -1] = Field(..., description="1=有帮助，-1=没帮助")
    comment: str | None = Field(default=None, max_length=2000, description="文字评论（可选）")


class FeedbackOut(BaseModel):
    """反馈信息"""
    model_config = ConfigDict(from_attributes=True)

    id: int
    message_id: int
    score: int
    comment: str | None
    created_at: datetime
