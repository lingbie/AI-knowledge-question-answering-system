"""消息 / 引用相关 Schema（Day 28 引用溯源）"""
from pydantic import BaseModel, Field


class CitationOut(BaseModel):
    """单条引用（对齐 Message.citations_json 结构，前端引用卡片渲染用）"""

    chunk_id: int | None = Field(default=None, description="命中的 chunk id")
    document_name: str = Field(default="", description="文档名（回表 filename，缺失退化为「文档{id}」）")
    page_no: int | None = Field(default=None, description="页码（PDF 有，TXT 为 null）")
    section_title: str | None = Field(default=None, description="所属章节标题")
    snippet: str = Field(default="", description="证据正文预览（截断）")
    relevance_score: float | None = Field(default=None, description="相关性分数（Reranker 精排分，降级为 RRF 分）")


class MessageCitationsOut(BaseModel):
    """GET /api/messages/{message_id}/citations 响应体"""

    message_id: int
    source: str = Field(default="none", description="引用来源：stored / retrieval_log / none")
    count: int = 0
    citations: list[CitationOut] = Field(default_factory=list)
