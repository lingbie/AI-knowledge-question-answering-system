"""知识库 / 文档相关 Schema"""
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class KBCreate(BaseModel):
    """创建知识库请求体"""
    name: str = Field(..., min_length=1, max_length=100, description="知识库名称，全局唯一")
    description: str = Field(default="", max_length=500, description="描述")


class KBOut(BaseModel):
    """知识库信息"""
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    description: str
    version: int
    status: str
    document_count: int = 0
    created_at: datetime
    updated_at: datetime


class DocumentOut(BaseModel):
    """文档信息（上传成功 / 查询返回）"""
    model_config = ConfigDict(from_attributes=True)

    id: int
    kb_id: int
    filename: str
    file_type: str
    size: int
    path: str
    hash: str
    status: str
    created_at: datetime


class DocIndexStatus(BaseModel):
    """文档向量建库状态（来自 Redis，Day 14）"""
    state: str = "unknown"
    chunk_count: int | None = None
    vector_count: int | None = None
    error: str | None = None
    updated_at: str | None = None


class DocumentDetail(DocumentOut):
    """文档详情（状态查询）：附加 chunk 数量与向量建库状态"""
    chunk_count: int = 0
    index_status: DocIndexStatus | None = None


class ReindexStart(BaseModel):
    """重建索引任务已启动响应（Day 14）"""
    detail: str
    kb_id: int
    state: str


class ReindexStatusOut(BaseModel):
    """知识库重建索引状态（来自 Redis，Day 14）"""
    kb_id: int
    state: str = "unknown"
    total_vectors: int | None = None
    doc_count: int | None = None
    error: str | None = None
    updated_at: str | None = None
