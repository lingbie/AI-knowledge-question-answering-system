"""知识库 / 文档相关 Schema"""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class KBCreate(BaseModel):
    """创建知识库请求体"""
    name: str = Field(..., min_length=1, max_length=100, description="知识库名称（同一创建者内唯一）")
    description: str = Field(default="", max_length=500, description="描述")
    # 多租户可见性（加分项 6）：默认 private（安全默认）；public 仅管理员可建，
    # 普通用户传 public 会在服务端收敛为 private
    visibility: Literal["public", "private"] = Field(
        default="private", description="可见性：public=所有登录用户可读，private=仅创建者与管理员"
    )


class KBOut(BaseModel):
    """知识库信息（manageable 由服务端按当前用户计算，前端据此控制写操作按钮显隐）"""
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    description: str
    owner_id: int | None = None
    owner_username: str | None = None  # 创建者用户名（列表/详情展示；无主库为 None）
    version: int
    visibility: str = "public"
    status: str
    document_count: int = 0
    manageable: bool = False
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


VERSION_ACTION_TEXT = {
    "create": "创建知识库",
    "document_add": "新增文档",
    "document_delete": "删除文档",
    "reindex": "重建索引",
}


class KBVersionOut(BaseModel):
    """知识库版本流水（仅记变更事实与摘要，不提供回滚）"""
    model_config = ConfigDict(from_attributes=True)

    id: int
    kb_id: int
    version: int
    prev_version: int
    action: str
    action_text: str = ""
    document_id: int | None = None
    detail: str
    operator_id: int | None = None
    operator_name: str | None = None
    created_at: datetime
