"""知识库 / 文档 / Chunk / 版本流水模型"""
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


class KnowledgeBase(Base):
    """知识库表：一批文档的逻辑集合，owner_id 定归属、version 用于 QA 缓存失效与版本流水定位"""

    __tablename__ = "knowledge_bases"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, comment="知识库名称")
    description: Mapped[str] = mapped_column(String(500), default="", comment="描述")
    owner_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True, nullable=True,
        comment="创建者；NULL 为无主库（建库者已注销或迁移前存量），仅管理员可管理",
    )
    version: Mapped[int] = mapped_column(Integer, default=1, nullable=False, comment="当前版本号，与 kb_version_logs.version 对齐")
    status: Mapped[str] = mapped_column(
        Enum("active", "archived", name="kb_status"), default="active", nullable=False, comment="状态"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now(), nullable=False
    )

    documents: Mapped[list["Document"]] = relationship(back_populates="knowledge_base", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<KnowledgeBase id={self.id} name={self.name}>"


class Document(Base):
    """文档表：上传的原始文件元信息"""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    kb_id: Mapped[int] = mapped_column(
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"), index=True, nullable=False, comment="所属知识库"
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False, comment="原始文件名")
    file_type: Mapped[str] = mapped_column(String(10), nullable=False, comment="pdf / txt")
    size: Mapped[int] = mapped_column(BigInteger, default=0, comment="文件大小（字节）")
    path: Mapped[str] = mapped_column(String(500), nullable=False, comment="存储路径 data/raw/{kb_id}/")
    hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False, comment="文件 SHA256，用于去重")
    status: Mapped[str] = mapped_column(
        Enum("pending", "processing", "completed", "failed", name="document_status"),
        default="pending",
        nullable=False,
        comment="处理状态",
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)

    knowledge_base: Mapped["KnowledgeBase"] = relationship(back_populates="documents")
    chunks: Mapped[list["DocumentChunk"]] = relationship(back_populates="document", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<Document id={self.id} filename={self.filename} status={self.status}>"


class DocumentChunk(Base):
    """Chunk 表：文档切分后的文本片段，检索的最小单元"""

    __tablename__ = "document_chunks"
    __table_args__ = (
        Index("idx_chunks_doc", "document_id", "chunk_no"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True, nullable=False, comment="所属文档"
    )
    chunk_no: Mapped[int] = mapped_column(Integer, nullable=False, comment="文档内序号，从 0 开始")
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="Chunk 文本内容")
    page_no: Mapped[int | None] = mapped_column(Integer, nullable=True, comment="页码（PDF）")
    section_title: Mapped[str | None] = mapped_column(String(255), nullable=True, comment="所属章节标题")
    chunk_hash: Mapped[str] = mapped_column(String(64), nullable=False, comment="内容 SHA256")
    vector_point_id: Mapped[str | None] = mapped_column(
        String(64), nullable=True, index=True, comment="Qdrant 中的 point id（UUID）"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)

    document: Mapped["Document"] = relationship(back_populates="chunks")

    def __repr__(self) -> str:
        return f"<DocumentChunk id={self.id} document_id={self.document_id} chunk_no={self.chunk_no}>"


class KbVersionLog(Base):
    """知识库版本流水：kb.version 每递增一次留一条，记录“谁、因何、从 vN 到 vN+1”。

    只存变更事实与摘要，不保存历史 chunk 正文，因此不提供回滚：回滚需为每个版本
    保留切片与向量副本，成本随语料规模线性增长，不属本系统设计范围。
    历史行随知识库级联删除（FK ondelete=CASCADE），删库后不残留无主流水。
    """

    __tablename__ = "kb_version_logs"
    __table_args__ = (
        UniqueConstraint("kb_id", "version", name="uq_kb_version_logs"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    kb_id: Mapped[int] = mapped_column(
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"), index=True, nullable=False, comment="所属知识库"
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False, comment="本次变更后的版本号")
    prev_version: Mapped[int] = mapped_column(Integer, nullable=False, comment="变更前的版本号（建库为 0）")
    action: Mapped[str] = mapped_column(
        Enum("create", "document_add", "document_delete", "reindex", name="kb_version_action"),
        nullable=False,
        comment="变更类型",
    )
    document_id: Mapped[int | None] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"), nullable=True,
        comment="关联文档；文档已删除后置 NULL，摘要仍保留在 detail",
    )
    detail: Mapped[str] = mapped_column(String(500), default="", comment="变更摘要（文件名 / 片段数 / 失败原因等）")
    operator_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True,
        comment="操作者；后台任务无请求上下文时为 NULL",
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)

    def __repr__(self) -> str:
        return f"<KbVersionLog kb_id={self.kb_id} v{self.prev_version}->{self.version} action={self.action}>"
