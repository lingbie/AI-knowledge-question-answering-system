"""知识库 / 文档 / Chunk 模型"""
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
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


class KnowledgeBase(Base):
    """知识库表：一批文档的逻辑集合，version 用于 QA 缓存失效"""

    __tablename__ = "knowledge_bases"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, comment="知识库名称")
    description: Mapped[str] = mapped_column(String(500), default="", comment="描述")
    version: Mapped[int] = mapped_column(Integer, default=1, nullable=False, comment="版本号，文档变更时递增")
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
