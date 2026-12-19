"""会话 / 消息 / 检索日志 / 反馈模型"""
from datetime import datetime

from sqlalchemy import JSON, DateTime, Enum, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


class Conversation(Base):
    """会话表：一个用户在某个知识库下的一轮对话容器（kb_id 为空表示不限定库的全库会话）"""

    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    kb_id: Mapped[int | None] = mapped_column(
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"), index=True, nullable=True,
        comment="所属知识库；NULL 表示「全部知识库」不限定",
    )
    title: Mapped[str] = mapped_column(String(200), default="新会话", comment="会话标题，默认取首个提问")
    summary: Mapped[str | None] = mapped_column(
        Text, nullable=True, comment="滚动摘要：历史超出上下文窗口的早期对话压缩结果，供多轮生成理解上下文"
    )
    summary_upto_message_id: Mapped[int | None] = mapped_column(
        Integer, nullable=True, comment="滚动摘要已覆盖到的最后一条消息 id（增量更新的游标）"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)

    messages: Mapped[list["Message"]] = relationship(back_populates="conversation", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<Conversation id={self.id} title={self.title}>"


class Message(Base):
    """消息表：单条问答记录（role=user 为提问，role=assistant 为回答）"""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    role: Mapped[str] = mapped_column(
        Enum("user", "assistant", name="message_role"), nullable=False, comment="消息角色"
    )
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="消息内容")
    citations_json: Mapped[dict | None] = mapped_column(
        JSON, nullable=True, comment="引用列表 [{chunk_id, document_name, page_no, section_title, snippet, relevance_score}]"
    )
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True, comment="生成耗时（毫秒）")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)

    conversation: Mapped["Conversation"] = relationship(back_populates="messages")
    retrieval_logs: Mapped[list["RetrievalLog"]] = relationship(back_populates="message", cascade="all, delete-orphan")
    feedbacks: Mapped[list["Feedback"]] = relationship(back_populates="message", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<Message id={self.id} role={self.role}>"


class RetrievalLog(Base):
    """检索日志表：记录每次检索各阶段的结果与延迟（用于实验分析）"""

    __tablename__ = "retrieval_logs"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    message_id: Mapped[int] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"), index=True, nullable=False
    )
    query: Mapped[str] = mapped_column(String(500), nullable=False, comment="检索 query")
    retriever_type: Mapped[str] = mapped_column(
        String(50), nullable=False, comment="检索方式：bm25 / dense / hybrid / hybrid_rerank"
    )
    results_json: Mapped[dict | None] = mapped_column(JSON, nullable=True, comment="各阶段检索结果快照")
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True, comment="检索耗时（毫秒）")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)

    message: Mapped["Message"] = relationship(back_populates="retrieval_logs")

    def __repr__(self) -> str:
        return f"<RetrievalLog id={self.id} retriever_type={self.retriever_type}>"


class Feedback(Base):
    """反馈表：用户对回答的评价"""

    __tablename__ = "feedbacks"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    message_id: Mapped[int] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"), index=True, nullable=False
    )
    score: Mapped[int] = mapped_column(Integer, nullable=False, comment="1=有帮助，-1=没帮助")
    comment: Mapped[str | None] = mapped_column(Text, nullable=True, comment="文字评论")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)

    message: Mapped["Message"] = relationship(back_populates="feedbacks")

    def __repr__(self) -> str:
        return f"<Feedback id={self.id} score={self.score}>"
