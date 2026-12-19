"""多轮对话滚动摘要测试

覆盖：
1. 纯单元（无需 infra）：build_rag_messages 注入 summary 到 system prompt；
   answer_stream 将 summary 透传到生成 Prompt
2. 数据库集成（需 MySQL）：历史超出窗口后自动生成滚动摘要并记录游标；
   相同窗口重复调用不重复摘要；新增早期消息后带旧摘要增量合并；
   LLM 失败时保留旧摘要并继续问答（不阻断）
3. 编排集成（需 MySQL + Redis）：ask 将 summary 传给 generate_answer；
   带 summary 的答案不写入 QA 缓存（防跨会话串答）

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_rolling_summary.py -v -s
"""
import uuid

import pytest
from sqlalchemy import text as sql_text

from app.core.config import settings
from app.core.database import SessionLocal, engine
from app.core.redis import redis_client
from app.models import Conversation, KnowledgeBase, Message, User
from app.services.chat import chat_service, rolling_summary
from app.services.llm.siliconflow_service import LLMResponse
from app.services.rag import qa_cache, stream_service
from app.services.rag.rag_service import AnswerResult, RAG_SYSTEM_PROMPT, build_rag_messages
from app.services.retrieval.dense_retriever import RetrievedChunk
from app.services.retrieval.retrieval_pipeline import RetrievalResult


def _mysql_available() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(sql_text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


def _redis_available() -> bool:
    try:
        return redis_client.ping()
    except Exception:  # noqa: BLE001
        return False


requires_mysql = pytest.mark.skipif(not _mysql_available(), reason="滚动摘要落库测试需 MySQL")
requires_redis = pytest.mark.skipif(not _redis_available(), reason="QA 缓存测试需 Redis")


class _FakeSummaryLLM:
    """伪造摘要 LLM：记录每次 Prompt，返回固定摘要文本。"""

    def __init__(self, content="用户目标：了解问题1。关键事实：回答1。"):
        self.content = content
        self.prompts: list = []

    def chat(self, messages, **kwargs):
        self.prompts.append(messages)
        return LLMResponse(content=self.content, model="fake-summary")


class _BoomLLM:
    """总是抛异常的摘要 LLM：验证失败降级。"""

    def chat(self, messages, **kwargs):
        raise RuntimeError("摘要服务不可用")


class _FakeStreamLLM:
    """伪造流式 LLM：记录收到的 Prompt；chat 供追问改写调用。"""

    def __init__(self, pieces=("答案。",)):
        self.pieces = list(pieces)
        self.messages = None

    def stream(self, messages):
        self.messages = messages
        yield from self.pieces

    def chat(self, messages, **kwargs):
        return LLMResponse(content="自注意力机制的复杂度", model="fake-rewrite")


# ---------------- 1. 纯单元 ----------------

def test_build_rag_messages_injects_summary_into_system_prompt():
    """摘要附在 system 末尾，历史与问题仍按原顺序排列；不传摘要时 system 不变。"""
    msgs = build_rag_messages(
        "它有什么特点", "[1] 文档名：a.txt\n内容",
        history=[{"role": "user", "content": "上轮问题"}],
        summary="用户在前几轮询问了自注意力机制。",
    )
    assert [m["role"] for m in msgs] == ["system", "user", "user"]
    assert msgs[0]["content"].startswith(RAG_SYSTEM_PROMPT)
    assert "【早期对话摘要】" in msgs[0]["content"]
    assert "用户在前几轮询问了自注意力机制。" in msgs[0]["content"]
    assert msgs[1] == {"role": "user", "content": "上轮问题"}
    assert "它有什么特点" in msgs[-1]["content"]

    plain = build_rag_messages("q", "c")
    assert plain[0]["content"] == RAG_SYSTEM_PROMPT


def test_answer_stream_passes_summary_to_prompt(monkeypatch):
    """answer_stream 把 summary 注入生成 Prompt 的 system 消息。"""
    chunk = RetrievedChunk(
        chunk_id=1, score=0.9, content="Self-Attention 通过 QKV 计算注意力权重",
        kb_id=1, document_id=5, chunk_no=1, page_no=1, section_title="第一章", source="rerank",
    )
    result = RetrievalResult(
        chunks=[chunk], rrf_hits=[chunk], hybrid_ms=10.0, rerank_ms=5.0, total_ms=15.0,
        degraded=False,
    )
    monkeypatch.setattr(stream_service, "retrieve", lambda q, kb=None, **kw: result)
    monkeypatch.setattr(stream_service, "_resolve_doc_names", lambda db, chunks: {5: "dl.pdf"})
    fake = _FakeStreamLLM(["答案。"])
    events = list(stream_service.answer_stream(
        "它的复杂度是多少", kb_id=1, llm=fake, history=[{"role": "user", "content": "上一轮提问"}],
        summary="用户最开始想了解自注意力机制。",
    ))
    assert events[-1]["event"] == "done"
    assert "【早期对话摘要】" in fake.messages[0]["content"]
    assert "用户最开始想了解自注意力机制。" in fake.messages[0]["content"]
    assert fake.messages[1] == {"role": "user", "content": "上一轮提问"}


# ---------------- 2. 数据库集成：增量摘要 ----------------

def _make_messages(db, conv_id: int, turns: int, start: int = 1):
    """向会话追加 turns 轮（user+assistant）消息，返回按 id 升序的全部消息。"""
    for i in range(start, start + turns):
        db.add(Message(conversation_id=conv_id, role="user", content=f"问题{i}"))
        db.add(Message(conversation_id=conv_id, role="assistant", content=f"回答{i}"))
    db.commit()
    return (
        db.query(Message).filter(Message.conversation_id == conv_id)
        .order_by(Message.id.asc()).all()
    )


@pytest.fixture()
def conv_fixture():
    """创建一个测试会话，用例结束后级联清理。"""
    db = SessionLocal()
    admin = db.query(User).filter(User.username == "admin").first()
    if admin is None:
        db.close()
        pytest.skip("需先运行 scripts/init_admin.py 创建 admin")
    conv = chat_service.create_conversation(db, admin.id, None)
    yield db, conv.id
    conv_row = db.get(Conversation, conv.id)
    if conv_row is not None:
        db.delete(conv_row)
        db.commit()
    db.close()


@requires_mysql
def test_rolling_summary_created_and_updated_incrementally(conv_fixture):
    """窗口外早期消息被摘要；同窗口不重复摘要；新增早期消息后带旧摘要增量合并。"""
    db, conv_id = conv_fixture
    msgs = _make_messages(db, conv_id, turns=4)  # 8 条：窗口 6 条 -> 丢弃前 2 条

    recent = chat_service._recent_history_messages(db, conv_id)
    assert [m.content for m in recent] == [m.content for m in msgs[2:]]

    conv = db.get(Conversation, conv_id)
    fake = _FakeSummaryLLM("用户目标：了解问题1；助手已回答。")
    summary = rolling_summary.get_summary_for_prompt(db, conv, recent, llm=fake)

    assert summary == fake.content
    assert len(fake.prompts) == 1
    prompt_text = fake.prompts[0][1]["content"]
    assert "问题1" in prompt_text and "回答1" in prompt_text, "被窗口丢弃的早期消息应进入摘要"
    assert "问题4" not in prompt_text, "窗口内消息不应进入摘要"

    db.refresh(conv)
    assert conv.summary == fake.content
    assert conv.summary_upto_message_id == msgs[1].id

    # 同一窗口再次调用：已有摘要直接返回，不再调用 LLM
    assert rolling_summary.get_summary_for_prompt(db, conv, recent, llm=fake) == fake.content
    assert len(fake.prompts) == 1

    # 新增一轮 -> 窗口后移，问题2/回答2 成为新的早期消息
    _make_messages(db, conv_id, turns=1, start=5)
    recent2 = chat_service._recent_history_messages(db, conv_id)
    fake.content = "合并摘要：保留了问题1与问题2的核心信息。"
    merged = rolling_summary.get_summary_for_prompt(db, conv, recent2, llm=fake)

    assert merged == fake.content
    assert len(fake.prompts) == 2
    prompt_text2 = fake.prompts[1][1]["content"]
    assert "用户目标：了解问题1" in prompt_text2, "增量更新应携带已有摘要"
    assert "问题2" in prompt_text2 and "回答2" in prompt_text2
    db.refresh(conv)
    assert conv.summary == fake.content
    assert conv.summary_upto_message_id == recent2[0].id - 1


@requires_mysql
def test_rolling_summary_failure_keeps_old_summary(conv_fixture):
    """摘要 LLM 失败：返回旧摘要（None），游标与摘要字段不更新，不抛异常。"""
    db, conv_id = conv_fixture
    _make_messages(db, conv_id, turns=4)
    recent = chat_service._recent_history_messages(db, conv_id)
    conv = db.get(Conversation, conv_id)

    assert rolling_summary.get_summary_for_prompt(db, conv, recent, llm=_BoomLLM()) is None
    db.refresh(conv)
    assert conv.summary is None and conv.summary_upto_message_id is None


@requires_mysql
def test_rolling_summary_disabled_skips_llm(conv_fixture, monkeypatch):
    """配置关闭时不调用 LLM，直接返回已有摘要。"""
    db, conv_id = conv_fixture
    _make_messages(db, conv_id, turns=4)
    recent = chat_service._recent_history_messages(db, conv_id)
    conv = db.get(Conversation, conv_id)
    fake = _FakeSummaryLLM()
    monkeypatch.setattr(settings, "ROLLING_SUMMARY_ENABLED", False)
    assert rolling_summary.get_summary_for_prompt(db, conv, recent, llm=fake) is None
    assert fake.prompts == []


# ---------------- 3. 编排集成：ask 透传 summary 且不写缓存 ----------------

def _fake_answer_result():
    return AnswerResult(
        answer="答案。", chunks=[], doc_names={}, refused=False,
        top_score=0.9, degraded=False, retrieval_ms=1.0, llm_ms=1.0, total_tokens=10,
    )


@requires_mysql
@requires_redis
def test_ask_passes_summary_and_skips_cache_write(monkeypatch):
    """带滚动摘要的问答：generate_answer 收到 summary；结果不写 QA 缓存。"""
    captured: dict = {}

    def _fake_generate(query, kb_id, *, db=None, llm=None, dense_retriever=None,
                       reranker=None, message_id=None, history=None, summary=None):
        captured["history"] = history
        captured["summary"] = summary
        return _fake_answer_result()

    monkeypatch.setattr(chat_service, "generate_answer", _fake_generate)

    db = SessionLocal()
    admin = db.query(User).filter(User.username == "admin").first()
    assert admin is not None, "需先运行 scripts/init_admin.py 创建 admin"
    kb = KnowledgeBase(name=f"summary-{uuid.uuid4().hex[:8]}", description="滚动摘要测试")
    db.add(kb)
    db.commit()
    db.refresh(kb)
    conv = chat_service.create_conversation(db, admin.id, kb.id)
    try:
        _make_messages(db, conv.id, turns=4)
        db.refresh(conv)
        fake = _FakeSummaryLLM("早期对话摘要：问题1~问题2。")
        query = f"最新追问-{uuid.uuid4().hex[:6]}"
        result = chat_service.ask(db, conv, query, llm=fake)

        assert captured["summary"] == fake.content
        assert captured["history"] and len(captured["history"]) == 6
        assert result["cache_hit"] is False
        # 带摘要生成的答案不应进入 QA 缓存
        version = db.get(KnowledgeBase, kb.id).version
        assert qa_cache.get(query, kb.id, version) is None
    finally:
        conv_row = db.get(Conversation, conv.id)
        if conv_row is not None:
            db.delete(conv_row)
            db.commit()
        kb_row = db.get(KnowledgeBase, kb.id)
        if kb_row is not None:
            db.delete(kb_row)
            db.commit()
        db.close()
