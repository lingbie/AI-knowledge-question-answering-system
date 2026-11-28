"""流式问答落库测试（缺陷修复：SSE 链路原先不落会话 / 消息 / 检索日志）

覆盖：
1. 首问自动建会话：meta 回传 conversation_id，conversations / messages / retrieval_logs 落库，
   全库问答（kb_id=None）也能建会话，标题取首个提问
2. 续问同一会话：会话不增、消息成对增加、标题不被后续提问覆盖
3. 全库会话不走 QA 缓存（两次同问各自记一条检索日志、Redis 无 qa:* 键）
4. 具体库会话走 QA 缓存（第二次 done.cache_hit=True 且不新增检索日志）
5. 生成中断：已生成部分仍回填 assistant 消息且不写缓存
6. 客户端提前关闭流（GeneratorExit 路径）：不遗留空 assistant 消息
7. 会话归属与存在性：不存在 404、他人会话 403、无 token 401

检索与 LLM 均 monkeypatch（不需 Qdrant / API Key）；落库需 MySQL，缓存用例需 Redis。
运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_stream_persist.py -v -s
"""
import json
import time
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text as sql_text

from app.core.database import SessionLocal, engine
from app.core.redis import redis_client
from app.core.security import create_access_token, hash_password
from app.main import app
from app.models import Conversation, KnowledgeBase, Message, RetrievalLog, User
from app.services.chat import chat_service
from app.services.llm.siliconflow_service import LLMResponse
from app.services.rag import qa_cache, stream_service
from app.services.retrieval import query_rewriter
from app.services.retrieval.dense_retriever import RetrievedChunk
from app.services.retrieval.retrieval_pipeline import RetrievalResult

client = TestClient(app)
ADMIN = {"username": "admin", "password": "admin123"}


# ---------------- infra 探测 ----------------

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


requires_mysql = pytest.mark.skipif(not _mysql_available(), reason="落库测试需 MySQL")
requires_redis = pytest.mark.skipif(not _redis_available(), reason="QA 缓存用例需 Redis")


# ---------------- 伪造检索与 LLM ----------------

def _chunk(i, content="Self-Attention 通过 QKV 计算注意力权重", doc_id=11, page=3,
           section="第一节", score=0.9):
    return RetrievedChunk(
        chunk_id=i, score=score, content=content, kb_id=1, document_id=doc_id,
        chunk_no=i, page_no=page, section_title=section, source="rerank",
    )


def _rr(chunks, degraded=False, total_ms=30.0):
    return RetrievalResult(
        chunks=chunks, rrf_hits=chunks, hybrid_ms=total_ms * 0.6,
        rerank_ms=total_ms * 0.4, total_ms=total_ms, degraded=degraded,
    )


class _FakeStreamLLM:
    """伪造流式 LLM：按 pieces 逐段产出，raise_after 指定在第 N 段抛异常。"""

    def __init__(self, pieces, raise_after=None):
        self._pieces = pieces
        self._raise_after = raise_after
        self.messages = None  # 记录最近一次收到的 Prompt（多轮上下文断言用）

    def stream(self, messages):
        self.messages = messages
        for i, p in enumerate(self._pieces):
            if self._raise_after is not None and i == self._raise_after:
                raise RuntimeError("上游连接中断")
            yield p


class _FakeRewriteLLM:
    """伪造追问改写 LLM：固定输出独立检索查询，并记录收到的 Prompt。"""

    def __init__(self, content="自注意力机制的计算复杂度"):
        self.content = content
        self.prompts: list = []

    def chat(self, messages, **kwargs):
        self.prompts.append(messages)
        return LLMResponse(content=self.content, model="fake-rewrite")


def _patch_stream(monkeypatch, result=None, pieces=None, raise_after=None, llm=None,
                  rewriter=None):
    """替换 answer_stream 用到的检索 / 文档名解析 / 默认 LLM / 追问改写 LLM（模块级名字）。"""
    monkeypatch.setattr(
        stream_service, "retrieve",
        lambda q, kb=None, **kw: result or _rr([_chunk(1)]),
    )
    monkeypatch.setattr(
        stream_service, "_resolve_doc_names",
        lambda db, chunks: {c.document_id: "ai_course.txt" for c in chunks},
    )
    monkeypatch.setattr(
        stream_service, "_default_llm",
        llm or _FakeStreamLLM(pieces or ["答案第一段。", "答案第二段。"], raise_after),
    )
    monkeypatch.setattr(query_rewriter, "_llm", rewriter or _FakeRewriteLLM())


# ---------------- SSE 调用与结果解析 ----------------

def _login() -> dict:
    res = client.post("/api/auth/login", json=ADMIN)
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def _sse(payload: dict, headers: dict) -> list[tuple[str, dict]]:
    """发起一次流式问答，返回解析后的 (event, data) 序列。"""
    out: list[tuple[str, dict]] = []
    with client.stream("POST", "/api/chat/stream", json=payload, headers=headers) as r:
        assert r.status_code == 200, f"HTTP {r.status_code}"
        cur = None
        for line in r.iter_lines():
            if line.startswith("event:"):
                cur = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                out.append((cur, json.loads(line.split(":", 1)[1])))
    return out


def _meta(events):
    return next(d for n, d in events if n == "meta")


def _done(events):
    return next(d for n, d in reversed(events) if n == "done")


def _tokens(events):
    return "".join(d for n, d in events if n == "token")


# ---------------- fixtures ----------------

@pytest.fixture()
def auth_header() -> dict:
    return _login()


@pytest.fixture()
def reap():
    """用例结束后删除本次创建的会话与知识库，保证零污染（消息/日志随 ORM 级联）。

    两段分开提交：同一次 flush 里先删会话再删知识库会让知识库的 DB 级联与 ORM 级联重叠，
    触发 SAWarning（delete matched 0）。
    """
    created: dict = {"conv": [], "kb": []}
    yield created
    db = SessionLocal()
    try:
        for cid in created["conv"]:
            c = db.get(Conversation, cid)
            if c is not None:
                db.delete(c)
        db.commit()
        for kid in created["kb"]:
            k = db.get(KnowledgeBase, kid)
            if k is not None:
                db.delete(k)
        db.commit()
    finally:
        db.close()


@pytest.fixture()
def clean_qa():
    """只删除本用例期间**新增**的 qa:* 键。

    不做全局 delete qa:*：那会把并行运行的开发服务的合法缓存一起抹掉，
    而且用例之间的隔离本应来自「只读只写自己的空域」，不能靠碰巧有人帮我洗了库。
    """
    try:
        before = set(redis_client.keys("qa:*"))
    except Exception:  # noqa: BLE001
        before = set()
    yield
    try:
        new = [k for k in redis_client.keys("qa:*") if k not in before]
        if new:
            redis_client.delete(*new)
    except Exception:  # noqa: BLE001
        pass


def _msgs_of(db, conv_id):
    return (
        db.query(Message).filter(Message.conversation_id == conv_id)
        .order_by(Message.id.asc()).all()
    )


def _log_count(db, message_id):
    return db.query(RetrievalLog).filter(RetrievalLog.message_id == message_id).count()


# ---------------- 1. 首问自动建会话并落库 ----------------

@requires_mysql
def test_first_ask_persists_conversation_messages_and_log(monkeypatch, reap, clean_qa):
    """全库问答（kb_id=None）首问：建会话 + user/assistant 两条消息 + 关联检索日志 + 标题取首问。"""
    _patch_stream(monkeypatch, pieces=["自注意力机制", "通过 QKV 加权求和。"])
    q = f"什么是自注意力机制 {uuid.uuid4().hex[:8]}"

    events = _sse({"query": q, "kb_id": None}, _login())
    meta = _meta(events)
    reap["conv"].append(meta["conversation_id"])

    assert meta["kb_id"] is None, "全库会话的 kb_id 应为 NULL"
    assert _tokens(events) == "自注意力机制通过 QKV 加权求和。"

    db = SessionLocal()
    try:
        conv = db.get(Conversation, meta["conversation_id"])
        assert conv is not None and conv.kb_id is None
        assert conv.title == q, "首个提问应成为会话标题"
        msgs = _msgs_of(db, conv.id)
        assert [m.role for m in msgs] == ["user", "assistant"]
        assert msgs[0].content == q
        assert msgs[1].content == "自注意力机制通过 QKV 加权求和。"
        assert msgs[1].id == meta["message_id"]
        assert msgs[1].citations_json, "引用应落库到 citations_json"
        assert msgs[1].citations_json[0]["document_name"] == "ai_course.txt"
        assert _log_count(db, msgs[1].id) == 1, "检索日志须关联到 assistant 消息"
    finally:
        db.close()


# ---------------- 2. 续问同一会话 ----------------

@requires_mysql
def test_second_ask_reuses_conversation(monkeypatch, reap, clean_qa):
    """带 conversation_id 续问：会话不增、消息成对增加、标题不被后续提问覆盖。"""
    _patch_stream(monkeypatch, pieces=["第一段。", "第二段。"])
    header = _login()
    q1 = f"第一个问题 {uuid.uuid4().hex[:8]}"

    conv_id = _meta(_sse({"query": q1, "kb_id": None}, header))["conversation_id"]
    reap["conv"].append(conv_id)
    meta2 = _meta(_sse({"query": "第二个问题", "conversation_id": conv_id}, header))
    assert meta2["conversation_id"] == conv_id, "续问必须落在同一会话"

    db = SessionLocal()
    try:
        conv = db.get(Conversation, conv_id)
        msgs = _msgs_of(db, conv_id)
        assert len(msgs) == 4, [m.content for m in msgs]
        assert [m.role for m in msgs] == ["user", "assistant", "user", "assistant"]
        assert conv.title == q1, "标题只由首个提问决定"
        assert msgs[3].content == "第一段。第二段。"
    finally:
        db.close()


# ---------------- 2b. 多轮上下文 ----------------

@requires_mysql
def test_followup_injects_history_into_prompt(monkeypatch, reap, clean_qa):
    """续问：历史注入生成 Prompt，且检索 query 先经历史改写为独立查询（不再直接用原话）。"""
    fake = _FakeStreamLLM(["自注意力用 QKV 加权求和。"])
    fake_rw = _FakeRewriteLLM()
    seen: list[str] = []
    _patch_stream(monkeypatch, llm=fake, rewriter=fake_rw)
    # 覆盖检索桩：记录实际用于检索的 query
    monkeypatch.setattr(
        stream_service, "retrieve",
        lambda q, kb=None, **kw: (seen.append(q) or _rr([_chunk(1)])),
    )
    header = _login()
    q1 = f"什么是自注意力机制 {uuid.uuid4().hex[:8]}"
    q2 = "它的计算复杂度是多少"

    conv_id = _meta(_sse({"query": q1, "kb_id": None}, header))["conversation_id"]
    reap["conv"].append(conv_id)
    assert [m["role"] for m in fake.messages] == ["system", "user"], "首问不带历史"
    assert seen == [q1] and not fake_rw.prompts, "首问不触发追问改写"

    _sse({"query": q2, "conversation_id": conv_id}, header)
    msgs = fake.messages
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert q1 in msgs[1]["content"]
    assert "自注意力用 QKV 加权求和。" in msgs[2]["content"]
    assert q2 in msgs[3]["content"]
    # 检索用改写后的独立查询；改写 Prompt 里带上了上一轮问答
    assert seen[-1] == "自注意力机制的计算复杂度"
    assert q1 in fake_rw.prompts[0]


def test_recent_history_trims_by_limit_and_budget():
    """_recent_history：倒序取最近 limit 条 -> 按字符预算从新到旧保留 -> 翻回时间正序。"""
    from app.models import Message as M

    class _FakeDB:
        def __init__(self, rows):
            self.rows, self.n = rows, None

        def query(self, *a, **k):
            return self

        def filter(self, *a, **k):
            return self

        def order_by(self, *a, **k):
            return self

        def limit(self, n):
            self.n = n
            return self

        def all(self):
            return self.rows[: self.n]

    rows = [
        M(id=5, conversation_id=1, role="assistant", content="A5"),
        M(id=4, conversation_id=1, role="user", content="U4"),
        M(id=3, conversation_id=1, role="assistant", content="A3"),
        M(id=2, conversation_id=1, role="user", content="U2"),
    ]
    assert chat_service._recent_history(_FakeDB(rows), 1, limit=3, char_budget=100) == [
        {"role": "assistant", "content": "A3"},
        {"role": "user", "content": "U4"},
        {"role": "assistant", "content": "A5"},
    ]
    assert chat_service._recent_history(_FakeDB(rows), 1, limit=10, char_budget=3) == [
        {"role": "assistant", "content": "A5"},
    ], "预算放不下第二条时只保留最新一条"


# ---------------- 3. 全库会话走公共库聚合缓存 ----------------

@requires_mysql
@requires_redis
def test_all_kb_session_uses_public_scope_cache(monkeypatch, reap, clean_qa):
    """全库会话（kb_id=None，多租户加分项 6）缓存 scope="all"、版本取公共库 version 之和：

    首问实时生成并记检索日志；二问命中缓存（不调检索 -> 无新检索日志）。
    """
    _patch_stream(monkeypatch, pieces=["全库答案。"])
    q = f"全库缓存语义问题 {uuid.uuid4().hex[:8]}"
    header = _login()
    msg_ids = []

    for i in range(2):
        events = _sse({"query": q, "kb_id": None}, header)
        meta = _meta(events)
        reap["conv"].append(meta["conversation_id"])
        msg_ids.append(meta["message_id"])
        if i == 0:
            assert _done(events).get("cache_hit") is not True, "首问应实时生成"
        else:
            assert _done(events).get("cache_hit") is True, "二问应命中 scope=all 聚合缓存"

    db = SessionLocal()
    try:
        assert _log_count(db, msg_ids[0]) == 1, "首问实时生成 -> 记一条检索日志"
        assert _log_count(db, msg_ids[1]) == 0, "二问命中缓存 -> 不再产生检索日志"
    finally:
        db.close()


# ---------------- 4. 具体库会话走缓存 ----------------

@requires_mysql
@requires_redis
def test_kb_session_hits_cache_on_second_ask(monkeypatch, reap, clean_qa):
    """具体库会话走 QA 缓存：第二次 done.cache_hit=True 且不写检索日志。"""
    _patch_stream(monkeypatch, pieces=["缓存答案。"])
    db = SessionLocal()
    admin = db.query(User).filter(User.username == "admin").first()
    assert admin is not None, "需先运行 scripts/init_admin.py 创建 admin"
    kb = KnowledgeBase(name=f"streamfix-{uuid.uuid4().hex[:8]}", description="流式落库测试")
    db.add(kb)
    db.commit()
    db.refresh(kb)
    conv = chat_service.create_conversation(db, admin.id, kb.id)
    kb_id, conv_id = kb.id, conv.id  # 关 session 前先取值（否则实例 detached 无法懒加载）
    db.close()
    reap["kb"].append(kb_id)
    reap["conv"].append(conv_id)

    q = f"缓存命中问题 {uuid.uuid4().hex[:8]}"
    header = _login()
    e1 = _sse({"query": q, "kb_id": kb_id, "conversation_id": conv_id}, header)
    assert _done(e1).get("cache_hit") is not True

    # 同会话再次提问会带多轮历史（只读缓存、不回写），缓存命中行为与首问一致
    e2 = _sse({"query": q, "kb_id": kb_id, "conversation_id": conv_id}, header)
    assert _done(e2).get("cache_hit") is True, "第二次应命中缓存"
    assert _tokens(e2) == "缓存答案。"

    db = SessionLocal()
    try:
        assert _log_count(db, _meta(e1)["message_id"]) == 1
        assert _log_count(db, _meta(e2)["message_id"]) == 0, "命中缓存不再生成，不应写检索日志"
        msgs = _msgs_of(db, conv_id)
        assert len(msgs) == 4 and msgs[3].content == "缓存答案。"
    finally:
        db.close()


# ---------------- 5. qa_cache 单元：kb_id=None 降级 ----------------

@requires_redis
def test_qa_cache_skips_none_kb():
    """kb_id=None 时读写一律降级：不产生 Key、不触 Redis、不抛异常。"""
    assert qa_cache.get("任意问题", None, 0) is None
    qa_cache.set("任意问题", None, 0, {"answer": "x"})
    assert not redis_client.keys("qa:None:*")


# ---------------- 6. 生成中断 ----------------

@requires_mysql
def test_midstream_error_persists_partial_answer(monkeypatch, reap, clean_qa):
    """流式中断：已生成的前半段仍回填，done.error=True，且不写缓存。

    必须用具体 kb_id：kb_id=None 本身就不进缓存，拿它断言「中断不写缓存」永远绿，等于没测。
    只有开启缓存的单库会话才能证明这条支路真的被 cache=False / error 卡住了。
    """
    _patch_stream(monkeypatch, pieces=["前半段。", "后半段。"], raise_after=1)
    db = SessionLocal()
    admin = db.query(User).filter(User.username == "admin").first()
    assert admin is not None, "需先运行 scripts/init_admin.py 创建 admin"
    kb = KnowledgeBase(name=f"streamfix-{uuid.uuid4().hex[:8]}", description="流式中断测试")
    db.add(kb)
    db.commit()
    db.refresh(kb)
    conv = chat_service.create_conversation(db, admin.id, kb.id)
    kb_id, conv_id = kb.id, conv.id  # 关 session 前先取值（否则实例 detached 无法懒加载）
    db.close()
    reap["kb"].append(kb_id)
    reap["conv"].append(conv_id)

    q = f"生成中断问题 {uuid.uuid4().hex[:8]}"
    events = _sse({"query": q, "kb_id": kb_id, "conversation_id": conv_id}, _login())
    assert _meta(events)["conversation_id"] == conv_id
    assert _done(events).get("error") is True

    db = SessionLocal()
    try:
        msgs = _msgs_of(db, conv_id)
        assert len(msgs) == 2
        assert msgs[1].content.startswith("前半段。"), msgs[1].content
    finally:
        db.close()
    assert not redis_client.keys(f"qa:{kb_id}:*"), "中断结果不应进缓存"


# ---------------- 7. 客户端提前关闭 ----------------

@requires_mysql
def test_client_disconnect_does_not_leave_empty_message(monkeypatch, reap, clean_qa):
    """读到首个事件即断开：会话与消息仍已落库，assistant 消息不为空（不留占位空行）。"""
    _patch_stream(monkeypatch, pieces=["较慢的答案第一段。", "第二段。"])
    q = f"客户端断开问题 {uuid.uuid4().hex[:8]}"
    header = _login()

    with client.stream("POST", "/api/chat/stream",
                       json={"query": q, "kb_id": None}, headers=header) as r:
        assert r.status_code == 200
        conv_id = None
        for line in r.iter_lines():
            if line.startswith("data:"):
                conv_id = json.loads(line.split(":", 1)[1])["conversation_id"]
                break
    assert conv_id is not None, "meta 事件应最先到达"
    reap["conv"].append(conv_id)

    db = SessionLocal()
    try:
        content = None
        for _ in range(50):  # 服务端在流关闭后回填，最多等 5s
            msgs = _msgs_of(db, conv_id)
            if len(msgs) == 2 and msgs[1].content:
                content = msgs[1].content
                break
            db.rollback()
            time.sleep(0.1)
        assert content is not None, "断开后 assistant 消息必须被回填（不留空行）"
    finally:
        db.close()


# ---------------- 8. 归属与存在性 ----------------

@requires_mysql
def test_stream_conversation_errors(auth_header, reap):
    """无 token 401、会话不存在 404、他人会话 403（均在响应开始前以标准状态码返回）。"""
    assert client.post("/api/chat/stream", json={"query": "x"}).status_code == 401
    assert client.post(
        "/api/chat/stream", json={"query": "x", "conversation_id": 999999},
        headers=auth_header,
    ).status_code == 404

    db = SessionLocal()
    admin = db.query(User).filter(User.username == "admin").first()
    stu = User(username=f"stu-{uuid.uuid4().hex[:8]}", password_hash=hash_password("stu123456"),
               role="student", status="active")
    db.add(stu)
    db.commit()
    db.refresh(stu)
    try:
        conv = chat_service.create_conversation(db, admin.id, None)
        reap["conv"].append(conv.id)
        token = create_access_token(stu.id, extra={"role": "student"})
        res = client.post(
            "/api/chat/stream", json={"query": "越权提问", "conversation_id": conv.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert res.status_code == 403, res.text
    finally:
        db.delete(db.get(User, stu.id))
        db.commit()
        db.close()
