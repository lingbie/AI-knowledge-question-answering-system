"""Day 30 会话管理 + QA 缓存测试

分五类：
1. 纯单元（无需 infra）：qa_cache._key 格式（kb_id + version + sha256、跨库/跨版本可区分）
2. 缓存集成（需 Redis）：set/get 往返、TTL、version 递增失效、未命中、缓存开关关闭降级
3. 问答落库编排（需 MySQL + Redis，mock generate_answer 免重型 infra）：ask 落库 user/assistant 消息 +
   citations_json + 会话标题更新 + 缓存写入 + 二次命中短路（不再调用生成）+ 拒答空引用缓存
4. 会话 API CRUD（需 MySQL）：创建/列表/详情/删除 + 知识库不存在 404 + 401 未认证 + 403 越权
5. 全链路 e2e（需 MySQL+Qdrant+Redis+Key）：真实检索 ask 两次 -> 首次写 retrieval_logs + Redis、
   二次命中缓存不再生成；经 GET detail / citations API 验证落库与引用。生成环节用假 LLM
   固定输出，避免大模型措辞波动把编排正确的链路误判为失败（语义正确性由 test_refusal_sse 负责）

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_conversation_cache.py -v -s
"""
import io
import uuid

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import text as sql_text

from app.core.config import settings
from app.core.database import SessionLocal, engine
from app.core.redis import redis_client
from app.core.security import create_access_token, hash_password
from app.main import app
from app.models import Conversation, KnowledgeBase, Message, RetrievalLog, User
from app.services.chat import chat_service
from app.services.ingestion.storage import remove_kb_dir
from app.services.llm.siliconflow_service import LLMResponse
from app.services.rag import qa_cache
from app.services.rag.rag_service import AnswerResult
from app.services.retrieval import index_status
from app.services.retrieval.bm25_retriever import clear_bm25_index
from app.services.retrieval.dense_retriever import DenseRetriever, RetrievedChunk
from app.services.retrieval.qdrant_service import QdrantService


# ---------------- 通用构造 ----------------

def _chunk(i, content, doc_id=1, page=1, section="第一节", score=0.9):
    return RetrievedChunk(
        chunk_id=i, score=score, content=content, kb_id=1, document_id=doc_id,
        chunk_no=i, page_no=page, section_title=section, source="rerank",
    )


def _fake_ans(chunks, doc_names, answer="Self-Attention 通过 QKV 计算注意力权重。"):
    return AnswerResult(
        answer=answer, chunks=chunks, doc_names=doc_names, refused=False,
        top_score=0.95, degraded=False, retrieval_ms=12.0, llm_ms=34.0, total_tokens=55,
    )


class _CannedLLM:
    """固定输出的假 LLM：只替换生成环节，检索仍然真实。

    本用例的主张是“ask 的落库 / 检索日志 / 缓存编排”，而大模型偶发把正确答案说成
    “资料中并未给出……”会命中第二层软拒答，把编排正确的链路判成失败（全量跑偶红的根源）。
    真实生成的语义正确性由 test_refusal_sse.py 的拒答 e2e 负责，不在此处重复承担。
    """

    content = "Self-Attention 的计算过程：对 Q 与 K 做点积、除以 sqrt(d) 缩放，经 Softmax 归一化后对 Value 加权求和。"

    def chat(self, messages):
        return LLMResponse(
            content=self.content, model="canned", prompt_tokens=800,
            completion_tokens=40, total_tokens=840, latency_ms=120.0, finish_reason="stop",
        )


# ---------------- infra 探测 ----------------

def _mysql_available() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(sql_text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


def _qdrant_available() -> bool:
    try:
        QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT, timeout=5).get_collections()
        return True
    except Exception:  # noqa: BLE001
        return False


def _redis_available() -> bool:
    try:
        return redis_client.ping()
    except Exception:  # noqa: BLE001
        return False


def _key_configured() -> bool:
    k = settings.SILICONFLOW_API_KEY
    return bool(k) and not k.startswith("sk-xxxx")


requires_mysql = pytest.mark.skipif(not _mysql_available(), reason="会话 API/落库测试需 MySQL")
requires_redis = pytest.mark.skipif(not _redis_available(), reason="QA 缓存测试需 Redis")
requires_infra = pytest.mark.skipif(
    not (_mysql_available() and _qdrant_available() and _redis_available() and _key_configured()),
    reason="问答落库全链路 e2e 需 MySQL + Qdrant + Redis + 有效 API Key",
)

client = TestClient(app)
ADMIN = {"username": "admin", "password": "admin123"}


@pytest.fixture()
def auth_header() -> dict:
    res = client.post("/api/auth/login", json=ADMIN)
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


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


# ---------------- 1. 纯单元：缓存 Key ----------------

def test_qa_cache_key_format():
    """Key = qa:{kb_id}:{kb_version}:{sha256(query)}。"""
    import hashlib
    key = qa_cache._key(7, 3, "什么是自注意力")
    h = hashlib.sha256("什么是自注意力".encode("utf-8")).hexdigest()
    assert key == f"qa:7:3:{h}"


def test_qa_cache_key_distinguishes_kb_and_version():
    """同 query 在不同 kb_id / kb_version 下 Key 不同（修正跨库碰撞 + version 失效基础）。"""
    q = "同一问题"
    assert qa_cache._key(1, 1, q) != qa_cache._key(2, 1, q)   # 跨库
    assert qa_cache._key(1, 1, q) != qa_cache._key(1, 2, q)   # 跨版本
    assert qa_cache._key(1, 1, q) == qa_cache._key(1, 1, q)   # 确定性


# ---------------- 2. 缓存集成（需 Redis） ----------------

@requires_redis
def test_qa_cache_set_get_roundtrip(clean_qa):
    kb, ver = 900, 1
    q = f"注意力机制-{uuid.uuid4().hex[:6]}"
    payload = {"answer": "A", "citations": [{"chunk_id": 1}], "refused": False,
               "top_score": 0.9, "degraded": False}
    assert qa_cache.get(q, kb, ver) is None
    qa_cache.set(q, kb, ver, payload)
    got = qa_cache.get(q, kb, ver)
    assert got == payload


@requires_redis
def test_qa_cache_ttl(clean_qa):
    kb, ver = 901, 1
    q = f"ttl-{uuid.uuid4().hex[:6]}"
    qa_cache.set(q, kb, ver, {"answer": "x"})
    ttl = redis_client.ttl(qa_cache._key(kb, ver, q))
    assert 0 < ttl <= settings.QA_CACHE_TTL_SECONDS


@requires_redis
def test_qa_cache_version_invalidation(clean_qa):
    """文档变更使 kb.version 递增 -> 旧 version 的 key 不再命中（自然失效）。"""
    q = f"失效-{uuid.uuid4().hex[:6]}"
    qa_cache.set(q, 902, 1, {"answer": "v1"})
    assert qa_cache.get(q, 902, 1) is not None
    assert qa_cache.get(q, 902, 2) is None   # 版本 +1 后未命中


@requires_redis
def test_qa_cache_disabled_degrades(clean_qa, monkeypatch):
    """缓存关闭时 get 恒为 None、set 不写入。"""
    monkeypatch.setattr(settings, "QA_CACHE_ENABLED", False)
    q = f"off-{uuid.uuid4().hex[:6]}"
    qa_cache.set(q, 903, 1, {"answer": "x"})
    assert qa_cache.get(q, 903, 1) is None
    assert redis_client.get(qa_cache._key(903, 1, q)) is None


# ---------------- 3. 问答落库编排（需 MySQL + Redis，mock 生成） ----------------

def _make_kb(db, admin_id):
    kb = KnowledgeBase(name=f"conv30-{uuid.uuid4().hex[:8]}", description="Day30 会话测试")
    db.add(kb)
    db.commit()
    db.refresh(kb)
    return kb


@requires_mysql
@requires_redis
def test_ask_persists_messages_citations_and_cache(clean_qa, monkeypatch):
    """ask：落库 user+assistant 消息、写 citations_json、更新会话标题、写 Redis 缓存。"""
    def _fake_generate(query, kb_id, *, db=None, llm=None, dense_retriever=None,
                       reranker=None, message_id=None, history=None, summary=None):
        return _fake_ans([_chunk(1, "Self-Attention 计算注意力权重", doc_id=11)], {11: "dl.pdf"})

    monkeypatch.setattr(chat_service, "generate_answer", _fake_generate)
    db = SessionLocal()
    admin = db.query(User).filter(User.username == "admin").first()
    assert admin is not None, "需先运行 scripts/init_admin.py 创建 admin"
    kb = _make_kb(db, admin.id)
    try:
        conv = chat_service.create_conversation(db, admin.id, kb.id)
        query = "什么是自注意力机制"
        result = chat_service.ask(db, conv, query)

        assert result["cache_hit"] is False
        assert result["refused"] is False
        assert result["conversation_id"] == conv.id
        # 会话标题被首个提问更新
        db.refresh(conv)
        assert conv.title == query
        # 两条消息：user + assistant
        msgs = db.query(Message).filter(Message.conversation_id == conv.id).order_by(Message.id).all()
        assert [m.role for m in msgs] == ["user", "assistant"]
        a_msg = db.get(Message, result["assistant_message_id"])
        assert a_msg.content.startswith("Self-Attention")
        assert a_msg.citations_json and a_msg.citations_json[0]["document_name"] == "dl.pdf"
        assert a_msg.latency_ms == 34
        # 缓存已写入
        assert qa_cache.get(query, kb.id, 1) is not None
    finally:
        db.delete(db.get(KnowledgeBase, kb.id))
        db.commit()
        db.close()


@requires_mysql
@requires_redis
def test_ask_second_call_hits_cache_without_generation(clean_qa, monkeypatch):
    """重复提问：命中缓存、短路不再调用 generate_answer。"""
    calls = {"n": 0}

    def _fake_generate(query, kb_id, *, db=None, llm=None, dense_retriever=None,
                       reranker=None, message_id=None, history=None, summary=None):
        calls["n"] += 1
        return _fake_ans([_chunk(1, "内容", doc_id=1)], {1: "a.txt"}, answer="首次生成答案")

    monkeypatch.setattr(chat_service, "generate_answer", _fake_generate)
    db = SessionLocal()
    admin = db.query(User).filter(User.username == "admin").first()
    kb = _make_kb(db, admin.id)
    try:
        conv = chat_service.create_conversation(db, admin.id, kb.id)
        query = f"缓存命中-{uuid.uuid4().hex[:6]}"
        r1 = chat_service.ask(db, conv, query)
        r2 = chat_service.ask(db, conv, query)
        assert r1["cache_hit"] is False and r2["cache_hit"] is True
        assert calls["n"] == 1                       # 第二次未触发生成
        assert r2["answer"] == "首次生成答案"          # 来自缓存
        assert r2["citations"] == r1["citations"]
        # 缓存命中也落一条新 assistant 消息
        cnt = db.query(Message).filter(
            Message.conversation_id == conv.id, Message.role == "assistant").count()
        assert cnt == 2
    finally:
        db.delete(db.get(KnowledgeBase, kb.id))
        db.commit()
        db.close()


@requires_mysql
@requires_redis
def test_ask_refusal_cached_with_empty_citations(clean_qa, monkeypatch):
    """拒答结果：assistant citations_json=[]、refused=True，并同样进入缓存。"""
    from app.services.rag.refusal import REFUSAL_TEXT

    def _fake_generate(query, kb_id, *, db=None, llm=None, dense_retriever=None,
                       reranker=None, message_id=None, history=None, summary=None):
        return AnswerResult(answer=REFUSAL_TEXT, chunks=[], doc_names={}, refused=True,
                            top_score=0.0, degraded=False, retrieval_ms=5.0, llm_ms=0.0)

    monkeypatch.setattr(chat_service, "generate_answer", _fake_generate)
    db = SessionLocal()
    admin = db.query(User).filter(User.username == "admin").first()
    kb = _make_kb(db, admin.id)
    try:
        conv = chat_service.create_conversation(db, admin.id, kb.id)
        r = chat_service.ask(db, conv, "红烧肉怎么做")
        assert r["refused"] is True and r["cache_hit"] is False
        a_msg = db.get(Message, r["assistant_message_id"])
        assert a_msg.citations_json == []
        # 二次命中缓存，仍判定拒答
        r2 = chat_service.ask(db, conv, "红烧肉怎么做")
        assert r2["cache_hit"] is True and r2["refused"] is True
    finally:
        db.delete(db.get(KnowledgeBase, kb.id))
        db.commit()
        db.close()


# ---------------- 4. 会话 API CRUD（需 MySQL） ----------------

@requires_mysql
def test_conversation_crud_api(auth_header):
    """创建 -> 列表含之 -> 详情空消息 -> 删除后不可见。"""
    db = SessionLocal()
    admin = db.query(User).filter(User.username == "admin").first()
    kb = _make_kb(db, admin.id)
    try:
        res = client.post("/api/conversations", json={"kb_id": kb.id, "title": "API 会话"},
                          headers=auth_header)
        assert res.status_code == 201, res.text
        cid = res.json()["id"]
        assert res.json()["title"] == "API 会话" and res.json()["message_count"] == 0

        lst = client.get("/api/conversations", headers=auth_header).json()
        assert any(c["id"] == cid for c in lst)

        detail = client.get(f"/api/conversations/{cid}", headers=auth_header)
        assert detail.status_code == 200, detail.text
        assert detail.json()["messages"] == []

        dele = client.delete(f"/api/conversations/{cid}", headers=auth_header)
        assert dele.status_code == 200, dele.text
        assert client.get(f"/api/conversations/{cid}", headers=auth_header).status_code == 404
    finally:
        db.delete(db.get(KnowledgeBase, kb.id))
        db.commit()
        db.close()


@requires_mysql
def test_conversation_create_kb_404(auth_header):
    res = client.post("/api/conversations", json={"kb_id": 99999999}, headers=auth_header)
    assert res.status_code == 404


@requires_mysql
def test_conversation_401_without_token():
    assert client.get("/api/conversations").status_code == 401
    assert client.post("/api/conversations", json={"kb_id": 1}).status_code == 401


@requires_mysql
def test_conversation_ownership_403(auth_header):
    """越权：学生访问 admin 的会话 -> 403；admin 仍可访问。"""
    db = SessionLocal()
    admin = db.query(User).filter(User.username == "admin").first()
    kb = _make_kb(db, admin.id)
    stu = User(username=f"stu-{uuid.uuid4().hex[:8]}", password_hash=hash_password("stu123456"),
               role="student", status="active")
    db.add(stu)
    db.commit()
    db.refresh(stu)
    try:
        conv = chat_service.create_conversation(db, admin.id, kb.id)
        stu_token = create_access_token(stu.id, extra={"role": "student"})
        assert client.get(f"/api/conversations/{conv.id}",
                          headers={"Authorization": f"Bearer {stu_token}"}).status_code == 403
        assert client.get(f"/api/conversations/{conv.id}", headers=auth_header).status_code == 200
    finally:
        db.delete(db.get(KnowledgeBase, kb.id))
        db.delete(db.get(User, stu.id))
        db.commit()
        db.close()


# ---------------- 5. 全链路 e2e（需 MySQL+Qdrant+Redis+Key） ----------------

DOC_TEXT = (
    "第一章 Transformer 与注意力机制\n\n"
    "Self-Attention 自注意力机制是 Transformer 架构的核心组件。它通过 Query、Key、Value 三组向量"
    "计算注意力权重，经 Softmax 归一化后对 Value 加权求和，从而捕捉长距离依赖关系。\n\n"
    "第二章 卷积神经网络\n\n"
    "卷积神经网络 CNN 通过卷积核在局部感受野内逐层提取图像的空间层次特征，池化层用于降低特征维度。"
)


@pytest.fixture()
def test_collection(monkeypatch):
    name = f"test_conv30_{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(settings, "QDRANT_COLLECTION", name)
    yield name
    QdrantService(collection=name).delete_collection()


@pytest.fixture()
def clean_redis_index():
    """只删除本用例期间新增的 index:* 键。

    index:* 存的是入库进度，全局清除会把用户此时正在上传的真实教材进度一并抹掉，
    前端轮询会因此看不到状态。
    """
    try:
        before = set(redis_client.keys("index:*"))
    except Exception:  # noqa: BLE001
        before = set()
    yield
    try:
        new = [k for k in redis_client.keys("index:*") if k not in before]
        if new:
            redis_client.delete(*new)
    except Exception:  # noqa: BLE001
        pass


def _build_kb(auth_header, collection):
    kb_id = client.post(
        "/api/kb", json={"name": f"conv30-{uuid.uuid4().hex[:8]}"}, headers=auth_header
    ).json()["id"]
    up = client.post(
        f"/api/kb/{kb_id}/documents",
        headers=auth_header,
        files={"file": ("ai_course.txt", io.BytesIO(DOC_TEXT.encode("utf-8")), "text/plain")},
    )
    assert up.status_code == 201, up.text
    retriever = DenseRetriever(qdrant=QdrantService(collection=collection))
    return kb_id, retriever


def _clear_kb_cache(kb_id: int) -> None:
    """删除本用例知识库的 QA 缓存键。

    缓存 Key 含 kb_id，而 kb_id 来自自增、本用例独占，因此只需清扫
    qa:{kb_id}:* 这一个命名空间。不包办全局 qa:*：全局扫描/删除会把其他用例与
    并行运行的开发服务拉进来，使用例之间靠运气管隔（TTL 1 小时，残留可跨运行存活）。
    """
    try:
        keys = redis_client.keys(f"qa:{kb_id}:*")
        if keys:
            redis_client.delete(*keys)
    except Exception:  # noqa: BLE001
        pass


def _cleanup_kb(kb_id):
    clear_bm25_index(kb_id)
    _clear_kb_cache(kb_id)
    db = SessionLocal()
    try:
        kb = db.get(KnowledgeBase, kb_id)
        if kb is not None:
            remove_kb_dir(kb_id)
            db.delete(kb)
            db.commit()
        index_status.clear_kb_status(kb_id)
    finally:
        db.close()


@requires_infra
def test_ask_end_to_end_persist_log_and_cache(auth_header, test_collection, clean_qa, clean_redis_index):
    """全链路 ask 两次：首次真实检索（Embedding + Qdrant + BM25 + RRF + Rerank）并落库
    user/assistant + retrieval_logs + 引用 + Redis；二次命中缓存不再生成、不新增日志。

    只把生成环节换成假 LLM（见 _CannedLLM），检索与落库均为真实链路。
    """
    kb_id, retriever = _build_kb(auth_header, test_collection)
    llm = _CannedLLM()
    db = SessionLocal()
    try:
        admin = db.query(User).filter(User.username == "admin").first()
        conv = chat_service.create_conversation(db, admin.id, kb_id)
        query = "Self-Attention 自注意力机制如何计算注意力权重"
        version = db.get(KnowledgeBase, kb_id).version
        cache_key = qa_cache._key(kb_id, version, query)
        # 新库 id 从自增而来、本用例独占，但仍先精确删除一次将读到的 Key：
        # “首次未命中”是本用例的前提，不能依赖别人没写过缓存（TTL 1 小时内可跨运行存活）
        redis_client.delete(cache_key)

        r1 = chat_service.ask(db, conv, query, dense_retriever=retriever, llm=llm)
        assert r1["cache_hit"] is False, (
            f"kb_id={kb_id} 为本次新建，不应命中缓存；命中说明 Key 被复用或有残留"
        )
        assert r1["refused"] is False, (
            f"真实检索不应硬拒答：top_score={r1['top_score']} degraded={r1['degraded']} "
            f"answer={r1['answer'][:40]!r}"
        )
        assert r1["citations"], (
            f"引用列表为空：top_score={r1['top_score']} degraded={r1['degraded']}"
        )
        assert any(c["document_name"] == "ai_course.txt" for c in r1["citations"])

        a1 = db.get(Message, r1["assistant_message_id"])
        assert a1.citations_json and len(a1.citations_json) == len(r1["citations"])
        assert a1.content == llm.content, "假 LLM 的答案应完整落库"
        # 检索日志已按 assistant message_id 落库
        logs1 = db.query(RetrievalLog).filter(RetrievalLog.message_id == a1.id).count()
        assert logs1 == 1, f"应恰有 1 条检索日志，实际 {logs1}"

        # 二次提问：命中缓存，短路不再生成 -> 不新增检索日志
        r2 = chat_service.ask(db, conv, query, dense_retriever=retriever, llm=llm)
        assert r2["cache_hit"] is True, f"同 kb 同版本同问题应命中缓存；Redis Key={cache_key!r}"
        assert r2["citations"] == r1["citations"]
        a2 = db.get(Message, r2["assistant_message_id"])
        assert db.query(RetrievalLog).filter(RetrievalLog.message_id == a2.id).count() == 0

        # 会话详情含 4 条消息（2 user + 2 assistant）
        detail = client.get(f"/api/conversations/{conv.id}", headers=auth_header).json()
        assert detail["message_count"] == 4 and len(detail["messages"]) == 4

        # assistant 消息引用可经 Day28 citations API 取回（source=stored）
        cit = client.get(f"/api/messages/{a1.id}/citations", headers=auth_header).json()
        assert cit["source"] == "stored" and cit["count"] == len(r1["citations"])
        print(f"\n[Day30 问答落库 e2e] citations={len(r1['citations'])} "
              f"top_score={r1['top_score']:.3f} answer={r1['answer'][:40]}...")
    finally:
        db.close()
        _cleanup_kb(kb_id)
