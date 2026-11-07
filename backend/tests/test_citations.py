"""Day 28 引用溯源测试

分三类：
1. 纯单元（无需 infra）：build_citations（结构/空/文档名退化/snippet 截断/分数取整）、
   citations_from_snapshot（快照还原/回表/空/无 db 占位）
2. API 集成（需 MySQL）：GET /api/messages/{id}/citations 的四种来源
   （stored / retrieval_log 回表 / stored 空列表 / none）+ 404 + 403 越权 + 401 未认证
3. 全链路 e2e（需 MySQL+Qdrant+Redis+Key）：上传->建库->generate_answer->build_citations
   ->存 message->GET citations，验证文档名回表解析、relevance_score、snippet 非空

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_citations.py -v -s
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
from app.models import (
    Conversation,
    Document,
    KnowledgeBase,
    Message,
    RetrievalLog,
    User,
)
from app.services.ingestion.storage import remove_kb_dir
from app.services.rag.citation_service import (
    SNIPPET_CHARS,
    SOURCE_LOG,
    SOURCE_NONE,
    SOURCE_STORED,
    build_citations,
    citations_from_snapshot,
    get_message_citations,
)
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


class _FakeQuery:
    def __init__(self, rows):
        self._rows = rows

    def filter(self, *a, **k):
        return self

    def all(self):
        return self._rows


class _FakeDB:
    """伪造 db.query(Document.id, Document.filename).filter(...).all() 回表。"""

    def __init__(self, rows):
        self._rows = rows

    def query(self, *a):
        return _FakeQuery(self._rows)


# ---------------- 1. 纯单元测试（无需 infra） ----------------

def test_build_citations_structure():
    """引用结构：{chunk_id, document_name, page_no, section_title, snippet, relevance_score}，保持证据顺序。"""
    chunks = [
        _chunk(101, "Self-Attention 通过 QKV 计算注意力权重", doc_id=5, page=12, section="第一章", score=0.9512),
        _chunk(102, "CNN 提取空间层次特征", doc_id=6, page=None, section=None, score=0.80),
    ]
    cits = build_citations(chunks, doc_names={5: "dl.pdf", 6: "cnn.txt"})
    assert len(cits) == 2
    c0 = cits[0]
    assert set(c0.keys()) == {
        "chunk_id", "document_name", "page_no", "section_title", "snippet", "relevance_score"
    }
    assert c0["chunk_id"] == 101
    assert c0["document_name"] == "dl.pdf"
    assert c0["page_no"] == 12 and c0["section_title"] == "第一章"
    assert c0["snippet"] == "Self-Attention 通过 QKV 计算注意力权重"
    assert c0["relevance_score"] == 0.9512
    # 第二条：页码/章节为 None，文档名解析
    assert cits[1]["document_name"] == "cnn.txt"
    assert cits[1]["page_no"] is None and cits[1]["section_title"] is None


def test_build_citations_empty():
    """空证据 -> 空引用列表。"""
    assert build_citations([]) == []
    assert build_citations([], doc_names={1: "a.pdf"}) == []


def test_build_citations_fallback_doc_name():
    """doc_names 缺失时退化：有 document_id 用「文档{id}」，无则「未知文档」。"""
    cits = build_citations([_chunk(1, "内容A", doc_id=9)], doc_names={})
    assert cits[0]["document_name"] == "文档9"
    cits2 = build_citations([_chunk(1, "内容B", doc_id=None)], doc_names={})
    assert cits2[0]["document_name"] == "未知文档"


def test_build_citations_snippet_truncated():
    """snippet 截断到 snippet_chars（默认 SNIPPET_CHARS）。"""
    long_text = "甲" * (SNIPPET_CHARS + 100)
    cits = build_citations([_chunk(1, long_text)], snippet_chars=SNIPPET_CHARS)
    assert len(cits[0]["snippet"]) == SNIPPET_CHARS
    # 自定义更短
    cits2 = build_citations([_chunk(1, long_text)], snippet_chars=10)
    assert len(cits2[0]["snippet"]) == 10


def test_build_citations_snippet_dedups_section_title():
    """正文以所属章节标题开头时，snippet 去掉重复的首行标题（Day34 修复：前端「章节」与片段首行不再重复）。"""
    cits = build_citations(
        [_chunk(1, "第一章 人工智能概述\n人工智能是计算机科学的一个分支", section="第一章 人工智能概述")]
    )
    assert cits[0]["section_title"] == "第一章 人工智能概述"
    assert cits[0]["snippet"] == "人工智能是计算机科学的一个分支"
    # 正文不以标题开头：原样保留（不误删）
    cits2 = build_citations([_chunk(2, "正文开头无标题", section="第一章")])
    assert cits2[0]["snippet"] == "正文开头无标题"
    # 标题独占整块（无后续正文）：保留标题本身，不清空
    cits3 = build_citations([_chunk(3, "仅标题", section="仅标题")])
    assert cits3[0]["snippet"] == "仅标题"


def test_build_citations_score_rounded():
    """relevance_score 保留 4 位小数。"""
    cits = build_citations([_chunk(1, "x", score=0.123456789)])
    assert cits[0]["relevance_score"] == 0.1235


def test_citations_from_snapshot_resolves_doc_name():
    """从快照 final[] 还原引用：document_id 回表解析 filename、preview->snippet、score->relevance_score。"""
    snapshot = {
        "final_count": 2,
        "final": [
            {"chunk_id": 101, "score": 0.9512, "document_id": 7, "page_no": 3,
             "section_title": "第一章", "source": "rerank", "preview": "Self-Attention 计算注意力"},
            {"chunk_id": 102, "score": 0.60, "document_id": 8, "page_no": None,
             "section_title": None, "source": "rerank", "preview": "CNN 卷积"},
        ],
    }
    db = _FakeDB([(7, "ai.pdf"), (8, "cnn.txt")])
    cits = citations_from_snapshot(snapshot, db)
    assert len(cits) == 2
    assert cits[0] == {
        "chunk_id": 101, "document_name": "ai.pdf", "page_no": 3,
        "section_title": "第一章", "snippet": "Self-Attention 计算注意力", "relevance_score": 0.9512,
    }
    assert cits[1]["document_name"] == "cnn.txt"


def test_citations_from_snapshot_empty():
    """空快照 / None / 无 final -> 空列表。"""
    assert citations_from_snapshot(None) == []
    assert citations_from_snapshot({}) == []
    assert citations_from_snapshot({"final": []}) == []


def test_citations_from_snapshot_no_db_fallback():
    """db=None 时文档名退化为「文档{id}」占位（不回表）。"""
    snapshot = {"final": [{"chunk_id": 1, "score": 0.5, "document_id": 42,
                           "page_no": None, "section_title": None, "preview": "内容"}]}
    cits = citations_from_snapshot(snapshot, None)
    assert cits[0]["document_name"] == "文档42"
    assert cits[0]["snippet"] == "内容"
    assert cits[0]["relevance_score"] == 0.5


# ---------------- 2. API 集成（需 MySQL） ----------------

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


requires_mysql = pytest.mark.skipif(not _mysql_available(), reason="citations API 集成测试需 MySQL")
requires_infra = pytest.mark.skipif(
    not (_mysql_available() and _qdrant_available() and _redis_available() and _key_configured()),
    reason="引用溯源全链路 e2e 需 MySQL + Qdrant + Redis + 有效 API Key",
)

client = TestClient(app)
ADMIN = {"username": "admin", "password": "admin123"}


@pytest.fixture()
def auth_header() -> dict:
    res = client.post("/api/auth/login", json=ADMIN)
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


class _Env:
    """集成测试的 DB 环境句柄（KB/文档/会话/学生用户），用后级联清理。"""

    def __init__(self, db, kb_id, doc_id, conv_id, student_id=None):
        self.db = db
        self.kb_id = kb_id
        self.doc_id = doc_id
        self.conv_id = conv_id
        self.student_id = student_id


def _setup_env(db) -> _Env:
    """直接建 KB + 文档（供回表 filename）+ admin 会话；学生用户按需另建。"""
    admin = db.query(User).filter(User.username == "admin").first()
    assert admin is not None, "需先运行 scripts/init_admin.py 创建 admin"
    suffix = uuid.uuid4().hex[:8]
    kb = KnowledgeBase(name=f"cit28-{suffix}", description="Day28 引用测试")
    db.add(kb)
    db.commit()
    db.refresh(kb)
    doc = Document(
        kb_id=kb.id, filename="ai_course.txt", file_type="txt", size=100,
        path=f"data/raw/{kb.id}/ai_course.txt", hash=uuid.uuid4().hex, status="completed",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    conv = Conversation(user_id=admin.id, kb_id=kb.id, title="Day28 引用测试会话")
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return _Env(db, kb.id, doc.id, conv.id)


def _teardown_env(env: _Env) -> None:
    """删学生用户 + KB；会话/消息/日志/文档经 DB 级 FK ON DELETE CASCADE 连带清理。

    只删 KB（不显式删 conversation），与 _cleanup_kb 一致：避免 ORM cascade 与 DB FK
    cascade 双路径删除同一行触发 SAWarning（DELETE expected 1 row, 0 matched）。
    """
    db = env.db
    if env.student_id is not None:
        stu = db.get(User, env.student_id)
        if stu is not None:
            db.delete(stu)   # 学生无会话，单行删除
    kb = db.get(KnowledgeBase, env.kb_id)
    if kb is not None:
        db.delete(kb)        # ORM 级联 documents + DB FK 级联 conversations->messages->logs
    db.commit()


def _add_message(env: _Env, *, content="Day28 测试回答", citations_json=None,
                 role="assistant") -> int:
    msg = Message(conversation_id=env.conv_id, role=role, content=content,
                  citations_json=citations_json)
    env.db.add(msg)
    env.db.commit()
    env.db.refresh(msg)
    return msg.id


@requires_mysql
def test_get_citations_stored(auth_header):
    """消息已存 citations_json -> source=stored，原样返回。"""
    db = SessionLocal()
    env = _setup_env(db)
    try:
        stored = [
            {"chunk_id": 1, "document_name": "ai_course.txt", "page_no": 2,
             "section_title": "第一章", "snippet": "Self-Attention 计算注意力", "relevance_score": 0.95},
        ]
        mid = _add_message(env, citations_json=stored)
        res = client.get(f"/api/messages/{mid}/citations", headers=auth_header)
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["message_id"] == mid
        assert body["source"] == SOURCE_STORED
        assert body["count"] == 1
        assert body["citations"][0]["document_name"] == "ai_course.txt"
        assert body["citations"][0]["relevance_score"] == 0.95
    finally:
        _teardown_env(env)
        db.close()


@requires_mysql
def test_get_citations_stored_empty_list(auth_header):
    """citations_json=[]（拒答无证据）-> source=stored、count=0（不回退到日志）。"""
    db = SessionLocal()
    env = _setup_env(db)
    try:
        mid = _add_message(env, citations_json=[])
        res = client.get(f"/api/messages/{mid}/citations", headers=auth_header)
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["source"] == SOURCE_STORED and body["count"] == 0
        assert body["citations"] == []
    finally:
        _teardown_env(env)
        db.close()


@requires_mysql
def test_get_citations_from_retrieval_log(auth_header):
    """消息无 citations_json 但有检索日志 -> source=retrieval_log，document_id 回表解析 filename。"""
    db = SessionLocal()
    env = _setup_env(db)
    try:
        mid = _add_message(env, citations_json=None)
        snapshot = {
            "final_count": 1,
            "final": [
                {"chunk_id": 55, "score": 0.8812, "document_id": env.doc_id, "page_no": 1,
                 "section_title": "第一章", "source": "rerank", "preview": "Self-Attention 是核心组件"},
            ],
            "degraded": False, "top_score": 0.8812,
        }
        log = RetrievalLog(message_id=mid, query="什么是自注意力", retriever_type="hybrid_rerank",
                           results_json=snapshot, latency_ms=123)
        db.add(log)
        db.commit()

        res = client.get(f"/api/messages/{mid}/citations", headers=auth_header)
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["source"] == SOURCE_LOG
        assert body["count"] == 1
        cit = body["citations"][0]
        assert cit["chunk_id"] == 55
        assert cit["document_name"] == "ai_course.txt"   # 回表解析成功
        assert cit["snippet"] == "Self-Attention 是核心组件"
        assert cit["relevance_score"] == 0.8812
    finally:
        _teardown_env(env)
        db.close()


@requires_mysql
def test_get_citations_none(auth_header):
    """消息既无 citations_json 也无检索日志 -> source=none、count=0。"""
    db = SessionLocal()
    env = _setup_env(db)
    try:
        mid = _add_message(env, citations_json=None)
        res = client.get(f"/api/messages/{mid}/citations", headers=auth_header)
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["source"] == SOURCE_NONE and body["count"] == 0
        assert body["citations"] == []
    finally:
        _teardown_env(env)
        db.close()


@requires_mysql
def test_get_citations_404(auth_header):
    """不存在的 message_id -> 404。"""
    res = client.get("/api/messages/99999999/citations", headers=auth_header)
    assert res.status_code == 404


@requires_mysql
def test_get_citations_401_without_token():
    """无 token -> 401。"""
    res = client.get("/api/messages/1/citations")
    assert res.status_code == 401


@requires_mysql
def test_get_citations_403_for_other_user(auth_header):
    """越权：学生访问 admin 的消息 -> 403。"""
    db = SessionLocal()
    env = _setup_env(db)
    try:
        mid = _add_message(env, citations_json=[
            {"chunk_id": 1, "document_name": "a.txt", "page_no": None,
             "section_title": None, "snippet": "x", "relevance_score": 0.5},
        ])
        # 建学生用户并签发其 token
        stu = User(username=f"stu-{uuid.uuid4().hex[:8]}",
                   password_hash=hash_password("stu123456"), role="student", status="active")
        db.add(stu)
        db.commit()
        db.refresh(stu)
        env.student_id = stu.id
        stu_token = create_access_token(stu.id, extra={"role": "student"})
        res = client.get(f"/api/messages/{mid}/citations",
                         headers={"Authorization": f"Bearer {stu_token}"})
        assert res.status_code == 403, res.text
        # admin 仍可访问自己的消息
        res2 = client.get(f"/api/messages/{mid}/citations", headers=auth_header)
        assert res2.status_code == 200
    finally:
        _teardown_env(env)
        db.close()


def test_get_message_citations_priority_stored_over_log():
    """get_message_citations：citations_json 非 None 时优先 stored，不查日志（纯逻辑，用轻对象验证）。"""
    # 用真实 DB 验证优先级（需 MySQL），否则跳过
    if not _mysql_available():
        pytest.skip("需 MySQL")
    db = SessionLocal()
    env = _setup_env(db)
    try:
        mid = _add_message(env, citations_json=[
            {"chunk_id": 9, "document_name": "stored.txt", "page_no": None,
             "section_title": None, "snippet": "s", "relevance_score": 0.1},
        ])
        # 同时挂一条日志，验证不会覆盖 stored
        db.add(RetrievalLog(message_id=mid, query="q", retriever_type="hybrid_rerank",
                            results_json={"final": [{"chunk_id": 1, "score": 0.9,
                                                     "document_id": env.doc_id, "preview": "log"}]}))
        db.commit()
        msg = db.get(Message, mid)
        cits, source = get_message_citations(db, msg)
        assert source == SOURCE_STORED
        assert cits[0]["document_name"] == "stored.txt"
    finally:
        _teardown_env(env)
        db.close()


# ---------------- 3. 全链路 e2e（需 MySQL+Qdrant+Redis+Key） ----------------

DOC_TEXT = (
    "第一章 Transformer 与注意力机制\n\n"
    "Self-Attention 自注意力机制是 Transformer 架构的核心组件。它通过 Query、Key、Value 三组向量"
    "计算注意力权重，经 Softmax 归一化后对 Value 加权求和，从而捕捉长距离依赖关系。\n\n"
    "第二章 卷积神经网络\n\n"
    "卷积神经网络 CNN 通过卷积核在局部感受野内逐层提取图像的空间层次特征，池化层用于降低特征维度。"
)


@pytest.fixture()
def test_collection(monkeypatch):
    name = f"test_cit28_{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(settings, "QDRANT_COLLECTION", name)
    yield name
    QdrantService(collection=name).delete_collection()


@pytest.fixture()
def clean_redis():
    """只删除本用例期间新增的 index:* key。

    全局 delete 会把并行运行的开发服务、或用户此时正在入库的真实教材进度一并抹掉。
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


def _cleanup_kb(kb_id: int) -> None:
    clear_bm25_index(kb_id)
    try:  # kb_id 由本用例独占，顺带清掉它写过的 QA 缓存（TTL 1 小时，不应留给后续用例）
        keys = redis_client.keys(f"qa:{kb_id}:*")
        if keys:
            redis_client.delete(*keys)
    except Exception:  # noqa: BLE001
        pass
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


def _build_kb(auth_header: dict, collection: str):
    kb_id = client.post(
        "/api/kb", json={"name": f"cit28-{uuid.uuid4().hex[:8]}"}, headers=auth_header
    ).json()["id"]
    up = client.post(
        f"/api/kb/{kb_id}/documents",
        headers=auth_header,
        files={"file": ("ai_course.txt", io.BytesIO(DOC_TEXT.encode("utf-8")), "text/plain")},
    )
    assert up.status_code == 201, up.text
    retriever = DenseRetriever(qdrant=QdrantService(collection=collection))
    return kb_id, retriever


@requires_infra
def test_citations_end_to_end(auth_header, test_collection, clean_redis):
    """全链路：上传->建库->generate_answer->build_citations->存 message->GET citations。"""
    from app.services.rag.rag_service import generate_answer

    kb_id, retriever = _build_kb(auth_header, test_collection)
    db = SessionLocal()
    try:
        query = "Self-Attention 自注意力机制如何计算注意力权重"
        ans = generate_answer(query, kb_id, db=db, dense_retriever=retriever)
        assert ans.chunks and not ans.refused
        cits = build_citations(ans.chunks, ans.doc_names)
        assert cits, "引用列表为空"
        # 文档名回表解析成功
        assert any(c["document_name"] == "ai_course.txt" for c in cits), cits
        assert all(c["snippet"] for c in cits)
        assert all(c["relevance_score"] is not None for c in cits)

        # 落库为 assistant 消息 + 检索日志，再经 API 取回
        admin = db.query(User).filter(User.username == "admin").first()
        conv = Conversation(user_id=admin.id, kb_id=kb_id, title="Day28 e2e")
        db.add(conv)
        db.commit()
        db.refresh(conv)
        msg = Message(conversation_id=conv.id, role="assistant", content=ans.answer,
                      citations_json=cits)
        db.add(msg)
        db.commit()
        db.refresh(msg)

        res = client.get(f"/api/messages/{msg.id}/citations", headers=auth_header)
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["source"] == SOURCE_STORED
        assert body["count"] == len(cits)
        top = body["citations"][0]
        assert top["document_name"] == "ai_course.txt"
        assert top["relevance_score"] > 0
        assert "Self-Attention" in top["snippet"] or "注意力" in top["snippet"]
        print(f"\n[Day28 引用 e2e] count={body['count']} top_score={top['relevance_score']:.3f} "
              f"doc={top['document_name']} page={top['page_no']} snippet={top['snippet'][:40]}...")
    finally:
        db.close()
        _cleanup_kb(kb_id)
