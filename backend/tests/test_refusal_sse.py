"""Day 29 拒答 + SSE 流式输出测试

分五类：
1. refusal 纯单元（无需 infra）：is_refusal_answer 标志检测、should_hard_refuse 两层判定
   （含 degraded=True 不套用阈值的坑位回归）
2. generate_answer 拒答集成（monkeypatch retrieve + FakeLLM，无需 infra）：低分硬拒答不调 LLM、
   降级低分不硬拒答仍调用、软拒答后处理检测
3. answer_stream 单元（monkeypatch retrieve + FakeStreamLLM + _resolve_doc_names，无需 infra）：
   事件顺序、正常流式、硬拒答短路、降级不拒答、软拒答、空 query、流式中断
4. API SSE（dependency_overrides + monkeypatch 会话解析与编排入口，无需 infra）：SSE 线格式解析、401
5. 全链路 e2e（需 MySQL+Qdrant+Redis+Key）：真实检索 + 真实 DeepSeek 流式，校验事件/引用/答案 grounded

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_refusal_sse.py -v -s
"""
import io
import json
import uuid

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import text as sql_text

from app.core.config import settings
from app.core.database import SessionLocal, engine
from app.core.dependencies import get_current_active_user
from app.core.redis import redis_client
from app.main import app
from app.models import Document, KnowledgeBase, User
from app.services.ingestion.storage import remove_kb_dir
from app.services.llm.siliconflow_service import LLMError, LLMResponse
from app.services.rag import rag_service
from app.services.rag import stream_service
from app.services.rag.refusal import (
    REFUSAL_TEXT,
    is_refusal_answer,
    should_hard_refuse,
)
from app.services.rag.rag_service import generate_answer
from app.services.rag.stream_service import answer_stream
from app.services.retrieval import index_status
from app.services.retrieval.bm25_retriever import clear_bm25_index
from app.services.retrieval.dense_retriever import DenseRetriever, RetrievedChunk
from app.services.retrieval.qdrant_service import QdrantService
from app.services.retrieval.retrieval_pipeline import RetrievalResult


# ---------------- 通用构造 ----------------

def _chunk(i, content="Self-Attention 通过 QKV 计算注意力权重", doc_id=1,
           page=1, section="第一章", score=0.9):
    return RetrievedChunk(
        chunk_id=i, score=score, content=content, kb_id=1, document_id=doc_id,
        chunk_no=i, page_no=page, section_title=section, source="rerank",
    )


def _rr(chunks, degraded=False, total_ms=30.0):
    return RetrievalResult(
        chunks=chunks, rrf_hits=chunks, hybrid_ms=total_ms * 0.6,
        rerank_ms=total_ms * 0.4, total_ms=total_ms, degraded=degraded,
    )


class _FakeLLM:
    """伪造非流式 LLMService.chat（供 generate_answer 集成测试）。"""

    def __init__(self, content="这是基于证据的答案。"):
        self.content = content
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        return LLMResponse(
            content=self.content, model="fake", prompt_tokens=10,
            completion_tokens=5, total_tokens=15, latency_ms=1.0,
        )


class _FakeStreamLLM:
    """伪造流式 LLMService.stream：stream() 立即计入 called，再惰性 yield 增量。"""

    def __init__(self, pieces, raise_after=None):
        self.pieces = pieces
        self.raise_after = raise_after
        self.called = 0

    def stream(self, messages, **kwargs):
        self.called += 1
        return self._gen()

    def _gen(self):
        for i, p in enumerate(self.pieces):
            if self.raise_after is not None and i >= self.raise_after:
                raise LLMError("模拟流式中断")
            yield p


def _events(gen):
    return list(gen)


def _names(events):
    return [e["event"] for e in events]


def _last_done(events):
    return events[-1]["data"]


def _tokens(events):
    return "".join(e["data"] for e in events if e["event"] == "token")


# ---------------- 1. refusal 纯单元（无需 infra） ----------------

def test_is_refusal_answer_detects_markers():
    """拒答标志检测：REFUSAL_TEXT / 抱歉 / 资料不足 / 无法回答 / 空输出均判拒答。"""
    assert is_refusal_answer(REFUSAL_TEXT) is True
    assert is_refusal_answer("抱歉，根据现有资料无法回答该问题。") is True
    assert is_refusal_answer("现有资料不足以回答您的问题。") is True
    assert is_refusal_answer("无法找到相关内容。") is True
    assert is_refusal_answer("") is True
    assert is_refusal_answer("   ") is True


def test_is_refusal_answer_normal_not_refused():
    """正常答案（即便含「没有」「无法」等单字）不应误判为拒答。"""
    assert is_refusal_answer("Self-Attention 通过 QKV 计算注意力权重，无需循环结构。") is False
    assert is_refusal_answer("卷积神经网络通过卷积核提取空间特征。") is False


def test_is_refusal_answer_no_false_positive_grounding_phrases():
    """Day 43 误报回归：引用/免责措辞出现在正常答案中（含开头）不判拒答。

    qa-014（B+树结点分裂）/ qa-009（过拟合）曾因正文含「根据现有资料」「资料中未」
    等措辞被全文子串匹配误判 refused=True，实际均为 grounded 正常答案。
    """
    assert is_refusal_answer(
        "B+树插入时结点分裂按上下限均分成两部分。以上内容根据现有资料整理。"
    ) is False
    # 免责措辞在第二句：首句无拒答话术，不判拒答
    assert is_refusal_answer(
        "这是典型的过拟合现象，可通过正则化缓解。资料中未涉及的部分请以教材为准。"
    ) is False
    assert is_refusal_answer(
        "根据现有资料，B+树插入时结点分裂的处理步骤如下：1. 关键字均分成两部分。"
    ) is False
    # 长答案首句含「资料不足」属合法表述（如过拟合成因），长度上限护栏下不判拒答
    assert is_refusal_answer(
        "当训练资料不足时，模型容易过拟合。" + "可通过正则化、Dropout 等方法缓解。" * 10
    ) is False


def test_is_refusal_answer_leading_weak_marker_refused():
    """弱拒答话术出现在短答案第一句内才判拒答（真拒答 = 整条答案就是拒答话术）。"""
    assert is_refusal_answer("很抱歉，无法回答该问题。") is True
    assert is_refusal_answer("资料不足，无法给出准确答案。") is True
    assert is_refusal_answer("经过检索，现有资料中没有红烧肉的相关内容。") is True


def test_should_hard_refuse_no_evidence():
    """无证据 -> 硬拒答。"""
    assert should_hard_refuse(RetrievalResult(chunks=[], rrf_hits=[]), 0.01) is True


def test_should_hard_refuse_low_score_reranked():
    """精排成功(degraded=False)且 top_score<阈值 -> 硬拒答。"""
    assert should_hard_refuse(_rr([_chunk(1, score=0.005)], degraded=False), 0.01) is True


def test_no_hard_refuse_when_score_ok():
    """精排成功且 top_score>=阈值 -> 不硬拒答。"""
    assert should_hard_refuse(_rr([_chunk(1, score=0.9)], degraded=False), 0.01) is False


def test_no_hard_refuse_when_degraded_low_rrf():
    """降级(degraded=True)时 top_score 是 RRF 分，即便极低也不套用阈值 -> 不硬拒答（坑位回归）。"""
    assert should_hard_refuse(_rr([_chunk(1, score=0.0001)], degraded=True), 0.01) is False


# ---------------- 2. generate_answer 拒答集成（monkeypatch retrieve + FakeLLM） ----------------

def test_generate_answer_hard_refuse_low_score(monkeypatch):
    """精排成功但 top_score 低于阈值 -> 硬拒答，不调用 LLM。"""
    monkeypatch.setattr(
        rag_service, "retrieve",
        lambda q, kb=None, **kw: _rr([_chunk(1, score=0.005)], degraded=False),
    )
    fake = _FakeLLM("不应被调用")
    res = generate_answer("随便问", kb_id=1, llm=fake)
    assert res.refused is True and res.answer == REFUSAL_TEXT
    assert fake.calls == 0
    assert res.chunks == []


def test_generate_answer_degraded_not_hard_refused(monkeypatch):
    """降级 + 极低 RRF 分：不套用阈值，仍调用 LLM（尊重 Day23 阈值坑）。"""
    monkeypatch.setattr(
        rag_service, "retrieve",
        lambda q, kb=None, **kw: _rr([_chunk(1, score=0.0001)], degraded=True),
    )
    fake = _FakeLLM("Self-Attention 是 Transformer 的核心。")
    res = generate_answer("怎么让计算机判断两句话意思接近", kb_id=1, llm=fake)
    assert fake.calls == 1
    assert res.refused is False
    assert res.degraded is True


def test_generate_answer_soft_refusal_detected(monkeypatch):
    """有证据但模型输出拒答话术 -> 后处理检测置 refused=True。"""
    monkeypatch.setattr(
        rag_service, "retrieve",
        lambda q, kb=None, **kw: _rr([_chunk(1, score=0.9)], degraded=False),
    )
    fake = _FakeLLM(REFUSAL_TEXT)
    res = generate_answer("红烧肉怎么做", kb_id=1, llm=fake)
    assert fake.calls == 1
    assert res.refused is True


# ---------------- 3. answer_stream 单元（monkeypatch retrieve + FakeStreamLLM + _resolve_doc_names） ----------------

def _patch_retrieve(monkeypatch, mod, result):
    monkeypatch.setattr(mod, "retrieve", lambda q, kb=None, **kw: result)


def _patch_resolve(monkeypatch, mapping):
    monkeypatch.setattr(stream_service, "_resolve_doc_names", lambda db, chunks: dict(mapping))


def test_answer_stream_event_order_normal(monkeypatch):
    """正常流式：status(retrieving/retrieved/generating) -> token* -> citations -> done。"""
    chunks = [_chunk(1, "Self-Attention 通过 QKV 计算注意力权重", doc_id=5, score=0.9)]
    _patch_retrieve(monkeypatch, stream_service, _rr(chunks, degraded=False))
    _patch_resolve(monkeypatch, {5: "dl.pdf"})
    fake = _FakeStreamLLM(["Self-Attention ", "用 QKV 计算注意力。"])
    events = _events(answer_stream("什么是自注意力", kb_id=1, llm=fake))

    names = _names(events)
    assert names[0] == "status" and names[-1] == "done" and names[-2] == "citations"
    stages = [e["data"]["stage"] for e in events if e["event"] == "status"]
    assert stages == ["retrieving", "retrieved", "generating"]
    assert _tokens(events) == "Self-Attention 用 QKV 计算注意力。"
    assert fake.called == 1
    done = _last_done(events)
    assert done["refused"] is False and done["citations_count"] == 1
    cits = next(e["data"] for e in events if e["event"] == "citations")
    assert cits[0]["document_name"] == "dl.pdf"


def test_answer_stream_hard_refuse_short_circuit(monkeypatch):
    """硬拒答：token=REFUSAL_TEXT、citations=[]、done(refused=True,reason)，不调用 LLM。"""
    _patch_retrieve(monkeypatch, stream_service, _rr([], degraded=False))
    fake = _FakeStreamLLM(["不应调用"])
    events = _events(answer_stream("x", kb_id=1, llm=fake))
    assert fake.called == 0
    assert _tokens(events) == REFUSAL_TEXT
    cits = next(e["data"] for e in events if e["event"] == "citations")
    assert cits == []
    done = _last_done(events)
    assert done["refused"] is True and done["reason"] == "no_evidence"


def test_answer_stream_low_score_hard_refuse(monkeypatch):
    """精排低分硬拒答：done.reason=low_score。"""
    _patch_retrieve(
        monkeypatch, stream_service, _rr([_chunk(1, score=0.005)], degraded=False)
    )
    events = _events(answer_stream("x", kb_id=1, llm=_FakeStreamLLM([])))
    done = _last_done(events)
    assert done["refused"] is True and done["reason"] == "low_score"


def test_answer_stream_degraded_not_refused(monkeypatch):
    """降级 + 极低 RRF 分：不硬拒答，正常流式（done.degraded=True, refused=False）。"""
    _patch_retrieve(
        monkeypatch, stream_service, _rr([_chunk(1, score=0.0001)], degraded=True)
    )
    _patch_resolve(monkeypatch, {})
    fake = _FakeStreamLLM(["答案内容。"])
    events = _events(answer_stream("语义改写问题", kb_id=1, llm=fake))
    assert fake.called == 1
    done = _last_done(events)
    assert done["refused"] is False and done["degraded"] is True


def test_answer_stream_soft_refusal(monkeypatch):
    """模型流式输出拒答话术 -> done.refused=True（后处理检测）。"""
    _patch_retrieve(
        monkeypatch, stream_service, _rr([_chunk(1, score=0.9)], degraded=False)
    )
    _patch_resolve(monkeypatch, {1: "a.txt"})
    events = _events(answer_stream("x", kb_id=1, llm=_FakeStreamLLM([REFUSAL_TEXT])))
    assert _tokens(events) == REFUSAL_TEXT
    assert _last_done(events)["refused"] is True


def test_answer_stream_empty_query(monkeypatch):
    """空 query：不调用检索，直接 token/citations/done(empty_query)。"""
    def _boom(*a, **k):
        raise AssertionError("空 query 不应触发检索")

    monkeypatch.setattr(stream_service, "retrieve", _boom)
    events = _events(answer_stream("   ", kb_id=1, llm=_FakeStreamLLM([])))
    assert _names(events) == ["token", "citations", "done"]
    done = _last_done(events)
    assert done["refused"] is True and done["reason"] == "empty_query"


def test_answer_stream_llm_error_midstream(monkeypatch):
    """流式中断：已发首段 token，随后 status(error) + citations + done(error=True)。"""
    _patch_retrieve(
        monkeypatch, stream_service, _rr([_chunk(1, score=0.9)], degraded=False)
    )
    _patch_resolve(monkeypatch, {1: "a.txt"})
    events = _events(answer_stream("x", kb_id=1, llm=_FakeStreamLLM(["前半。", "后半。"], raise_after=1)))
    assert _tokens(events) == "前半。"
    stages = [e["data"].get("stage") for e in events if e["event"] == "status"]
    assert "error" in stages
    done = _last_done(events)
    assert done.get("error") is True and done["refused"] is False


# ---------------- 4. API SSE（依赖覆盖 + monkeypatch，无需 infra） ----------------

client = TestClient(app)


def test_chat_stream_sse_format(monkeypatch):
    """经真实 SSE 端点：解析 event/data 行，五类事件齐全，data 可 JSON 往返。

    会话解析与落库编排（_resolve_conversation_id / _stream_events）整体换为 fake，
    使本用例只验 SSE 线格式、不触库。
    """
    from app.api import chat as chat_api

    def fake_events(conv_id, query):
        yield {"event": "meta", "data": {"conversation_id": conv_id, "message_id": 9}}
        yield {"event": "status", "data": {"stage": "retrieving"}}
        yield {"event": "token", "data": "部分"}
        yield {"event": "token", "data": "答案"}
        yield {"event": "citations", "data": [
            {"chunk_id": 1, "document_name": "a.txt", "page_no": 2,
             "section_title": "第一章", "snippet": "x", "relevance_score": 0.9}]}
        yield {"event": "done", "data": {"refused": False, "evidence_count": 1}}

    monkeypatch.setattr(chat_api, "_stream_events", fake_events)
    monkeypatch.setattr(chat_api, "_resolve_conversation_id", lambda payload, user: 1)
    app.dependency_overrides[get_current_active_user] = (
        lambda: User(id=1, username="u", role="student", status="active")
    )
    try:
        parsed = []
        with client.stream("POST", "/api/chat/stream", json={"query": "x", "kb_id": 1}) as r:
            assert r.status_code == 200
            assert r.headers["content-type"].startswith("text/event-stream")
            cur = None
            for line in r.iter_lines():
                if line.startswith("event:"):
                    cur = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    parsed.append((cur, line.split(":", 1)[1].strip()))
        names = [n for n, _ in parsed]
        for want in ("meta", "status", "token", "citations", "done"):
            assert want in names, names
        assert [json.loads(d) for n, d in parsed if n == "token"] == ["部分", "答案"]
        done = json.loads([d for n, d in parsed if n == "done"][0])
        assert done["refused"] is False
    finally:
        app.dependency_overrides.clear()


def test_chat_stream_401_without_token():
    """无 token -> 401（get_current_user 在触库前即拒绝）。"""
    res = client.post("/api/chat/stream", json={"query": "x"})
    assert res.status_code == 401


# ---------------- 5. 全链路 e2e（需 MySQL+Qdrant+Redis+Key） ----------------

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


requires_infra = pytest.mark.skipif(
    not (_mysql_available() and _qdrant_available() and _redis_available() and _key_configured()),
    reason="SSE 全链路 e2e 需 MySQL + Qdrant + Redis + 有效 API Key",
)

ADMIN = {"username": "admin", "password": "admin123"}

DOC_TEXT = (
    "第一章 Transformer 与注意力机制\n\n"
    "Self-Attention 自注意力机制是 Transformer 架构的核心组件。它通过 Query、Key、Value 三组向量"
    "计算注意力权重，经 Softmax 归一化后对 Value 加权求和，从而捕捉长距离依赖关系。\n\n"
    "第二章 卷积神经网络\n\n"
    "卷积神经网络 CNN 通过卷积核在局部感受野内逐层提取图像的空间层次特征，池化层用于降低特征维度。"
)


@pytest.fixture()
def auth_header() -> dict:
    res = client.post("/api/auth/login", json=ADMIN)
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


@pytest.fixture()
def test_collection(monkeypatch):
    name = f"test_sse29_{uuid.uuid4().hex[:8]}"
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
        "/api/kb", json={"name": f"sse29-{uuid.uuid4().hex[:8]}"}, headers=auth_header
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
def test_answer_stream_end_to_end(auth_header, test_collection, clean_redis):
    """全链路流式：真实检索 + 真实 DeepSeek 逐段生成，事件齐全 + 引用文档名解析 + 答案 grounded。"""
    kb_id, retriever = _build_kb(auth_header, test_collection)
    db = SessionLocal()
    try:
        query = "Self-Attention 自注意力机制如何计算注意力权重"
        events = _events(answer_stream(query, kb_id, db=db, dense_retriever=retriever))
        names = _names(events)
        assert names[0] == "status" and names[-1] == "done" and names[-2] == "citations"
        answer = _tokens(events)
        assert answer.strip(), "流式答案为空"
        assert ("注意力" in answer) or ("Attention" in answer) or ("Query" in answer), \
            f"答案疑似未基于证据：{answer[:100]}"
        done = _last_done(events)
        assert done["refused"] is False
        assert done["evidence_count"] >= 1 and done["citations_count"] >= 1
        cits = next(e["data"] for e in events if e["event"] == "citations")
        assert any(c["document_name"] == "ai_course.txt" for c in cits), cits
        print(f"\n[Day29 SSE e2e] 事件={len(events)} tokens段数={sum(1 for e in events if e['event']=='token')} "
              f"引用={done['citations_count']} top_score={done['top_score']:.3f} "
              f"检索={done['retrieval_ms']:.0f}ms 生成={done['llm_ms']:.0f}ms")
    finally:
        db.close()
        _cleanup_kb(kb_id)


@requires_infra
def test_answer_stream_end_to_end_refusal(auth_header, test_collection, clean_redis):
    """全链路越界拒答：问资料外烹饪问题，流式输出命中拒答标志 -> done.refused=True。"""
    kb_id, retriever = _build_kb(auth_header, test_collection)
    db = SessionLocal()
    try:
        query = "如何制作一道好吃的红烧肉？请给出详细烹饪步骤。"
        events = _events(answer_stream(query, kb_id, db=db, dense_retriever=retriever))
        answer = _tokens(events)
        done = _last_done(events)
        indicators = ["无法", "资料", "抱歉", "找不到", "没有"]
        assert any(ind in answer for ind in indicators), f"模型未拒答：{answer[:120]}"
        assert done["refused"] is True
        print(f"\n[Day29 SSE 越界拒答] {answer[:80]} | refused={done['refused']}")
    finally:
        db.close()
        _cleanup_kb(kb_id)
