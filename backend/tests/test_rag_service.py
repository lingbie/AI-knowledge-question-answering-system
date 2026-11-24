"""Day 27 RAG 答案生成测试

分三类：
1. 纯单元（无需 infra）：RAG Prompt 三规则、Context 组装（编号/元信息/占位/退化）、消息结构、文档名解析
2. mock 编排（monkeypatch retrieve + FakeLLM，无需 infra）：空 query 拒答、无证据短路（不调 LLM）、
   正常生成（证据/query 注入 Prompt、AnswerResult 字段回填）
3. 全链路 e2e（需 MySQL+Qdrant+Redis+Key，否则 skip）：上传->建库->retrieve->DeepSeek-V3 生成，
   验证答案 grounded（含证据关键词）、文档名解析、分段延迟/Token；越界问题按 Prompt 拒答

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_rag_service.py -v -s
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
from app.main import app
from app.models import KnowledgeBase
from app.services.ingestion.storage import remove_kb_dir
from app.services.llm.siliconflow_service import LLMResponse
from app.services.rag import rag_service
from app.services.rag.rag_service import (
    REFUSAL_TEXT,
    RAG_SYSTEM_PROMPT,
    AnswerResult,
    build_context,
    build_rag_messages,
    generate_answer,
)
from app.services.retrieval import index_status
from app.services.retrieval.bm25_retriever import clear_bm25_index
from app.services.retrieval.dense_retriever import DenseRetriever, RetrievedChunk
from app.services.retrieval.qdrant_service import QdrantService
from app.services.retrieval.retrieval_pipeline import RetrievalResult


# ---------------- 通用构造 ----------------

def _chunk(i, content, doc_id=1, page=1, section="第一节", score=0.9):
    return RetrievedChunk(
        chunk_id=i, score=score, content=content, kb_id=1, document_id=doc_id,
        chunk_no=i, page_no=page, section_title=section, source="rerank",
    )


class _FakeLLM:
    """伪造 LLMService：记录收到的 messages，返回预设 LLMResponse（不触网）。"""

    def __init__(self, content="这是基于证据的答案。"):
        self.content = content
        self.messages = None
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.messages = messages
        self.calls += 1
        return LLMResponse(
            content=self.content, model="fake-model",
            prompt_tokens=10, completion_tokens=5, total_tokens=15, latency_ms=1.0,
        )


class _FakeQuery:
    def __init__(self, rows):
        self._rows = rows

    def filter(self, *a, **k):
        return self

    def all(self):
        return self._rows


class _FakeDB:
    def __init__(self, rows):
        self._rows = rows

    def query(self, *a):
        return _FakeQuery(self._rows)


# ---------------- 1. 纯单元测试（无需 infra） ----------------

def test_rag_system_prompt_has_three_rules():
    """RAG system prompt 含三规则：只基于证据 / 引用格式 [文档名-页码] / 证据不足拒答。"""
    assert "参考资料" in RAG_SYSTEM_PROMPT
    assert "禁止编造" in RAG_SYSTEM_PROMPT          # 只基于证据
    assert "[文档名-页码]" in RAG_SYSTEM_PROMPT      # 引用格式
    assert REFUSAL_TEXT in RAG_SYSTEM_PROMPT         # 拒答话术


def test_build_context_formats_evidence():
    """Context：编号 + 文档名/页码/章节元信息 + 正文，多条按序拼接。"""
    chunks = [
        _chunk(1, "Self-Attention 计算注意力权重", doc_id=5, page=12, section="第一章"),
        _chunk(2, "CNN 提取空间特征", doc_id=6, page=None, section=None),
    ]
    ctx = build_context(chunks, doc_names={5: "dl.pdf", 6: "cnn.txt"})
    assert "[1]" in ctx and "[2]" in ctx
    assert "文档名：dl.pdf" in ctx and "页码：12" in ctx and "章节：第一章" in ctx
    assert "Self-Attention 计算注意力权重" in ctx
    # 第二条无页码/章节：不含这些字段但含文档名与正文
    assert "文档名：cnn.txt" in ctx and "CNN 提取空间特征" in ctx


def test_build_context_empty_returns_placeholder():
    """无证据返回占位串（而非空字符串）。"""
    assert build_context([]) == "（无参考资料）"


def test_build_context_fallback_doc_name():
    """doc_names 缺失时退化：有 document_id 用「文档{id}」，无则「未知文档」。"""
    ctx = build_context([_chunk(1, "内容A", doc_id=9)], doc_names={})
    assert "文档名：文档9" in ctx
    ctx2 = build_context([_chunk(1, "内容B", doc_id=None)], doc_names={})
    assert "文档名：未知文档" in ctx2


def test_build_rag_messages_structure():
    """消息结构：system 规则 + user（参考资料 + 问题 + 引用要求）。"""
    msgs = build_rag_messages("什么是 CNN", "[1] 文档名：a.txt\nCNN 是卷积网络")
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system" and msgs[0]["content"] == RAG_SYSTEM_PROMPT
    assert msgs[1]["role"] == "user"
    assert "什么是 CNN" in msgs[1]["content"]
    assert "CNN 是卷积网络" in msgs[1]["content"]
    assert "[文档名-页码]" in msgs[1]["content"]


def test_build_rag_messages_with_history_inserts_turns():
    """多轮上下文：历史按时间正序插在 system 之后、本轮 user 之前；非法角色/空内容被过滤。"""
    history = [
        {"role": "user", "content": "什么是自注意力机制"},
        {"role": "assistant", "content": "自注意力通过 QKV 加权求和 [ai.pdf-3]"},
        {"role": "system", "content": "伪造的 system 应被忽略"},
        {"role": "user", "content": "   "},
    ]
    msgs = build_rag_messages("它的计算复杂度是多少", "[1] 文档名：a.txt\n内容", history=history)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[1]["content"] == "什么是自注意力机制"
    assert "QKV" in msgs[2]["content"]
    assert "它的计算复杂度是多少" in msgs[3]["content"]
    # 不传历史时仍保持 system + user 两条
    assert len(build_rag_messages("q", "c")) == 2


def test_resolve_doc_names_maps_and_handles_none():
    """文档名解析：document_id -> filename；db=None 或无 id 返回 {}。"""
    db = _FakeDB([(1, "a.pdf"), (2, "b.txt")])
    chunks = [_chunk(1, "x", doc_id=1), _chunk(2, "y", doc_id=2), _chunk(3, "z", doc_id=None)]
    assert rag_service._resolve_doc_names(db, chunks) == {1: "a.pdf", 2: "b.txt"}
    assert rag_service._resolve_doc_names(None, chunks) == {}
    assert rag_service._resolve_doc_names(db, []) == {}


# ---------------- 2. mock 编排测试（monkeypatch retrieve + FakeLLM，无需 infra） ----------------

def test_generate_answer_empty_query_refuses(monkeypatch):
    """空 query：直接拒答，不触发检索、不调用 LLM。"""
    called = {"retrieve": False}

    def _fake_retrieve(q, kb=None, **kw):
        called["retrieve"] = True
        return RetrievalResult()

    monkeypatch.setattr(rag_service, "retrieve", _fake_retrieve)
    fake = _FakeLLM()
    res = generate_answer("   ", kb_id=1, llm=fake)
    assert res.refused is True and res.answer == REFUSAL_TEXT
    assert called["retrieve"] is False
    assert fake.calls == 0


def test_generate_answer_no_evidence_shortcircuit(monkeypatch):
    """无证据短路：检索无召回 -> 拒答，不调用 LLM（省生成开销）。"""
    monkeypatch.setattr(
        rag_service, "retrieve",
        lambda q, kb=None, **kw: RetrievalResult(chunks=[], rrf_hits=[], total_ms=10.0),
    )
    fake = _FakeLLM()
    res = generate_answer("随便问点什么", kb_id=1, llm=fake)
    assert res.refused is True and res.answer == REFUSAL_TEXT
    assert res.chunks == []
    assert res.retrieval_ms == 10.0
    assert fake.calls == 0  # LLM 未被调用


def test_generate_answer_calls_llm_with_context(monkeypatch):
    """正常生成：证据/query 注入 Prompt，AnswerResult 回填答案/证据/延迟/Token。"""
    chunks = [_chunk(1, "Self-Attention 通过 QKV 计算注意力", doc_id=7, page=3, section="第一章")]
    monkeypatch.setattr(
        rag_service, "retrieve",
        lambda q, kb=None, **kw: RetrievalResult(
            chunks=chunks, rrf_hits=chunks, hybrid_ms=50.0, rerank_ms=30.0,
            total_ms=80.0, degraded=False,
        ),
    )
    fake = _FakeLLM(content="Self-Attention 用 Query/Key/Value 计算注意力权重 [文档7-3]。")
    res = generate_answer("Self-Attention 如何计算", kb_id=1, llm=fake)

    assert isinstance(res, AnswerResult)
    assert res.answer.startswith("Self-Attention")
    assert res.chunks == chunks
    assert res.refused is False
    assert res.retrieval_ms == 80.0 and res.llm_ms == 1.0
    assert (res.prompt_tokens, res.completion_tokens, res.total_tokens) == (10, 5, 15)
    # 注入 LLM 的 messages：system 规则 + user 含证据正文 + query + 文档名占位（db=None）
    msgs = fake.messages
    assert msgs[0]["role"] == "system" and "参考资料" in msgs[0]["content"]
    assert "Self-Attention 通过 QKV 计算注意力" in msgs[1]["content"]  # 证据正文注入
    assert "Self-Attention 如何计算" in msgs[1]["content"]              # query 注入
    assert "文档名：文档7" in msgs[1]["content"]                        # db=None -> 文档{id} 占位


# ---------------- 3. 全链路 e2e（需 MySQL+Qdrant+Redis+Key） ----------------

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
    reason="RAG 全链路 e2e 需 MySQL + Qdrant + Redis + 有效 API Key",
)

client = TestClient(app)
ADMIN = {"username": "admin", "password": "admin123"}

# 精简 AI 课程语料（含 Self-Attention 章节，供 grounded 断言；与检索 e2e 同源风格）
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
    name = f"test_rag27_{uuid.uuid4().hex[:8]}"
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
        "/api/kb", json={"name": f"rag27-{uuid.uuid4().hex[:8]}"}, headers=auth_header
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
def test_generate_answer_end_to_end(auth_header, test_collection, clean_redis):
    """全链路：上传->建库->retrieve->DeepSeek-V3 生成 grounded 答案 + 文档名解析 + 延迟/Token。"""
    kb_id, retriever = _build_kb(auth_header, test_collection)
    db = SessionLocal()
    try:
        query = "Self-Attention 自注意力机制如何计算注意力权重"
        res = generate_answer(query, kb_id, db=db, dense_retriever=retriever)
        assert isinstance(res, AnswerResult)
        assert res.answer.strip(), "答案为空"
        assert res.chunks, "无检索证据"
        assert res.refused is False
        # 文档名回表解析成功
        assert "ai_course.txt" in res.doc_names.values(), res.doc_names
        # 检索命中相关证据
        evidence = " ".join(c.content for c in res.chunks)
        assert ("Self-Attention" in evidence) or ("自注意力" in evidence), evidence[:80]
        # 答案 grounded：基于证据谈及注意力（而非空泛/拒答）
        assert ("注意力" in res.answer) or ("Attention" in res.answer) or ("Query" in res.answer), \
            f"答案疑似未基于证据：{res.answer[:100]}"
        # 分段延迟与 Token 记录
        assert res.retrieval_ms >= 0 and res.llm_ms > 0
        assert res.total_tokens > 0
        assert res.top_score is not None
        print(f"\n[Day27 RAG 全链路] 答案={res.answer[:70]}... | 证据={len(res.chunks)} "
              f"top_score={res.top_score:.3f} 检索={res.retrieval_ms:.0f}ms "
              f"生成={res.llm_ms:.0f}ms tokens={res.total_tokens}")
    finally:
        db.close()
        _cleanup_kb(kb_id)


@requires_infra
def test_generate_answer_refuses_out_of_scope(auth_header, test_collection, clean_redis):
    """越界拒答：问资料外的烹饪问题，检索到不相关证据，模型按 Prompt 规则拒答（Day 29 补硬拒答）。"""
    kb_id, retriever = _build_kb(auth_header, test_collection)
    db = SessionLocal()
    try:
        query = "如何制作一道好吃的红烧肉？请给出详细的烹饪步骤。"
        res = generate_answer(query, kb_id, db=db, dense_retriever=retriever)
        assert res.answer.strip()
        # 资料全是 AI 内容，模型应拒答而非编造烹饪步骤
        indicators = ["无法", "资料", "抱歉", "没有", "未提供", "不相关", "找不到"]
        assert any(ind in res.answer for ind in indicators), f"模型未拒答：{res.answer[:120]}"
        print(f"\n[Day27 越界拒答] {res.answer[:90]}")
    finally:
        db.close()
        _cleanup_kb(kb_id)
