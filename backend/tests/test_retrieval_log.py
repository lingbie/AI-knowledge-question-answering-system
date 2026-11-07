"""Day 24 检索日志测试

覆盖：
1. build_results_snapshot 快照结构（各阶段摘要 + 分段延迟 + content 预览截断）—— 纯单元
2. 空 RetrievalResult 的 snapshot 边界 —— 纯单元
3. log_retrieval 端到端落库（建库 -> retrieve -> 创建会话/消息 -> 写 retrieval_logs -> 字段核验）
4. 降级时 results_json.degraded=True（retriever_type 仍 hybrid_rerank、final.source=rrf）

e2e 用独立 test_collection 隔离；会话/消息/日志随 KB 删除经 FK ON DELETE CASCADE 级联清理，零污染。
需 MySQL + Qdrant + Redis + 有效 API Key，任一不可用整体跳过。

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_retrieval_log.py -v -s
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
from app.models import Conversation, KnowledgeBase, Message, RetrievalLog, User
from app.services.ingestion.storage import remove_kb_dir
from app.services.rerank.reranker_service import RerankerError
from app.services.retrieval import index_status
from app.services.retrieval.bm25_retriever import clear_bm25_index
from app.services.retrieval.dense_retriever import DenseRetriever, RetrievedChunk
from app.services.retrieval.qdrant_service import QdrantService
from app.services.retrieval.retrieval_logger import build_results_snapshot, log_retrieval
from app.services.retrieval.retrieval_pipeline import RetrievalResult, retrieve

client = TestClient(app)
ADMIN = {"username": "admin", "password": "admin123"}

DOC_TEXT = (
    "第一章 Transformer 与注意力机制\n\n"
    "Self-Attention 自注意力机制是 Transformer 架构的核心组件。它通过 Query、Key、Value 三组向量"
    "计算注意力权重，经 Softmax 归一化后对 Value 加权求和，从而捕捉长距离依赖关系。多头注意力进一步"
    "在多个子空间中并行计算自注意力，增强模型的表达能力。\n\n"
    "第二章 卷积神经网络\n\n"
    "卷积神经网络 CNN 通过卷积核在局部感受野内逐层提取图像的空间层次特征，池化层用于降低特征维度"
    "并增强平移不变性。CNN 在图像分类、目标检测与图像分割等计算机视觉任务中表现优异。\n\n"
    "第三章 稀疏检索与 BM25\n\n"
    "BM25 是经典的稀疏检索算法，基于词频 TF 与逆文档频率 IDF 对文档进行相关性打分，擅长精确的"
    "关键词匹配，是信息检索系统中常用的第一路召回。其不足在于难以处理同义词与深层语义相似。\n\n"
    "第四章 稠密向量检索\n\n"
    "稠密向量检索使用 Embedding 模型把文本编码为高维向量，通过余弦相似度度量语义相似性，能够跨越"
    "词面差异召回语义相关的内容，是现代语义检索的主力方案。\n\n"
    "第五章 混合检索与 RRF 融合\n\n"
    "混合检索并行执行 BM25 与稠密向量检索，用 RRF 倒数排名融合两路结果，按 chunk 去重后取 Top-M。"
    "RRF 只依赖排名而不依赖原始分数，规避了量纲不可比问题，兼具关键词精度与语义泛化能力。\n\n"
    "第六章 优化算法\n\n"
    "梯度下降通过沿损失函数负梯度方向迭代更新参数来最小化目标函数。随机梯度下降 SGD 每次用小批量"
    "样本估计梯度，Adam 等自适应优化器结合了动量与逐参数自适应学习率，收敛更稳定。"
)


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


pytestmark = pytest.mark.skipif(
    not (_mysql_available() and _qdrant_available() and _redis_available() and _key_configured()),
    reason="检索日志端到端需 MySQL + Qdrant + Redis + 有效 API Key",
)


@pytest.fixture()
def auth_header() -> dict:
    res = client.post("/api/auth/login", json=ADMIN)
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


@pytest.fixture()
def test_collection(monkeypatch):
    """独立测试 collection，用后删除，零污染生产 knowledge_chunks。"""
    name = f"test_log24_{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(settings, "QDRANT_COLLECTION", name)
    yield name
    QdrantService(collection=name).delete_collection()


@pytest.fixture(autouse=True)
def _clean_redis_index_keys():
    """只删除本用例期间新增的 index:* key（autouse 夹具不得全局洗库，否则会抹掉
    并行开发的入库进度与其他用例的状态）。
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
    """删 BM25 pkl + KB（会话/消息/日志经 FK ON DELETE CASCADE 级联删除）+ Redis 状态。"""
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
    """建 KB + 上传 TXT（自动建库），返回 (kb_id, dense_retriever)。"""
    kb_id = client.post(
        "/api/kb", json={"name": f"log24-{uuid.uuid4().hex[:8]}"}, headers=auth_header
    ).json()["id"]
    up = client.post(
        f"/api/kb/{kb_id}/documents",
        headers=auth_header,
        files={"file": ("ai_course.txt", io.BytesIO(DOC_TEXT.encode("utf-8")), "text/plain")},
    )
    assert up.status_code == 201, up.text
    retriever = DenseRetriever(qdrant=QdrantService(collection=collection))
    return kb_id, retriever


def _create_assistant_message(kb_id: int, content: str = "Day24 测试回答"):
    """创建会话 + assistant 消息（供 log_retrieval 关联 message_id），返回 (db, message_id)。"""
    db = SessionLocal()
    admin = db.query(User).filter(User.username == "admin").first()
    assert admin is not None, "需先运行 scripts/init_admin.py 创建 admin"
    conv = Conversation(user_id=admin.id, kb_id=kb_id, title="Day24 日志测试会话")
    db.add(conv)
    db.commit()
    db.refresh(conv)
    msg = Message(conversation_id=conv.id, role="assistant", content=content)
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return db, msg.id


class _FailingReranker:
    """模拟 Reranker 故障（rerank 抛异常），验证降级日志。"""

    def rerank(self, query, candidates, top_n=None):
        raise RerankerError("模拟 Reranker 服务故障")


# ---------- 纯单元：snapshot 结构（不依赖服务/建库）----------

def test_build_results_snapshot_structure():
    """快照含各阶段摘要 + 分段延迟 + content 预览截断（100 字符）+ 元数据。"""
    chunks = [
        RetrievedChunk(chunk_id=101, score=0.9512, content="甲" * 200,
                       document_id=7, chunk_no=0, page_no=1, section_title="第一章", source="rerank"),
        RetrievedChunk(chunk_id=102, score=0.80, content="短内容", document_id=7, chunk_no=1, source="rerank"),
    ]
    rrf = [
        RetrievedChunk(chunk_id=101, score=0.031, content="甲" * 200, source="rrf"),
        RetrievedChunk(chunk_id=102, score=0.025, content="短内容", source="rrf"),
        RetrievedChunk(chunk_id=103, score=0.018, content="其他候选", source="rrf"),
    ]
    res = RetrievalResult(chunks=chunks, rrf_hits=rrf, hybrid_ms=120.56,
                          rerank_ms=300.24, total_ms=420.8, degraded=False)
    snap = build_results_snapshot(res)
    assert snap["final_count"] == 2
    assert snap["rrf_count"] == 3
    assert snap["rrf_chunk_ids"] == [101, 102, 103]
    assert snap["degraded"] is False
    assert snap["top_score"] == 0.9512
    assert snap["latency"] == {"hybrid_ms": 120.6, "rerank_ms": 300.2, "total_ms": 420.8}
    assert len(snap["final"][0]["preview"]) == 100   # 长文本截断
    assert snap["final"][1]["preview"] == "短内容"     # 短文本不截断
    assert snap["final"][0]["chunk_id"] == 101
    assert snap["final"][0]["document_id"] == 7
    assert snap["final"][0]["section_title"] == "第一章"
    assert snap["final"][0]["source"] == "rerank"


def test_build_results_snapshot_empty():
    """空 RetrievalResult 的快照边界（无 final、top_score=None）。"""
    snap = build_results_snapshot(RetrievalResult())
    assert snap["final_count"] == 0
    assert snap["final"] == []
    assert snap["rrf_count"] == 0
    assert snap["rrf_chunk_ids"] == []
    assert snap["top_score"] is None
    assert snap["degraded"] is False


# ---------- e2e：落库 ----------

def test_log_retrieval_persists(auth_header, test_collection):
    """完整链路检索 -> 创建会话/消息 -> log_retrieval 落库，字段与快照核验。"""
    kb_id, retriever = _build_kb(auth_header, test_collection)
    db = None
    try:
        query = "Self-Attention 自注意力机制如何计算注意力权重"
        res = retrieve(query, kb_id=kb_id, dense_retriever=retriever)
        assert res.chunks and not res.degraded
        db, message_id = _create_assistant_message(kb_id)
        log = log_retrieval(db, message_id=message_id, query=query, result=res)
        assert log.id is not None
        assert log.message_id == message_id
        assert log.query == query
        assert log.retriever_type == "hybrid_rerank"
        assert log.latency_ms == int(round(res.total_ms))
        rj = log.results_json
        assert rj["final_count"] == len(res.chunks)
        assert rj["degraded"] is False
        assert rj["top_score"] is not None
        assert rj["latency"]["total_ms"] > 0
        # 重新查询确认已持久化
        assert db.query(RetrievalLog).filter(RetrievalLog.message_id == message_id).count() == 1
        print(f"\n[Day24 log] id={log.id} type={log.retriever_type} latency={log.latency_ms}ms "
              f"final={rj['final_count']} top_score={rj['top_score']}")
    finally:
        if db is not None:
            db.close()
        _cleanup_kb(kb_id)


def test_log_retrieval_degraded_flag(auth_header, test_collection):
    """降级检索落库：results_json.degraded=True、retriever_type 不变、final.source=rrf。"""
    kb_id, retriever = _build_kb(auth_header, test_collection)
    db = None
    try:
        query = "卷积神经网络 图像分类"
        res = retrieve(query, kb_id=kb_id, dense_retriever=retriever, reranker=_FailingReranker())
        assert res.degraded is True
        db, message_id = _create_assistant_message(kb_id)
        log = log_retrieval(db, message_id=message_id, query=query, result=res)
        assert log.results_json["degraded"] is True
        assert log.retriever_type == "hybrid_rerank"
        assert log.results_json["final_count"] == len(res.chunks)
        assert all(c["source"] == "rrf" for c in log.results_json["final"])
    finally:
        if db is not None:
            db.close()
        _cleanup_kb(kb_id)
