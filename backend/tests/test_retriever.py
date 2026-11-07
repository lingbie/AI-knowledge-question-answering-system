"""Day 22 检索管道（四阶段完整链路）端到端测试

闭环：上传 -> 自动建库 -> retrieve(BM25 ∥ Dense -> RRF -> Reranker) -> Top-N 精排证据。

覆盖：
1. 完整链路命中（source="rerank"、degraded=False、top_score∈[0,1]、Top-N 截断、各阶段延迟）
2. 多主题 query 各自 Top-N 命中对应章节（Reranker 精排有效性）
3. 降级：Reranker 故障时回退 RRF Top-N（degraded=True、source="rrf"、链路不中断）
4. 边界：空 query 返回空 RetrievalResult
5. top_n 参数生效

关键隔离：retrieve 注入用 test_collection 构造的 DenseRetriever，避免打到生产 collection
（QdrantService.collection 构造时固定）。降级用 mock reranker（抛异常），其余走真实硅基流动 API。
需 MySQL + Qdrant + Redis + 有效 API Key，任一不可用整体跳过；用后清理，零污染。

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_retriever.py -v -s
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
from app.services.rerank.reranker_service import RerankerError
from app.services.retrieval import index_status
from app.services.retrieval.bm25_retriever import clear_bm25_index
from app.services.retrieval.dense_retriever import DenseRetriever
from app.services.retrieval.qdrant_service import QdrantService
from app.services.retrieval.retrieval_pipeline import RetrievalResult, retrieve

client = TestClient(app)
ADMIN = {"username": "admin", "password": "admin123"}

# 六章 AI 专业内容：既有精确术语（BM25 强项），也有可语义改写的表述（Dense 强项）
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

CASES = [
    ("Self-Attention 如何计算注意力权重", ["Self-Attention", "自注意力", "注意力权重"]),
    ("卷积神经网络怎么做图像分类", ["卷积", "CNN", "图像"]),
    ("BM25 的逆文档频率 IDF 是什么", ["BM25", "IDF", "逆文档频率"]),
    ("RRF 怎么融合两路召回结果", ["RRF", "融合", "混合检索"]),
    ("Adam 优化器结合了动量吗", ["Adam", "动量", "学习率"]),
]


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
    reason="检索管道端到端需 MySQL + Qdrant + Redis + 有效 API Key",
)


@pytest.fixture()
def auth_header() -> dict:
    res = client.post("/api/auth/login", json=ADMIN)
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


@pytest.fixture()
def test_collection(monkeypatch):
    """独立测试 collection，用后删除，零污染生产 knowledge_chunks。"""
    name = f"test_ret22_{uuid.uuid4().hex[:8]}"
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
    clear_bm25_index(kb_id)  # 删 BM25 pkl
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
        "/api/kb", json={"name": f"ret22-{uuid.uuid4().hex[:8]}"}, headers=auth_header
    ).json()["id"]
    up = client.post(
        f"/api/kb/{kb_id}/documents",
        headers=auth_header,
        files={"file": ("ai_course.txt", io.BytesIO(DOC_TEXT.encode("utf-8")), "text/plain")},
    )
    assert up.status_code == 201, up.text
    retriever = DenseRetriever(qdrant=QdrantService(collection=collection))
    return kb_id, retriever


class _FailingReranker:
    """模拟 Reranker 故障（rerank 抛异常），验证 retrieve 降级路径。"""

    def rerank(self, query, candidates, top_n=None):
        raise RerankerError("模拟 Reranker 服务故障")


def test_retrieve_end_to_end(auth_header, test_collection):
    """完整四阶段链路：retrieve 命中 Self-Attention，精排 source=rerank，各阶段延迟记录。"""
    kb_id, retriever = _build_kb(auth_header, test_collection)
    try:
        query = "Self-Attention 自注意力机制如何计算注意力权重"
        res = retrieve(query, kb_id=kb_id, dense_retriever=retriever)
        assert isinstance(res, RetrievalResult)
        assert res.chunks, "检索管道无最终结果"
        assert not res.degraded, "正常路径不应降级"
        assert res.chunks[0].source == "rerank", res.chunks[0].source
        assert len(res.chunks) <= settings.RERANK_TOP_N
        top = " ".join(c.content for c in res.chunks)
        assert ("Self-Attention" in top) or ("自注意力" in top), top[:80]
        # RRF 中间结果非空，最终 Top-N 从 RRF Top-M 精排而来
        assert res.rrf_hits and len(res.rrf_hits) >= len(res.chunks)
        # relevance_score ∈ [0,1]，各阶段延迟非负
        assert res.top_score is not None and 0.0 <= res.top_score <= 1.0
        assert res.hybrid_ms >= 0 and res.rerank_ms >= 0 and res.total_ms > 0
        print(f"\n[Day22 retrieve] RRF={len(res.rrf_hits)} -> Top-N={len(res.chunks)} "
              f"top_score={res.top_score:.4f} hybrid={res.hybrid_ms:.1f}ms "
              f"rerank={res.rerank_ms:.1f}ms total={res.total_ms:.1f}ms")
    finally:
        _cleanup_kb(kb_id)


def test_retrieve_multi_topic_top_n(auth_header, test_collection):
    """多主题 query 各自 Top-N 命中对应章节（Reranker 精排后相关性保持）。"""
    kb_id, retriever = _build_kb(auth_header, test_collection)
    try:
        for query, keywords in CASES:
            res = retrieve(query, kb_id=kb_id, dense_retriever=retriever, top_n=3)
            assert res.chunks, f"query={query!r} 无结果"
            assert len(res.chunks) <= 3
            top = " ".join(c.content for c in res.chunks)
            assert any(kw in top for kw in keywords), f"query={query!r} Top-N 未命中：{top[:80]}"
    finally:
        _cleanup_kb(kb_id)


def test_retrieve_degrades_when_reranker_fails(auth_header, test_collection):
    """降级：Reranker 故障时回退 RRF Top-N，degraded=True、source=rrf、链路不中断。"""
    kb_id, retriever = _build_kb(auth_header, test_collection)
    try:
        res = retrieve("卷积神经网络 图像分类", kb_id=kb_id,
                       dense_retriever=retriever, reranker=_FailingReranker())
        assert res.degraded is True
        assert res.chunks, "降级后应仍有 RRF 结果"
        assert res.chunks[0].source == "rrf", res.chunks[0].source
        assert len(res.chunks) <= settings.RERANK_TOP_N
        assert any(kw in res.chunks[0].content for kw in ["卷积", "CNN", "图像"])
        # 降级时 chunks 即 rrf_hits 的前 top_n（未经精排）
        assert res.chunks == res.rrf_hits[:settings.RERANK_TOP_N]
    finally:
        _cleanup_kb(kb_id)


def test_retrieve_empty_query_returns_empty(auth_header, test_collection):
    """边界：空 query 返回空 RetrievalResult（不触发召回）。"""
    kb_id, retriever = _build_kb(auth_header, test_collection)
    try:
        res = retrieve("", kb_id=kb_id, dense_retriever=retriever)
        assert isinstance(res, RetrievalResult)
        assert res.chunks == []
        assert res.rrf_hits == []
        assert res.top_score is None
        assert res.degraded is False
    finally:
        _cleanup_kb(kb_id)


def test_retrieve_respects_top_n(auth_header, test_collection):
    """top_n 参数生效：最终 Top-N 数量不超过 top_n。"""
    kb_id, retriever = _build_kb(auth_header, test_collection)
    try:
        res = retrieve("Self-Attention 注意力机制", kb_id=kb_id, dense_retriever=retriever, top_n=2)
        assert res.chunks and len(res.chunks) <= 2
    finally:
        _cleanup_kb(kb_id)
