"""Day 13 Dense Retriever 测试

用独立测试 collection（test_dense_xxx），直接 upsert 已知文本的向量构造检索语料，
验证 DenseRetriever.search 的相关性、kb_id 过滤、top_k、score 降序、字段完整性与延迟。
不依赖 MySQL；Qdrant 或 API Key 不可用时整体跳过。用后删除 collection。

运行（backend 目录下）：
    .\\venv\\Scripts\\python.exe -m pytest tests/test_dense_retriever.py -v -s
"""
import time
import uuid

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from app.core.config import settings
from app.services.retrieval.dense_retriever import DenseRetriever, RetrievedChunk
from app.services.retrieval.embedding import EmbeddingService
from app.services.retrieval.qdrant_service import QdrantService


def _qdrant_available() -> bool:
    try:
        QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT, timeout=5).get_collections()
        return True
    except Exception:  # noqa: BLE001
        return False


def _key_configured() -> bool:
    k = settings.SILICONFLOW_API_KEY
    return bool(k) and not k.startswith("sk-xxxx")


pytestmark = pytest.mark.skipif(
    not (_qdrant_available() and _key_configured()),
    reason="Dense 检索测试需 Qdrant + 有效 SILICONFLOW_API_KEY",
)

# 区分度较高的语料，便于验证语义相关性
CORPUS = [
    "Self-Attention 自注意力机制是 Transformer 架构的核心，用于建模序列内部的依赖关系。",
    "卷积神经网络 CNN 通过卷积核提取局部特征，主要用于图像识别与计算机视觉任务。",
    "循环神经网络 RNN 通过隐藏状态在时间步之间传递信息，适合序列建模。",
    "梯度下降是一种最优化算法，沿损失函数负梯度方向迭代更新参数。",
]


@pytest.fixture()
def qsvc() -> QdrantService:
    svc = QdrantService(collection=f"test_dense_{uuid.uuid4().hex[:8]}")
    yield svc
    svc.delete_collection()


@pytest.fixture(scope="module")
def emb() -> EmbeddingService:
    return EmbeddingService()


def _index_texts(qsvc, texts, *, kb_id=1, document_id=1, chunk_id_start=1, emb=None):
    """编码 texts 并写入 qsvc，payload 结构与 index_builder._build_payload 一致。"""
    emb = emb or EmbeddingService()
    vecs = emb.encode(list(texts))
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=v,
            payload={
                "chunk_id": chunk_id_start + i,
                "kb_id": kb_id,
                "document_id": document_id,
                "chunk_no": i,
                "page_no": None,
                "section_title": None,
                "content": t,
            },
        )
        for i, (t, v) in enumerate(zip(texts, vecs))
    ]
    qsvc.upsert_vectors(points)
    return points


def test_dense_search_empty_query(qsvc, emb):
    """空/空白 query 直接返回 []（不触发编码与搜索）。"""
    r = DenseRetriever(embedding=emb, qdrant=qsvc)
    assert r.search("") == []
    assert r.search("   ") == []


def test_dense_search_no_collection(qsvc, emb):
    """collection 不存在（尚未建库）时安全返回 []，不抛异常。"""
    r = DenseRetriever(embedding=emb, qdrant=qsvc)
    assert not qsvc.collection_exists()
    assert r.search("任意查询内容") == []


def test_dense_search_returns_relevant(qsvc, emb):
    """验收点：输入 Self-Attention 相关 query，Top1 命中 Self-Attention chunk。"""
    _index_texts(qsvc, CORPUS, emb=emb)
    r = DenseRetriever(embedding=emb, qdrant=qsvc)
    hits = r.search("Self-Attention 自注意力机制的原理是什么")
    assert len(hits) > 0
    assert isinstance(hits[0], RetrievedChunk)
    assert hits[0].content == CORPUS[0]
    assert hits[0].score > 0


def test_dense_search_kb_filter(qsvc, emb):
    """kb_id 过滤：只返回指定知识库的 chunk。"""
    _index_texts(qsvc, ["知识库一独有内容：苹果是一种常见的水果。"], kb_id=1, chunk_id_start=1, emb=emb)
    _index_texts(qsvc, ["知识库二独有内容：香蕉也是一种热带水果。"], kb_id=2, chunk_id_start=100, emb=emb)
    r = DenseRetriever(embedding=emb, qdrant=qsvc)

    hits1 = r.search("水果", kb_id=1)
    assert hits1 and all(h.kb_id == 1 for h in hits1)
    assert all("香蕉" not in h.content for h in hits1)

    hits2 = r.search("水果", kb_id=2)
    assert hits2 and all(h.kb_id == 2 for h in hits2)


def test_dense_search_top_k_limit(qsvc, emb):
    """top_k 限制返回数量。"""
    texts = [f"这是关于机器学习主题编号 {i} 的测试文本，内容各不相同。" for i in range(10)]
    _index_texts(qsvc, texts, emb=emb)
    r = DenseRetriever(embedding=emb, qdrant=qsvc)
    assert len(r.search("机器学习主题", top_k=3)) == 3
    # 默认 top_k = DENSE_TOP_K，语料不足时返回全部
    assert len(r.search("机器学习主题")) == min(settings.DENSE_TOP_K, 10)


def test_dense_search_score_descending(qsvc, emb):
    """结果按相似度降序排列。"""
    _index_texts(qsvc, CORPUS, emb=emb)
    r = DenseRetriever(embedding=emb, qdrant=qsvc)
    scores = [h.score for h in r.search("注意力机制 Transformer")]
    assert scores == sorted(scores, reverse=True)


def test_dense_search_result_fields(qsvc, emb):
    """RetrievedChunk 字段完整（chunk_id/kb_id/document_id/content/source/point_id）。"""
    _index_texts(qsvc, [CORPUS[0]], kb_id=7, document_id=3, chunk_id_start=42, emb=emb)
    r = DenseRetriever(embedding=emb, qdrant=qsvc)
    h = r.search("自注意力机制")[0]
    assert h.chunk_id == 42
    assert h.kb_id == 7
    assert h.document_id == 3
    assert h.chunk_no == 0
    assert h.content == CORPUS[0]
    assert h.source == "dense"
    assert h.point_id  # 非空 UUID


def test_dense_search_latency_under_2s(qsvc, emb):
    """验收点：单次 Dense 检索（query 编码 + Qdrant 搜索）延迟 < 2 秒。"""
    _index_texts(qsvc, CORPUS, emb=emb)
    r = DenseRetriever(embedding=emb, qdrant=qsvc)
    t0 = time.perf_counter()
    hits = r.search("Self-Attention 注意力机制")
    elapsed = time.perf_counter() - t0
    print(f"\n[Dense 检索延迟] {elapsed * 1000:.1f} ms，命中 {len(hits)} 条")
    assert elapsed < 2.0
