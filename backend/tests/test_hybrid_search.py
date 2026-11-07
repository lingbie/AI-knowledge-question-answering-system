"""Day 19 混合检索端到端测试

闭环：上传文档 -> 自动建库（Qdrant 向量 + BM25 pkl）-> hybrid_search 并行双路召回 -> RRF 融合命中。

覆盖：
1. hybrid_search 端到端命中（source="rrf"、延迟合理）
2. 多主题 query 各自 Top-5 命中对应章节（BM25 强项 + Dense 强项混合）
3. 降级：BM25 索引缺失时 Dense 路仍工作（混合检索稳健性）
4. 边界：空 query 返回 []

关键隔离：hybrid_search 注入用 test_collection 构造的 DenseRetriever，
避免默认 dense_search 打到生产 collection（QdrantService.collection 构造时固定）。
需 MySQL + Qdrant + Redis + 有效 API Key，任一不可用则整体跳过；用后清理，零污染。

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_hybrid_search.py -v -s
"""
import io
import time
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
from app.services.retrieval import index_status
from app.services.retrieval.bm25_retriever import clear_bm25_index
from app.services.retrieval.dense_retriever import DenseRetriever
from app.services.retrieval.hybrid_search import hybrid_search
from app.services.retrieval.qdrant_service import QdrantService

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

# 多主题 query（含 BM25 精确关键词强项 + Dense 语义改写强项）
CASES = [
    ("Self-Attention 如何计算注意力权重", ["Self-Attention", "自注意力", "Query", "注意力权重"]),
    ("卷积神经网络怎么做图像分类", ["卷积", "CNN", "图像", "池化"]),
    ("BM25 的逆文档频率 IDF 是什么", ["BM25", "IDF", "逆文档频率", "词频"]),
    ("把文本编码成向量计算语义相似度", ["Embedding", "向量", "语义", "余弦"]),
    ("RRF 怎么融合两路召回结果", ["RRF", "融合", "混合检索", "排名"]),
    ("Adam 优化器结合了动量吗", ["Adam", "动量", "梯度下降", "学习率"]),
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
    reason="混合检索端到端需 MySQL + Qdrant + Redis + 有效 API Key",
)


@pytest.fixture()
def auth_header() -> dict:
    res = client.post("/api/auth/login", json=ADMIN)
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


@pytest.fixture()
def test_collection(monkeypatch):
    """独立测试 collection，用后删除，零污染生产 knowledge_chunks。"""
    name = f"test_hyb19_{uuid.uuid4().hex[:8]}"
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
        "/api/kb", json={"name": f"hyb19-{uuid.uuid4().hex[:8]}"}, headers=auth_header
    ).json()["id"]
    up = client.post(
        f"/api/kb/{kb_id}/documents",
        headers=auth_header,
        files={"file": ("ai_course.txt", io.BytesIO(DOC_TEXT.encode("utf-8")), "text/plain")},
    )
    assert up.status_code == 201, up.text
    retriever = DenseRetriever(qdrant=QdrantService(collection=collection))
    return kb_id, retriever


def test_hybrid_search_end_to_end(auth_header, test_collection):
    """上传 -> 建库 -> hybrid_search 命中 Self-Attention，结果为 RRF 融合，延迟合理。"""
    kb_id, retriever = _build_kb(auth_header, test_collection)
    try:
        query = "Self-Attention 自注意力机制如何计算注意力权重"
        t0 = time.perf_counter()
        hits = hybrid_search(query, kb_id=kb_id, dense_retriever=retriever)
        cost_ms = (time.perf_counter() - t0) * 1000

        assert hits, "混合检索无命中"
        assert hits[0].source == "rrf", hits[0].source
        top = " ".join(h.content for h in hits[:5])
        assert ("Self-Attention" in top) or ("自注意力" in top), top[:80]
        assert cost_ms < 5000, f"混合检索延迟 {cost_ms:.1f}ms 超过 5s"
        print(f"\n[Day19 hybrid] query 命中 {len(hits)} 条，耗时 {cost_ms:.1f}ms，"
              f"top1 RRF分={hits[0].score:.4f}")
    finally:
        _cleanup_kb(kb_id)


def test_hybrid_multi_topic_hits(auth_header, test_collection):
    """多主题 query 各自 Top-5 命中对应章节（BM25 精确 + Dense 语义强项混合）。"""
    kb_id, retriever = _build_kb(auth_header, test_collection)
    try:
        for query, keywords in CASES:
            hits = hybrid_search(query, kb_id=kb_id, dense_retriever=retriever, top_m=5)
            assert hits, f"query={query!r} 无命中"
            top = " ".join(h.content for h in hits)
            assert any(kw in top for kw in keywords), (
                f"query={query!r} Top-5 未命中预期主题：{top[:80]}"
            )
    finally:
        _cleanup_kb(kb_id)


def test_hybrid_degrades_when_bm25_missing(auth_header, test_collection):
    """降级：BM25 索引缺失时，Dense 路仍使命中不中断（混合检索稳健性）。"""
    kb_id, retriever = _build_kb(auth_header, test_collection)
    try:
        clear_bm25_index(kb_id)  # 人为移除 BM25 pkl，模拟稀疏路不可用
        hits = hybrid_search("卷积神经网络 图像分类", kb_id=kb_id, dense_retriever=retriever)
        assert hits, "BM25 缺失时 Dense 路应仍命中"
        assert hits[0].source == "rrf"
        assert any(kw in hits[0].content for kw in ["卷积", "CNN", "图像"])
    finally:
        _cleanup_kb(kb_id)


def test_hybrid_empty_query_returns_empty(auth_header, test_collection):
    """边界：空 query 直接返回 []（不触发任何召回）。"""
    kb_id, retriever = _build_kb(auth_header, test_collection)
    try:
        assert hybrid_search("", kb_id=kb_id, dense_retriever=retriever) == []
        assert hybrid_search("   ", kb_id=kb_id, dense_retriever=retriever) == []
    finally:
        _cleanup_kb(kb_id)
