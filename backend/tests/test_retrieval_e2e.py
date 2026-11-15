"""Day 15 第三周端到端验收测试

闭环：上传文档 -> 自动建索引（解析/清洗/切分 Day 9-10 + Embedding Day 11 + 写 Qdrant Day 12 + 自动触发 Day 14）
     -> Dense 检索命中（Day 13）-> reindex 重建后仍可检索（Day 14）。

验收标准（计划 Day 15）：
- Dense 检索延迟正常 < 2 秒（测试阈值放宽至 3 秒，容忍 embedding API 偶发网络抖动）
- 输入 "Self-Attention" 返回相关 chunks
延迟数据落盘 data/processed/retrieval_latency_baseline.json，供论文引用。

用独立测试 collection 隔离，零污染生产 knowledge_chunks；需 MySQL + Qdrant + Redis + 有效 API Key。

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_retrieval_e2e.py -v -s
"""
import io
import json
import time
import uuid

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import text as sql_text

from app.core.config import PROJECT_ROOT, settings
from app.core.database import SessionLocal, engine
from app.core.redis import redis_client
from app.main import app
from app.models import Document, DocumentChunk, KnowledgeBase
from app.services.ingestion.storage import remove_kb_dir
from app.services.retrieval import index_status
from app.services.retrieval.bm25_retriever import clear_bm25_index
from app.services.retrieval.dense_retriever import DenseRetriever
from app.services.retrieval.qdrant_service import QdrantService

client = TestClient(app)
ADMIN = {"username": "admin", "password": "admin123"}

# 四章 AI 专业内容，区分度高，便于验证 Dense 语义检索各自命中对应章节
DOC_TEXT = (
    "第一章 Transformer 与注意力机制\n\n"
    "Self-Attention 自注意力机制是 Transformer 架构的核心组件。它允许模型在处理序列的每个位置时，"
    "动态关注输入序列中所有其他位置，通过 Query、Key、Value 三组向量的点积计算注意力权重，"
    "再经 Softmax 归一化后对 Value 加权求和，从而有效捕捉长距离依赖关系。多头注意力进一步在多个"
    "子空间中并行计算自注意力，增强模型的表达能力。\n\n"
    "第二章 卷积神经网络\n\n"
    "卷积神经网络 CNN 通过局部感受野与权值共享的卷积核，逐层提取图像的空间层次特征，"
    "从边缘纹理到高层语义。池化层用于降低特征维度并增强平移不变性。CNN 在图像分类、"
    "目标检测与图像分割等计算机视觉任务中表现优异。\n\n"
    "第三章 稀疏检索与 BM25\n\n"
    "BM25 是经典的稀疏检索算法，基于词频 TF 与逆文档频率 IDF 对文档进行相关性打分，"
    "擅长精确的关键词匹配，是信息检索系统中常用的第一路召回。其不足在于难以处理同义词与深层语义相似。\n\n"
    "第四章 优化算法\n\n"
    "梯度下降通过沿损失函数负梯度方向迭代更新参数来最小化目标函数。随机梯度下降 SGD 每次用"
    "小批量样本估计梯度，Adam 等自适应优化器则结合了动量与逐参数自适应学习率，收敛更稳定。"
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
    reason="端到端验收需 MySQL + Qdrant + Redis + 有效 API Key",
)


@pytest.fixture()
def auth_header() -> dict:
    res = client.post("/api/auth/login", json=ADMIN)
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


@pytest.fixture()
def test_collection(monkeypatch):
    """把向量库指向独立测试 collection，用后删除，零污染生产 knowledge_chunks。"""
    name = f"test_e2e15_{uuid.uuid4().hex[:8]}"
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
    clear_bm25_index(kb_id)  # 删除 BM25 索引 pkl（Day 17 上传会自动生成）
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


def _new_kb(auth_header: dict) -> int:
    return client.post(
        "/api/kb", json={"name": f"e2e15-{uuid.uuid4().hex[:8]}"}, headers=auth_header
    ).json()["id"]


def _upload(auth_header: dict, kb_id: int, text: str = DOC_TEXT, filename: str = "ai_course.txt") -> int:
    """上传 TXT（TestClient 会同步执行完 BackgroundTasks：切分 + 建库）。"""
    up = client.post(
        f"/api/kb/{kb_id}/documents",
        headers=auth_header,
        files={"file": (filename, io.BytesIO(text.encode("utf-8")), "text/plain")},
    )
    assert up.status_code == 201, up.text
    return up.json()["id"]


def _child_chunk_count(kb_id: int) -> int:
    """统计该知识库的 child chunk 数（父子双层 P0-1：仅 child 建向量）。"""
    db = SessionLocal()
    try:
        return (
            db.query(DocumentChunk)
            .join(Document, DocumentChunk.document_id == Document.id)
            .filter(Document.kb_id == kb_id, DocumentChunk.chunk_type == "child")
            .count()
        )
    finally:
        db.close()


def test_end_to_end_upload_index_retrieve(auth_header, test_collection):
    """主闭环：上传 -> 自动建库 -> Dense 检索命中 Self-Attention -> 记录延迟基线。"""
    kb_id = _new_kb(auth_header)
    try:
        # 1) 上传 + 自动建库（TestClient 同步执行完后台任务），计时整条建库链路
        t0 = time.perf_counter()
        doc_id = _upload(auth_header, kb_id)
        index_ms = (time.perf_counter() - t0) * 1000

        # 2) 建库结果核验：状态 completed、向量数 == child chunk 数（双层仅 child 建向量）
        body = client.get(f"/api/documents/{doc_id}", headers=auth_header).json()
        assert body["status"] == "completed", body
        assert body["index_status"]["state"] == "completed", body
        chunk_count = body["chunk_count"]
        assert chunk_count >= 4, body  # 四章至少 4 个 chunk
        child_count = _child_chunk_count(kb_id)
        assert child_count > 0
        qsvc = QdrantService(collection=test_collection)
        assert qsvc.count() == child_count

        # 3) Dense 检索 "Self-Attention"，计时
        retriever = DenseRetriever(qdrant=qsvc)
        query = "Self-Attention 自注意力机制是如何工作的"
        t1 = time.perf_counter()
        hits = retriever.search(query, kb_id=kb_id)
        retrieve_ms = (time.perf_counter() - t1) * 1000

        # 4) 验收：命中相关 chunk + 延迟在容忍阈值内
        #    正常 <200ms（验收目标 <2s）；断言阈值放宽到 3s 以容忍 embedding API 偶发网络抖动，
        #    避免因外部依赖波动导致 flaky（实测抖动可达 2.3s，重跑即恢复）
        assert len(hits) > 0
        top1 = hits[0].content
        assert ("Self-Attention" in top1) or ("自注意力" in top1), top1[:60]
        assert retrieve_ms < 3000, f"Dense 检索延迟 {retrieve_ms:.1f}ms 超过 3s"

        # 5) 延迟基线落盘（供论文引用）
        baseline = {
            "doc_filename": "ai_course.txt",
            "chunk_count": chunk_count,
            "index_total_ms": round(index_ms, 1),
            "index_ms_per_chunk": round(index_ms / chunk_count, 1),
            "retrieve_query": query,
            "retrieve_ms": round(retrieve_ms, 1),
            "retrieve_top1_score": round(hits[0].score, 4),
            "retrieve_hit_count": len(hits),
            "dense_latency_under_2s": bool(retrieve_ms < 2000),
            "embedding_model": settings.EMBEDDING_MODEL,
            "vector_dim": settings.EMBEDDING_DIM,
        }
        out_dir = PROJECT_ROOT / "data" / "processed"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "retrieval_latency_baseline.json").write_text(
            json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n[Day15 延迟基线] 建库 {index_ms:.0f}ms/{chunk_count}chunks"
              f"（{index_ms / chunk_count:.1f}ms/chunk）；检索 {retrieve_ms:.1f}ms，"
              f"top1_score={hits[0].score:.4f}，命中 {len(hits)} 条")
    finally:
        _cleanup_kb(kb_id)


def test_end_to_end_multi_topic_retrieval(auth_header, test_collection):
    """多主题 query 各自命中对应章节，验证 Dense 语义检索准确性（3-5 个 query）。"""
    kb_id = _new_kb(auth_header)
    try:
        _upload(auth_header, kb_id)
        retriever = DenseRetriever(qdrant=QdrantService(collection=test_collection))
        cases = [
            ("Self-Attention 注意力机制的原理", ["Self-Attention", "自注意力", "Transformer"]),
            ("卷积神经网络如何做图像识别", ["卷积", "CNN", "图像"]),
            ("BM25 稀疏检索的关键词匹配", ["BM25", "稀疏", "关键词", "IDF"]),
            ("梯度下降优化算法怎么更新参数", ["梯度下降", "优化", "参数", "Adam"]),
        ]
        for query, keywords in cases:
            hits = retriever.search(query, kb_id=kb_id)
            assert hits, f"query={query!r} 无命中"
            top1 = hits[0].content
            assert any(kw in top1 for kw in keywords), (
                f"query={query!r} 的 Top1 未命中预期主题：{top1[:50]}"
            )
    finally:
        _cleanup_kb(kb_id)


def test_end_to_end_reindex_preserves_retrieval(auth_header, test_collection):
    """reindex 重建后向量数不翻倍且检索仍命中（Day 14 reindex + Day 13 检索闭环）。"""
    kb_id = _new_kb(auth_header)
    try:
        _upload(auth_header, kb_id)
        qsvc = QdrantService(collection=test_collection)
        before = qsvc.count()
        assert before > 0

        rr = client.post(f"/api/kb/{kb_id}/reindex", headers=auth_header)
        assert rr.status_code == 200, rr.text
        st = client.get(f"/api/kb/{kb_id}/reindex/status", headers=auth_header).json()
        assert st["state"] == "completed", st
        assert qsvc.count() == before  # 重建幂等，不翻倍

        hits = DenseRetriever(qdrant=qsvc).search("Self-Attention 注意力机制", kb_id=kb_id)
        assert hits and ("Self-Attention" in hits[0].content or "自注意力" in hits[0].content)
    finally:
        _cleanup_kb(kb_id)
