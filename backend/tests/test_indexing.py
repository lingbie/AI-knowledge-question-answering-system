"""Day 14 建库自动化端到端测试

覆盖：
1. 上传文档 -> 自动 Embedding + Qdrant 建库（Redis 状态 completed、kb.version 递增、向量数 == chunk 数）
2. POST /api/kb/{kb_id}/reindex -> 删旧重建（状态 completed、向量数不翻倍、version 再递增）
3. DELETE /api/documents/{id} -> 同步清理 Qdrant 向量 + Redis 状态
4. 边界：reindex 404 / 未认证

用 monkeypatch 把 settings.QDRANT_COLLECTION 指向独立测试 collection，实现零污染，用后删除。
TestClient 在响应返回前同步执行完 BackgroundTasks，故可直接断言建库结果。
需 MySQL + Qdrant + Redis + 有效 API Key，任一不可用则整体跳过。

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_indexing.py -v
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
from app.models import Document, DocumentChunk, KnowledgeBase
from app.services.ingestion.storage import remove_kb_dir
from app.services.retrieval import index_status
from app.services.retrieval.bm25_retriever import _index_path, bm25_search, clear_bm25_index
from app.services.retrieval.qdrant_service import QdrantService

client = TestClient(app)
ADMIN = {"username": "admin", "password": "admin123"}

# 四章语料（-> 4 chunks）。BM25 IDF=log((N-df+0.5)/(df+0.5))：N=2 时 query 词若只命中 1 个 chunk，
# IDF=log(1.5/1.5)=0 会退化为零分（极小语料固有现象）。扩到 4 章后 df=1/N=4 -> IDF=log(3.5/1.5)>0，检索有效。
TXT = (
    "第一章 人工智能概述\n\n"
    "人工智能是计算机科学的一个分支，致力于研究和开发能够模拟、延伸和扩展人类智能的理论、方法和技术。"
    "它涵盖机器学习、深度学习、自然语言处理、计算机视觉等多个方向。近年来随着算力和数据的提升，"
    "人工智能在语音识别、图像识别、智能推荐等领域取得了突破性进展。\n\n"
    "第二章 混合检索技术\n\n"
    "混合检索结合了稀疏检索与稠密向量检索的优势。稀疏检索以 BM25 为代表，擅长精确的关键词匹配；"
    "稠密向量检索基于 Embedding 模型，擅长语义相似度计算。两路召回结果通过 RRF 融合算法合并，"
    "再经过重排序模型精排，最终返回最相关的文档片段。\n\n"
    "第三章 注意力机制\n\n"
    "注意力机制允许模型在处理序列时动态聚焦于最相关的部分。自注意力通过计算查询、键、值三者之间的"
    "相关性权重，使得 Transformer 能够并行建模长距离依赖关系，显著提升了序列建模的效率与效果。\n\n"
    "第四章 优化算法\n\n"
    "梯度下降是训练神经网络的基础优化方法。随机梯度下降配合动量与自适应学习率，如 Adam 优化器，"
    "能够在大规模数据上稳定收敛。合理设置学习率与批量大小，对模型最终的收敛速度与性能至关重要。"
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
    reason="建库自动化测试需 MySQL + Qdrant + Redis + 有效 API Key",
)


@pytest.fixture()
def auth_header() -> dict:
    res = client.post("/api/auth/login", json=ADMIN)
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


@pytest.fixture()
def test_collection(monkeypatch):
    """把向量库指向独立测试 collection，用后删除，零污染生产 knowledge_chunks。"""
    name = f"test_idx_{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(settings, "QDRANT_COLLECTION", name)
    yield name
    QdrantService(collection=name).delete_collection()


@pytest.fixture(autouse=True)
def _clean_redis_index_keys():
    """只删除本用例期间新增的 index:* key，避免残留。

    本夹具是 autouse，若改成全局 delete index:*，就会把用户此时正在入库的真实
    教材进度一并抹掉（前端轮询看不到状态）；隔离靠「只回收自己新增的」而不是洗库。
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
    """清理测试知识库（MySQL 级联 + 上传目录 + Redis 状态 + BM25 pkl）。Qdrant 由 test_collection fixture 统一删。"""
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


def _create_kb_with_doc(auth_header: dict):
    """建 KB + 上传 TXT（触发自动建库），返回 (kb_id, doc_id)。"""
    kb_name = f"idx-{uuid.uuid4().hex[:8]}"
    kb_id = client.post("/api/kb", json={"name": kb_name}, headers=auth_header).json()["id"]
    up = client.post(
        f"/api/kb/{kb_id}/documents",
        headers=auth_header,
        files={"file": ("note.txt", io.BytesIO(TXT.encode("utf-8")), "text/plain")},
    )
    assert up.status_code == 201, up.text
    return kb_id, up.json()["id"]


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


def test_upload_auto_indexes_vectors(auth_header, test_collection):
    """上传文档后自动建库：状态 completed、向量数==child chunk 数（双层仅 child 建向量）、version 递增。"""
    kb_name = f"idx-{uuid.uuid4().hex[:8]}"
    kb_id = client.post("/api/kb", json={"name": kb_name}, headers=auth_header).json()["id"]
    try:
        v0 = client.get(f"/api/kb/{kb_id}", headers=auth_header).json()["version"]

        up = client.post(
            f"/api/kb/{kb_id}/documents",
            headers=auth_header,
            files={"file": ("note.txt", io.BytesIO(TXT.encode("utf-8")), "text/plain")},
        )
        assert up.status_code == 201, up.text
        doc_id = up.json()["id"]

        body = client.get(f"/api/documents/{doc_id}", headers=auth_header).json()
        assert body["status"] == "completed", body
        assert body["chunk_count"] > 0
        assert body["index_status"]["state"] == "completed", body
        child_count = _child_chunk_count(kb_id)
        assert child_count > 0
        assert body["index_status"]["vector_count"] == child_count

        # Qdrant 测试 collection 中有等量向量（仅 child）
        assert QdrantService(collection=test_collection).count() == child_count

        # kb.version 因建库而递增
        v1 = client.get(f"/api/kb/{kb_id}", headers=auth_header).json()["version"]
        assert v1 > v0
    finally:
        _cleanup_kb(kb_id)


def test_reindex_endpoint(auth_header, test_collection):
    """POST reindex：删旧重建，状态 completed，向量数不翻倍，version 再递增。"""
    kb_id, _ = _create_kb_with_doc(auth_header)
    try:
        qsvc = QdrantService(collection=test_collection)
        before = qsvc.count()
        assert before > 0
        v0 = client.get(f"/api/kb/{kb_id}", headers=auth_header).json()["version"]

        r = client.post(f"/api/kb/{kb_id}/reindex", headers=auth_header)
        assert r.status_code == 200, r.text
        assert r.json()["state"] == "pending"

        # BackgroundTasks 已同步执行完 -> 状态 completed
        st = client.get(f"/api/kb/{kb_id}/reindex/status", headers=auth_header).json()
        assert st["state"] == "completed", st
        assert st["total_vectors"] == before

        # 重建幂等：向量数不翻倍
        assert qsvc.count() == before
        # version 再递增
        v1 = client.get(f"/api/kb/{kb_id}", headers=auth_header).json()["version"]
        assert v1 > v0

        # Day 17：reindex 同步重建 BM25 索引，关键词检索仍命中
        assert _index_path(kb_id).exists()
        assert bm25_search("BM25 稀疏检索 关键词匹配", kb_id=kb_id)
    finally:
        _cleanup_kb(kb_id)


def test_delete_document_clears_vectors(auth_header, test_collection):
    """删除文档：同步清理 Qdrant 向量与 Redis 状态。"""
    kb_id, doc_id = _create_kb_with_doc(auth_header)
    try:
        qsvc = QdrantService(collection=test_collection)
        assert qsvc.count() > 0

        d = client.delete(f"/api/documents/{doc_id}", headers=auth_header)
        assert d.status_code == 200, d.text
        assert d.json()["vector_removed"] is True

        # 该 KB 仅此一个文档，向量应全部清除
        assert qsvc.count() == 0
        # Redis 文档状态已清
        assert index_status.get_doc_status(doc_id) is None
    finally:
        _cleanup_kb(kb_id)


def test_upload_auto_builds_bm25(auth_header, test_collection):
    """Day 17：上传文档后自动重建 KB 的 BM25 索引，关键词检索命中。"""
    kb_id, _ = _create_kb_with_doc(auth_header)
    try:
        assert _index_path(kb_id).exists()  # BM25 pkl 已自动生成
        hits = bm25_search("BM25 稀疏检索 关键词匹配", kb_id=kb_id)
        assert hits
        assert hits[0].source == "bm25"
        assert ("BM25" in hits[0].content) or ("稀疏检索" in hits[0].content)
    finally:
        _cleanup_kb(kb_id)


def test_delete_document_rebuilds_bm25(auth_header, test_collection):
    """Day 17：删除 KB 内唯一文档后，BM25 索引被清除（无 chunk 不留脏 pkl）。"""
    kb_id, doc_id = _create_kb_with_doc(auth_header)
    try:
        assert _index_path(kb_id).exists()
        d = client.delete(f"/api/documents/{doc_id}", headers=auth_header)
        assert d.status_code == 200, d.text
        assert not _index_path(kb_id).exists()  # 库空 -> pkl 清除
        assert bm25_search("BM25", kb_id=kb_id) == []
    finally:
        _cleanup_kb(kb_id)


def test_reindex_kb_not_found(auth_header):
    assert client.post("/api/kb/999999/reindex", headers=auth_header).status_code == 404


class _StubEmbedding:
    """含 POISON 文本的调用一律抛错（模拟 API 400），其余正常返回。"""

    max_batch = 3

    def encode(self, texts):
        self.batches.append(len(texts))
        if "POISON" in texts:
            raise RuntimeError("400 The parameter is invalid")
        return [[0.1, 0.2] for _ in texts]

    def __init__(self) -> None:
        self.batches: list[int] = []


def test_encode_safely_degrades_and_skips_bad_item():
    """建库容错：单条编码失败只跳过该条，不抛异常、不影响其余 chunk。"""
    from app.services.retrieval.index_builder import _encode_safely

    stub = _StubEmbedding()
    texts = [f"chunk-{i}" for i in range(7)] + ["POISON"]
    out = _encode_safely(stub, texts)

    assert len(out) == len(texts)               # 位置与输入一一对应
    assert out[-1] is None                      # 坏条返回 None，而不是整批失败
    assert all(v is not None for v in out[:7])  # 其余 chunk 照常拿到向量
    assert stub.batches[:2] == [3, 3]           # 正常情况按 max_batch 分批


def test_reindex_requires_auth():
    assert client.post("/api/kb/1/reindex").status_code in (401, 403)
    assert client.get("/api/kb/1/reindex/status").status_code in (401, 403)
