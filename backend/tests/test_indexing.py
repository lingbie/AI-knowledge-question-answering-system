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
from app.models import KnowledgeBase
from app.services.ingestion.storage import remove_kb_dir
from app.services.retrieval import index_status
from app.services.retrieval.qdrant_service import QdrantService

client = TestClient(app)
ADMIN = {"username": "admin", "password": "admin123"}

TXT = (
    "第一章 人工智能概述\n\n"
    "人工智能是计算机科学的一个分支，致力于研究和开发能够模拟、延伸和扩展人类智能的理论、方法和技术。"
    "它涵盖机器学习、深度学习、自然语言处理、计算机视觉等多个方向。近年来随着算力和数据的提升，"
    "人工智能在语音识别、图像识别、智能推荐等领域取得了突破性进展。\n\n"
    "第二章 混合检索技术\n\n"
    "混合检索结合了稀疏检索与稠密向量检索的优势。稀疏检索以 BM25 为代表，擅长精确的关键词匹配；"
    "稠密向量检索基于 Embedding 模型，擅长语义相似度计算。两路召回结果通过 RRF 融合算法合并，"
    "再经过重排序模型精排，最终返回最相关的文档片段。"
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
    """测试后清理 Redis 中的索引状态孤儿 key（index:*），避免残留。"""
    yield
    try:
        keys = redis_client.keys("index:*")
        if keys:
            redis_client.delete(*keys)
    except Exception:  # noqa: BLE001
        pass


def _cleanup_kb(kb_id: int) -> None:
    """清理测试知识库（MySQL 级联 + 上传目录 + Redis 状态）。Qdrant 由 test_collection fixture 统一删。"""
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


def test_upload_auto_indexes_vectors(auth_header, test_collection):
    """上传文档后自动建库：状态 completed、向量数==chunk数、version 递增。"""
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
        assert body["index_status"]["vector_count"] == body["chunk_count"]

        # Qdrant 测试 collection 中有等量向量
        assert QdrantService(collection=test_collection).count() == body["chunk_count"]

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


def test_reindex_kb_not_found(auth_header):
    assert client.post("/api/kb/999999/reindex", headers=auth_header).status_code == 404


def test_reindex_requires_auth():
    assert client.post("/api/kb/1/reindex").status_code in (401, 403)
    assert client.get("/api/kb/1/reindex/status").status_code in (401, 403)
