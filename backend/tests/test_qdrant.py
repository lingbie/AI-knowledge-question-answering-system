"""Day 12 Qdrant 集成测试

分两层：
1. QdrantService 纯向量操作（随机向量，不依赖 Embedding/MySQL）：建 collection、upsert、count、按 document_id/kb_id 删除
2. index_document_chunks 端到端（需 MySQL + 有效 API Key）：造 chunks -> 编码 -> 写入 Qdrant -> 回填 vector_point_id

所有测试用独立 collection（test_qdrant_xxx），用后删除，避免污染生产 knowledge_chunks。
Qdrant 不可用时整体跳过。

运行（backend 目录下）：
    .\\venv\\Scripts\\python.exe -m pytest tests/test_qdrant.py -v
"""
import random
import uuid

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct
from sqlalchemy import text as sql_text

from app.core.config import settings
from app.core.database import SessionLocal, engine
from app.models import Document, DocumentChunk, KnowledgeBase
from app.services.retrieval.embedding import EmbeddingService
from app.services.retrieval.index_builder import index_document_chunks
from app.services.retrieval.qdrant_service import QdrantService


def _qdrant_available() -> bool:
    try:
        c = QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT, timeout=5)
        c.get_collections()
        return True
    except Exception:  # noqa: BLE001
        return False


def _mysql_available() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(sql_text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


def _key_configured() -> bool:
    k = settings.SILICONFLOW_API_KEY
    return bool(k) and not k.startswith("sk-xxxx")


def _rand_vec(dim: int = 1024, seed: int = 0) -> list[float]:
    r = random.Random(seed)
    return [r.random() + 0.01 for _ in range(dim)]


pytestmark = pytest.mark.skipif(not _qdrant_available(), reason="Qdrant 不可用")

requires_db_emb = pytest.mark.skipif(
    not (_mysql_available() and _key_configured()),
    reason="端到端建库需 MySQL + 有效 SILICONFLOW_API_KEY",
)


@pytest.fixture()
def qsvc() -> QdrantService:
    """独立测试 collection，用后删除。"""
    svc = QdrantService(collection=f"test_qdrant_{uuid.uuid4().hex[:8]}")
    yield svc
    svc.delete_collection()


# ---------------- QdrantService 层（随机向量，无需 Embedding/MySQL） ----------------

def test_ensure_collection_dim_and_distance(qsvc):
    """创建 collection 并验证 1024 维 / Cosine。"""
    name = qsvc.ensure_collection()
    assert qsvc.collection_exists()
    info = qsvc.client.get_collection(name)
    vectors = info.config.params.vectors
    vp = vectors.get("") or next(iter(vectors.values())) if isinstance(vectors, dict) else vectors
    assert vp.size == settings.EMBEDDING_DIM == 1024
    assert vp.distance == Distance.COSINE


def test_upsert_and_count(qsvc):
    pts = [
        PointStruct(id=str(uuid.uuid4()), vector=_rand_vec(seed=i), payload={"document_id": 1, "kb_id": 1})
        for i in range(3)
    ]
    assert qsvc.upsert_vectors(pts) == 3
    assert qsvc.count() == 3


def test_upsert_empty_noop(qsvc):
    assert qsvc.upsert_vectors([]) == 0


def test_delete_by_document_id(qsvc):
    pts = [
        PointStruct(id=str(uuid.uuid4()), vector=_rand_vec(seed=1), payload={"document_id": 10, "kb_id": 1}),
        PointStruct(id=str(uuid.uuid4()), vector=_rand_vec(seed=2), payload={"document_id": 10, "kb_id": 1}),
        PointStruct(id=str(uuid.uuid4()), vector=_rand_vec(seed=3), payload={"document_id": 20, "kb_id": 1}),
    ]
    qsvc.upsert_vectors(pts)
    assert qsvc.count() == 3
    qsvc.delete_by_document_id(10)
    assert qsvc.count() == 1


def test_delete_by_kb_id(qsvc):
    pts = [
        PointStruct(id=str(uuid.uuid4()), vector=_rand_vec(seed=1), payload={"document_id": 1, "kb_id": 100}),
        PointStruct(id=str(uuid.uuid4()), vector=_rand_vec(seed=2), payload={"document_id": 2, "kb_id": 200}),
    ]
    qsvc.upsert_vectors(pts)
    qsvc.delete_by_kb_id(100)
    assert qsvc.count() == 1


# ---------------- index_document_chunks 端到端（MySQL + Embedding + Qdrant） ----------------

def _mk_kb_doc_chunks(db, contents):
    """造一个 KB + Document + 若干 Chunk，返回 (kb, doc)。"""
    kb = KnowledgeBase(name=f"vec-{uuid.uuid4().hex[:8]}", description="建库测试")
    db.add(kb)
    db.commit()
    db.refresh(kb)
    doc = Document(
        kb_id=kb.id, filename="v.txt", file_type="txt", size=10,
        path=f"raw/{kb.id}/v.txt", hash=uuid.uuid4().hex, status="completed",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    for i, txt in enumerate(contents):
        db.add(DocumentChunk(
            document_id=doc.id, chunk_no=i, content=txt,
            page_no=(i + 1), section_title=f"第{i}节", chunk_hash=uuid.uuid4().hex,
        ))
    db.commit()
    return kb, doc


def _cleanup_kb(db, kb_id):
    from app.services.ingestion.storage import remove_kb_dir
    kb = db.get(KnowledgeBase, kb_id)
    if kb is not None:
        remove_kb_dir(kb_id)
        db.delete(kb)
        db.commit()


@requires_db_emb
def test_index_document_chunks_end_to_end(qsvc):
    db = SessionLocal()
    kb_id = None
    try:
        kb, doc = _mk_kb_doc_chunks(db, [
            "注意力机制是深度学习模型中的核心组件。",
            "混合检索融合了稀疏检索与稠密向量检索两种方式。",
        ])
        kb_id = kb.id

        n = index_document_chunks(db, doc.id, embedding=EmbeddingService(), qdrant=qsvc)
        assert n == 2
        assert qsvc.count() == 2

        # 回填 vector_point_id
        chunks = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).all()
        assert all(c.vector_point_id for c in chunks)

        # payload 字段完整（计划要求 kb_id/document_id/chunk_id/page_no/section_title）
        got, _ = qsvc.client.scroll(
            collection_name=qsvc.collection, limit=10, with_payload=True, with_vectors=False
        )
        by_chunk_id = {p.payload["chunk_id"]: p.payload for p in got}
        for c in chunks:
            pl = by_chunk_id[c.id]
            assert pl["kb_id"] == kb.id
            assert pl["document_id"] == doc.id
            assert pl["content"] == c.content
            assert pl["section_title"] == c.section_title
            assert pl["page_no"] == c.page_no
            assert "chunk_no" in pl
    finally:
        if kb_id is not None:
            _cleanup_kb(db, kb_id)
        db.close()


@requires_db_emb
def test_index_reindex_idempotent(qsvc):
    """常规 index 幂等（复用 UUID，count 不增）；reindex 重建（UUID 变化，count 仍不翻倍）。"""
    db = SessionLocal()
    kb_id = None
    try:
        kb, doc = _mk_kb_doc_chunks(db, ["重排序模型可提升检索结果的相关性。"])
        kb_id = kb.id
        emb = EmbeddingService()

        def _pid():
            return db.query(DocumentChunk).filter_by(document_id=doc.id).first().vector_point_id

        assert index_document_chunks(db, doc.id, embedding=emb, qdrant=qsvc) == 1
        first_pid = _pid()
        # 再次常规 index：复用同一 UUID，upsert 覆盖，count 不增
        assert index_document_chunks(db, doc.id, embedding=emb, qdrant=qsvc) == 1
        assert qsvc.count() == 1
        assert _pid() == first_pid
        # reindex：先删后建，count 仍为 1，UUID 变化
        assert index_document_chunks(db, doc.id, reindex=True, embedding=emb, qdrant=qsvc) == 1
        assert qsvc.count() == 1
        assert _pid() != first_pid
    finally:
        if kb_id is not None:
            _cleanup_kb(db, kb_id)
        db.close()
