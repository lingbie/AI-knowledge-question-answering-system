"""Day 10 入库串联端到端测试

覆盖验收标准：上传 PDF -> 自动解析/清洗/切分/入库 -> 数据库有 chunks（含 page_no, section_title）；
删除文档 -> chunks 同步删除、物理文件移除。

TestClient 会在响应返回前同步执行 BackgroundTasks，因此上传后即可断言入库结果。
需真实 MySQL，不可用时整体跳过。

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_documents_e2e.py -v
"""
import io
import uuid

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text as sql_text

from app.core.config import settings
from app.core.database import SessionLocal, engine
from app.main import app
from app.models import Document, DocumentChunk, KnowledgeBase
from app.services.retrieval.qdrant_service import QdrantService

client = TestClient(app)
ADMIN = {"username": "admin", "password": "admin123"}
CJK_FONT = "china-s"


def _mysql_available() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(sql_text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _mysql_available(), reason="MySQL 不可用")


def _build_pdf_bytes() -> bytes:
    """构造两页 PDF：每页一个大字号标题 + 正文段落。"""
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 80), "第一章 绪论", fontname=CJK_FONT, fontsize=24)
    p1.insert_text((72, 130), "人工智能是研究如何让机器模拟人类智能的学科。" * 2, fontname=CJK_FONT, fontsize=12)
    p1.insert_text((72, 170), "本章介绍研究背景与整体技术路线。" * 2, fontname=CJK_FONT, fontsize=12)
    p2 = doc.new_page()
    p2.insert_text((72, 80), "第二章 方法", fontname=CJK_FONT, fontsize=24)
    p2.insert_text((72, 130), "混合检索结合 BM25 与稠密向量检索的优势。" * 2, fontname=CJK_FONT, fontsize=12)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    buf.seek(0)
    return buf.read()


@pytest.fixture()
def auth_header() -> dict:
    res = client.post("/api/auth/login", json=ADMIN)
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


@pytest.fixture(autouse=True)
def _isolate_collection(monkeypatch):
    """Day 14 后上传会自动建库；把向量库指向独立测试 collection，避免污染生产 knowledge_chunks。"""
    name = f"test_e2e_{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(settings, "QDRANT_COLLECTION", name)
    yield
    QdrantService(collection=name).delete_collection()


def test_upload_triggers_ingestion_and_delete(auth_header):
    kb_name = f"e2e-{uuid.uuid4().hex[:8]}"
    kb_id = client.post("/api/kb", json={"name": kb_name}, headers=auth_header).json()["id"]
    doc_id = None
    try:
        # 1) 上传 PDF -> 201，初始状态 pending
        pdf_bytes = _build_pdf_bytes()
        up = client.post(
            f"/api/kb/{kb_id}/documents",
            headers=auth_header,
            files={"file": ("course.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        )
        assert up.status_code == 201, up.text
        doc_id = up.json()["id"]

        # 2) BackgroundTasks 已同步执行 -> 查询状态应为 completed 且有 chunks
        detail = client.get(f"/api/documents/{doc_id}", headers=auth_header)
        assert detail.status_code == 200
        body = detail.json()
        assert body["status"] == "completed", body
        assert body["chunk_count"] > 0
        assert body["file_type"] == "pdf"

        # 3) 数据库 chunks 含 page_no 与 section_title
        db = SessionLocal()
        try:
            chunks = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).all()
            assert len(chunks) == body["chunk_count"]
            assert all(c.chunk_hash and len(c.chunk_hash) == 64 for c in chunks)
            assert any(c.page_no == 1 for c in chunks)
            assert any(c.page_no == 2 for c in chunks)
            assert any(c.section_title for c in chunks)
            # 章节标题应被识别并作为 section_title
            sections = {c.section_title for c in chunks if c.section_title}
            assert any("第一章" in s for s in sections)
        finally:
            db.close()

        # 4) 物理文件确实落盘
        from app.services.ingestion.storage import resolve_path
        db = SessionLocal()
        try:
            rel_path = db.get(Document, doc_id).path
        finally:
            db.close()
        assert resolve_path(rel_path).exists()

        # 5) 删除文档 -> chunks 同步删除 + 文件移除
        deleted = client.delete(f"/api/documents/{doc_id}", headers=auth_header)
        assert deleted.status_code == 200, deleted.text
        assert deleted.json()["file_removed"] is True

        # 删除后查询 404
        assert client.get(f"/api/documents/{doc_id}", headers=auth_header).status_code == 404

        db = SessionLocal()
        try:
            remaining = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).count()
            assert remaining == 0
        finally:
            db.close()
        assert not resolve_path(rel_path).exists()
        doc_id = None  # 已删除，finally 无需再处理
    finally:
        # 清理知识库（级联删除文档/chunks）及上传目录 + BM25 pkl（Day 17 上传自动生成）
        from app.services.ingestion.storage import remove_kb_dir
        from app.services.retrieval.bm25_retriever import clear_bm25_index
        clear_bm25_index(kb_id)
        db = SessionLocal()
        try:
            kb = db.get(KnowledgeBase, kb_id)
            if kb is not None:
                remove_kb_dir(kb.id)
                db.delete(kb)
                db.commit()
        finally:
            db.close()


def test_get_document_not_found(auth_header):
    assert client.get("/api/documents/999999", headers=auth_header).status_code == 404


def test_delete_document_not_found(auth_header):
    assert client.delete("/api/documents/999999", headers=auth_header).status_code == 404


def test_documents_require_auth():
    assert client.get("/api/documents/1").status_code in (401, 403)
    assert client.delete("/api/documents/1").status_code in (401, 403)
