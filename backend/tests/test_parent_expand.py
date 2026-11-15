"""Parent 扩展（加分项 P0-1）单元测试

expand_to_parents：Child 命中 -> 回查 Parent 组装上下文。
覆盖：扩展替换、同 Parent 去重（保留最高分）、存量无 Parent 透传、db=None 透传。
需 MySQL，不可用时自动跳过。

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_parent_expand.py -v
"""
import uuid

import pytest
from sqlalchemy import text as sql_text

from app.core.database import SessionLocal, engine
from app.models import Document, DocumentChunk, KnowledgeBase
from app.services.rag.rag_service import expand_to_parents
from app.services.retrieval.dense_retriever import RetrievedChunk


def _rc(chunk_id, score, content, document_id=1):
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=score,
        content=content,
        kb_id=1,
        document_id=document_id,
        chunk_no=chunk_id,
        page_no=9,
        section_title="CHILD_SEC",
        source="dense",
    )


@pytest.fixture()
def db_with_chunks():
    """构造 KB/文档 + 1 个 parent（含两个 child）+ 1 个无父 child（存量单层）。"""
    try:
        with engine.connect() as conn:
            conn.execute(sql_text("SELECT 1"))
    except Exception:  # noqa: BLE001
        pytest.skip("MySQL 不可用，跳过 Parent 扩展测试")

    db = SessionLocal()
    kb = KnowledgeBase(name=f"父子扩展-{uuid.uuid4().hex[:8]}", description="test")
    db.add(kb)
    db.commit()
    db.refresh(kb)
    doc = Document(
        kb_id=kb.id, filename="t.txt", file_type="txt", size=1,
        path="data/raw/t.txt", hash="hash-expand", status="completed",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    parent = DocumentChunk(
        document_id=doc.id, chunk_no=0, content="PARENT-CONTENT 完整上下文",
        page_no=5, section_title="PARENT_SEC", chunk_type="parent",
        chunk_hash="p" * 64,
    )
    db.add(parent)
    db.flush()
    child_a = DocumentChunk(
        document_id=doc.id, chunk_no=1, content="child-a",
        page_no=9, section_title="CHILD_SEC", chunk_type="child",
        parent_chunk_id=parent.id, chunk_hash="a" * 64,
    )
    child_b = DocumentChunk(
        document_id=doc.id, chunk_no=2, content="child-b",
        page_no=9, section_title="CHILD_SEC", chunk_type="child",
        parent_chunk_id=parent.id, chunk_hash="b" * 64,
    )
    legacy = DocumentChunk(
        document_id=doc.id, chunk_no=3, content="legacy-single-layer",
        page_no=9, section_title="CHILD_SEC", chunk_type="child",
        parent_chunk_id=None, chunk_hash="l" * 64,
    )
    db.add_all([child_a, child_b, legacy])
    db.commit()
    db.refresh(child_a)
    db.refresh(child_b)
    db.refresh(legacy)

    yield db, parent, child_a, child_b, legacy

    db.delete(kb)  # 级联删除 document/chunks
    db.commit()
    db.close()


def test_expand_replaces_with_parent(db_with_chunks):
    db, parent, child_a, _, _ = db_with_chunks
    hits = [_rc(child_a.id, 0.9, "child-a")]
    out = expand_to_parents(db, hits)
    assert len(out) == 1
    assert out[0].content == parent.content
    assert out[0].page_no == parent.page_no
    assert out[0].section_title == parent.section_title
    # 检索层口径字段保持 Child
    assert out[0].chunk_id == child_a.id
    assert out[0].score == 0.9
    # 入参不被修改
    assert hits[0].content == "child-a"


def test_expand_dedup_same_parent_keeps_highest_score(db_with_chunks):
    db, _, child_a, child_b, _ = db_with_chunks
    hits = [
        _rc(child_a.id, 0.95, "child-a"),
        _rc(child_b.id, 0.60, "child-b"),
    ]
    out = expand_to_parents(db, hits)
    assert len(out) == 1, "同一 Parent 的多个 Child 应去重"
    assert out[0].chunk_id == child_a.id, "应保留分数最高的 Child"
    assert out[0].score == 0.95


def test_expand_legacy_child_passthrough(db_with_chunks):
    db, _, _, _, legacy = db_with_chunks
    hits = [_rc(legacy.id, 0.8, "legacy-single-layer")]
    out = expand_to_parents(db, hits)
    assert len(out) == 1
    assert out[0].content == "legacy-single-layer", "无 Parent 的存量命中应原样透传"
    assert out[0].page_no == 9
    assert out[0].section_title == "CHILD_SEC"


def test_expand_mixed_and_no_db(db_with_chunks):
    db, parent, child_a, child_b, legacy = db_with_chunks
    hits = [_rc(child_a.id, 0.9, "child-a"), _rc(legacy.id, 0.7, "legacy-single-layer")]
    out = expand_to_parents(db, hits)
    assert len(out) == 2
    assert out[0].content == parent.content
    assert out[1].content == "legacy-single-layer"

    # db=None（无会话上下文）：全部透传
    out2 = expand_to_parents(None, hits)
    assert out2 == hits
