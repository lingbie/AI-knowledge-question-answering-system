"""Chunk 切分器单元测试（Day 9）

包含：
- 纯切分逻辑测试（无需数据库）：元数据完整性、标题断块、超长拆分、重叠、贪心打包
- 入库集成测试（需 MySQL，不可用时自动跳过）：写入 document_chunks、状态置 completed、幂等

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_chunker.py -v
"""
import uuid

import pytest
from sqlalchemy import text as sql_text

from app.core.database import SessionLocal, engine
from app.models import Document, DocumentChunk, KnowledgeBase
from app.services.ingestion.chunker import chunk_blocks, run_chunking
from app.services.ingestion.pdf_parser import ParsedBlock
from app.services.ingestion.storage import resolve_path
from app.services.ingestion.text_utils import count_tokens
from app.core.config import settings


def _block(text, page_no=1, type_="text", section=None):
    return ParsedBlock(
        text=text,
        page_no=page_no,
        metadata={"type": type_, "section_title": section if section is not None else text},
    )


# ------------------------- 纯逻辑测试 -------------------------

def test_count_tokens_basic():
    assert count_tokens("") == 0
    assert count_tokens("中文") == 2
    assert count_tokens("abcd") == 1          # 4 latin chars ~ 1 token
    assert count_tokens("abcdefgh") == 2


def test_empty_blocks_no_chunk():
    assert chunk_blocks([], document_id=1, kb_id=1) == []
    assert chunk_blocks([_block("   ")], document_id=1, kb_id=1) == []


def test_metadata_completeness():
    blocks = [
        _block("第一章 绪论", page_no=1, type_="heading", section="第一章 绪论"),
        _block("这是正文内容。", page_no=1, section="第一章 绪论"),
    ]
    chunks = chunk_blocks(blocks, document_id=42, kb_id=7)
    assert chunks, "应至少产生一个 chunk"
    for i, c in enumerate(chunks):
        assert c.chunk_no == i                     # 从 0 连续编号
        assert c.document_id == 42
        assert c.kb_id == 7
        assert len(c.chunk_hash) == 64             # SHA256 hex
        assert c.content.strip()
        assert "section_title" in c.__dataclass_fields__
    # 元数据字段齐全
    assert all(hasattr(c, "page_no") and hasattr(c, "section_title") for c in chunks)


def test_heading_starts_new_chunk():
    blocks = [
        _block("第一章", page_no=1, type_="heading", section="第一章"),
        _block("正文A", page_no=1, section="第一章"),
        _block("第二章", page_no=2, type_="heading", section="第二章"),
        _block("正文B", page_no=2, section="第二章"),
    ]
    chunks = chunk_blocks(blocks, document_id=1, kb_id=1, chunk_size=384, overlap=64)
    assert len(chunks) == 2
    assert chunks[0].section_title == "第一章"
    assert chunks[0].page_no == 1
    assert "第一章" in chunks[0].content and "正文A" in chunks[0].content
    assert chunks[1].section_title == "第二章"
    assert chunks[1].page_no == 2
    # 标题断块不跨话题重叠：第二个 chunk 不含第一个章节正文
    assert "正文A" not in chunks[1].content


def test_small_blocks_packed_together():
    blocks = [_block(f"短句{i}。", page_no=1, section="S") for i in range(5)]
    chunks = chunk_blocks(blocks, document_id=1, kb_id=1, chunk_size=384, overlap=64)
    assert len(chunks) == 1
    for i in range(5):
        assert f"短句{i}。" in chunks[0].content


def test_oversized_block_split_within_size():
    # 单个超长块（无标题），chunk_size 很小，强制 fallback 拆分
    long_text = "".join(f"第{i}句话内容。" for i in range(40))
    blocks = [_block(long_text, page_no=3, section="长段")]
    chunk_size = 20
    chunks = chunk_blocks(blocks, document_id=1, kb_id=1, chunk_size=chunk_size, overlap=5)
    assert len(chunks) > 1, "超长块应被拆成多个 chunk"
    # 每个 chunk token 数不超过窗口（overlap 已计入预算）
    for c in chunks:
        assert count_tokens(c.content) <= chunk_size
        assert c.page_no == 3
        assert c.section_title == "长段"
    # 内容无丢失：所有句子都能在 chunks 中找到
    joined = "".join(c.content for c in chunks)
    for i in range(40):
        assert f"第{i}句话内容。" in joined


def test_overlap_between_consecutive_chunks():
    body = "句一。句二。句三。句四。句五。句六。"
    blocks = [_block(body, page_no=1, section="S")]
    chunk_size = 7
    chunks = chunk_blocks(blocks, document_id=1, kb_id=1, chunk_size=chunk_size, overlap=3)
    assert len(chunks) >= 2
    # 每个 chunk 总长不超窗口（重叠已计入预算）
    for c in chunks:
        assert count_tokens(c.content) <= chunk_size
    # 后一个 chunk 以前一个的尾句（重叠）开头
    assert chunks[1].content.startswith("句二。")
    assert "句二。" in chunks[0].content
    assert chunks[2].content.startswith("句三。")
    assert chunks[-1].content.startswith("句五。")


def test_save_chunks_idempotent_and_run_chunking(tmp_path):
    """入库集成测试：需 MySQL，不可用则跳过。"""
    try:
        with engine.connect() as conn:
            conn.execute(sql_text("SELECT 1"))
    except Exception:  # noqa: BLE001
        pytest.skip("MySQL 不可用，跳过入库集成测试")

    db = SessionLocal()
    kb_name = f"chunk测试-{uuid.uuid4().hex[:8]}"
    kb = KnowledgeBase(name=kb_name, description="chunker 测试")
    db.add(kb)
    db.commit()
    db.refresh(kb)

    # 写入一个 txt 文件到上传目录，构造 rel_path（与 storage 一致）
    target_dir = settings.upload_dir_path / str(kb.id)
    target_dir.mkdir(parents=True, exist_ok=True)
    file_path = target_dir / "doc.txt"
    file_path.write_text(
        "第一章 测试\n\n这是第一段正文内容，用于验证切分与入库。\n\n这是第二段正文内容。\n",
        encoding="utf-8",
    )
    rel_path = file_path.relative_to(settings.upload_dir_path.parent).as_posix()

    doc = Document(
        kb_id=kb.id,
        filename="doc.txt",
        file_type="txt",
        size=file_path.stat().st_size,
        path=rel_path,
        hash="testhash",
        status="pending",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    try:
        chunks = run_chunking(db, doc)
        assert chunks, "应切分出至少一个 chunk"
        db.refresh(doc)
        assert doc.status == "completed"

        rows = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).all()
        assert len(rows) == len(chunks)
        assert sorted(r.chunk_no for r in rows) == list(range(len(rows)))
        assert all(len(r.chunk_hash) == 64 for r in rows)
        assert all(r.content.strip() for r in rows)
        # resolve_path 能还原出真实存在的文件
        assert resolve_path(doc.path).exists()

        # 再次执行应幂等（不产生重复 chunk）
        chunks2 = run_chunking(db, doc)
        rows2 = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).all()
        assert len(rows2) == len(chunks2) == len(rows)
    finally:
        # 清理：级联删除 KB（含 documents/chunks）+ 物理文件
        db.delete(kb)
        db.commit()
        db.close()
        file_path.unlink(missing_ok=True)
        try:
            target_dir.rmdir()
        except OSError:
            pass
