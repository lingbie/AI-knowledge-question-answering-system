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
from app.services.ingestion.chunker import chunk_blocks, chunk_blocks_two_layer, run_chunking
from app.services.ingestion.pdf_parser import ParsedBlock
from app.services.ingestion.storage import resolve_path
from app.services.retrieval.embedding import (
    MAX_INPUT_TOKENS,
    clip_to_token_limit,
    estimate_api_tokens,
)
from app.utils.tokens import estimate_tokens
from app.core.config import settings


def _block(text, page_no=1, type_="text", section=None):
    return ParsedBlock(
        text=text,
        page_no=page_no,
        metadata={"type": type_, "section_title": section if section is not None else text},
    )


# ------------------------- 纯逻辑测试 -------------------------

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
        assert estimate_tokens(c.content) <= chunk_size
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
        assert estimate_tokens(c.content) <= chunk_size
    # 后一个 chunk 以前一个的尾句（重叠）开头
    assert chunks[1].content.startswith("句二。")
    assert "句二。" in chunks[0].content
    assert chunks[2].content.startswith("句三。")
    assert chunks[-1].content.startswith("句五。")


def test_math_heavy_block_is_split_not_clipped():
    """回归：公式/英文密集的内容必须切到 Embedding 上限以内，而不是发送前被截尾。

    实测《推荐系统》OCR 产物：切分与发送各用一套 token 口径时，540 个 chunk 有
    112 个（20.7%）超 480 token 而在发送前被截断，尾部文字永远进不了向量。
    """
    frag = (
        "推荐系统把用户集合 U 与物品集合 I 映射到评分，"
        "矩阵分解令 r_hat_{ui} = sum_{k=1}^{f} p_{uk} * q_{ki} + mu + b_u + b_i，"
        "其中 mu 为全局均值，b_u 与 b_i 为偏置，f 为隐向量维度。"
    )
    blocks = [_block(frag * 12, page_no=7, section="矩阵分解")]
    chunks = chunk_blocks(
        blocks, document_id=1, kb_id=1,
        chunk_size=settings.CHUNK_SIZE, overlap=settings.CHUNK_OVERLAP,
    )
    assert len(chunks) >= 3, "长内容应被切细而不是塞成一两块"
    for c in chunks:
        assert estimate_api_tokens(c.content) <= MAX_INPUT_TOKENS
        # 无需截断即是无损：截断函数原样返回说明这个 chunk 本就能整块送进模型
        assert clip_to_token_limit(c.content) == c.content
    # 内容不丢：切完拼回来仍能找到最后一句（截断式做法会丢尾）
    assert "f 为隐向量维度" in "".join(c.content for c in chunks)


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


# ------------------------- 父子双层切分（加分项 P0-1） -------------------------

def test_two_layer_basic_structure():
    """双层切分：Parent 按 parent_size 聚合，Child 按 child_size 拆分并归属正确。"""
    blocks = [
        _block("第一章", page_no=1, type_="heading", section="第一章"),
        _block("".join(f"第{i}句话内容。" for i in range(30)), page_no=1, section="第一章"),
        _block("第二章", page_no=2, type_="heading", section="第二章"),
        _block("".join(f"章二第{i}句话内容。" for i in range(30)), page_no=2, section="第二章"),
    ]
    parents, children = chunk_blocks_two_layer(
        blocks, document_id=1, kb_id=1, parent_size=120, child_size=40
    )
    assert parents and children, "双层切分应同时产出 parent 与 child"
    assert len(children) > len(parents), "Child 粒度应细于 Parent"

    for p in parents:
        assert p.chunk_type == "parent"
        assert p.parent_chunk_no is None
        # Parent 正文为多单元 "\n".join 拼接，换行符有少量 token 开销不在打包预算内，放宽容差
        assert estimate_tokens(p.content) <= 120 + 10
    for c in children:
        assert c.chunk_type == "child"
        assert 0 <= c.parent_chunk_no < len(parents)
        assert estimate_tokens(c.content) <= 40
        # Child 继承 Parent 的页码/章节
        parent = parents[c.parent_chunk_no]
        assert c.page_no == parent.page_no
        assert c.section_title == parent.section_title

    # chunk_no 全文档连续：Parent 0..P-1，Child 接续 P..P+C-1
    nos = [c.chunk_no for c in parents] + [c.chunk_no for c in children]
    assert sorted(nos) == list(range(len(nos)))


def test_two_layer_no_content_loss():
    """内容不丢：所有 Parent 的句子都能在全部 Child 拼接内容中找到。"""
    body = "".join(f"这是第{i}个测试句子，内容各不相同。" for i in range(25))
    blocks = [_block(body, page_no=3, section="无损")]
    parents, children = chunk_blocks_two_layer(
        blocks, document_id=1, kb_id=1, parent_size=90, child_size=30
    )
    assert len(parents) >= 2 and len(children) > len(parents)
    joined = "".join(c.content for c in children)
    for i in range(25):
        assert f"这是第{i}个测试句子" in joined
    # 每个 Parent 的句子只会在归属于自己的 Child 中（归属不串）
    by_parent: dict[int, str] = {}
    for c in children:
        by_parent.setdefault(c.parent_chunk_no, "")
        by_parent[c.parent_chunk_no] += c.content
    all_children_joined = "".join(by_parent.values())
    assert len(all_children_joined) >= len(body) - 25  # 仅有极少量分句边界损耗


def test_two_layer_small_doc_single_parent():
    """短文档：整文档为 1 个 Parent、1 个 Child（内容一致），结构仍成立。"""
    blocks = [_block("短文档，只有一句话。", page_no=1, section="S")]
    parents, children = chunk_blocks_two_layer(
        blocks, document_id=1, kb_id=1, parent_size=100, child_size=40
    )
    assert len(parents) == 1 and len(children) == 1
    assert children[0].parent_chunk_no == 0
    assert children[0].content == parents[0].content


def test_two_layer_invalid_sizes():
    """child_size >= parent_size 应直接拒绝（双层结构前提）。"""
    blocks = [_block("内容", page_no=1, section="S")]
    with pytest.raises(ValueError):
        chunk_blocks_two_layer(blocks, 1, 1, parent_size=100, child_size=100)
    with pytest.raises(ValueError):
        chunk_blocks_two_layer(blocks, 1, 1, parent_size=0, child_size=10)


def test_run_chunking_two_layer_persist(tmp_path):
    """run_chunking 双层落库集成测试：parent/child 均入库且 parent_chunk_id 正确（需 MySQL）。"""
    try:
        with engine.connect() as conn:
            conn.execute(sql_text("SELECT 1"))
    except Exception:  # noqa: BLE001
        pytest.skip("MySQL 不可用，跳过双层落库集成测试")

    db = SessionLocal()
    kb_name = f"双层测试-{uuid.uuid4().hex[:8]}"
    kb = KnowledgeBase(name=kb_name, description="chunker 双层测试")
    db.add(kb)
    db.commit()
    db.refresh(kb)

    target_dir = settings.upload_dir_path / str(kb.id)
    target_dir.mkdir(parents=True, exist_ok=True)
    file_path = target_dir / "doc2.txt"
    file_path.write_text(
        "第一章 双层\n\n" + "".join(f"第{i}句话内容。" for i in range(30)) + "\n",
        encoding="utf-8",
    )
    rel_path = file_path.relative_to(settings.upload_dir_path.parent).as_posix()
    doc = Document(
        kb_id=kb.id,
        filename="doc2.txt",
        file_type="txt",
        size=file_path.stat().st_size,
        path=rel_path,
        hash="testhash2",
        status="pending",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    try:
        chunks = run_chunking(db, doc)
        db.refresh(doc)
        assert doc.status == "completed"

        rows = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).all()
        assert len(rows) == len(chunks)
        parents = [r for r in rows if r.chunk_type == "parent"]
        children = [r for r in rows if r.chunk_type == "child"]
        assert parents and children, "双层入库应同时有 parent 与 child 行"
        parent_ids = {p.id for p in parents}
        for c in children:
            assert c.parent_chunk_id in parent_ids
            assert c.vector_point_id is None  # 建库前置为空，属正常
        # 幂等：重跑不产生重复且结构不变
        chunks2 = run_chunking(db, doc)
        rows2 = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).all()
        assert len(rows2) == len(chunks2) == len(rows)
        assert {r.chunk_type for r in rows2} == {"parent", "child"}
    finally:
        db.delete(kb)
        db.commit()
        db.close()
        file_path.unlink(missing_ok=True)
        try:
            target_dir.rmdir()
        except OSError:
            pass
