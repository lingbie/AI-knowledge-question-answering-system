"""PDF 解析器单元测试（Day 7）

用 pymupdf 现场生成含多级标题、跨页、中英文混排的测试 PDF，
验证 parse_pdf 的页码保留、字号标题层级判定、section_title 传递与输出结构。

运行（backend 目录下）：
    .\\venv\\Scripts\\python.exe -m pytest tests/test_pdf_parser.py -v
"""
from pathlib import Path

import pymupdf
import pytest

from app.services.ingestion.pdf_parser import ParsedBlock, parse_pdf

CJK_FONT = "china-s"  # pymupdf 内置简体中文字体


def _put(page, y, text, size):
    """在页面上写一行文本，返回写入后的 y 坐标偏移量。"""
    page.insert_text((72, y), text, fontname=CJK_FONT, fontsize=size)
    return y + size + 12


def _build_sample_pdf(path: Path) -> None:
    """构造两页示例 PDF：
    第1页 第一章 绪论(24) / 1.1 研究背景(18) / 正文(12) / 1.1.1 细节(14) / 正文(12)
    第2页 第二章 方法(24) / 正文(12)
    """
    doc = pymupdf.open()

    p1 = doc.new_page()
    y = 80
    y = _put(p1, y, "第一章 绪论", 24)
    y = _put(p1, y, "1.1 研究背景", 18)
    y = _put(p1, y, "人工智能技术在近年来取得了显著进展，" * 2, 12)
    y = _put(p1, y, "尤其是深度学习模型在多个领域得到广泛应用。" * 2, 12)
    y = _put(p1, y, "1.1.1 具体细节", 14)
    _put(p1, y, "本系统采用检索增强生成技术来提升回答质量。" * 2, 12)

    p2 = doc.new_page()
    y = 80
    y = _put(p2, y, "第二章 方法", 24)
    _put(p2, y, "混合检索结合了 BM25 与稠密向量检索的优势。" * 2, 12)

    doc.save(str(path))
    doc.close()


@pytest.fixture()
def sample_pdf(tmp_path: Path) -> Path:
    pdf_path = tmp_path / "sample.pdf"
    _build_sample_pdf(pdf_path)
    return pdf_path


def _find(blocks, needle):
    for b in blocks:
        if needle in b.text:
            return b
    return None


def test_parse_returns_blocks_with_structure(sample_pdf):
    blocks = parse_pdf(sample_pdf)
    assert blocks, "应解析出至少一个文本块"
    assert all(isinstance(b, ParsedBlock) for b in blocks)
    # 输出结构 {text, page_no, metadata}
    d = blocks[0].to_dict()
    assert set(d.keys()) == {"text", "page_no", "metadata"}
    for b in blocks:
        assert b.page_no >= 1
        assert "type" in b.metadata
        assert "font_size" in b.metadata
        assert "section_title" in b.metadata


def test_page_no_preserved(sample_pdf):
    blocks = parse_pdf(sample_pdf)
    pages = {b.page_no for b in blocks}
    assert pages == {1, 2}, f"应覆盖两页，实际 {pages}"
    # 第二章在第二页
    ch2 = _find(blocks, "第二章 方法")
    assert ch2 is not None and ch2.page_no == 2


def test_heading_level_by_font_size(sample_pdf):
    blocks = parse_pdf(sample_pdf)
    ch1 = _find(blocks, "第一章 绪论")
    sub = _find(blocks, "1.1 研究背景")
    subsub = _find(blocks, "1.1.1 具体细节")
    assert ch1 and ch1.metadata["type"] == "heading"
    assert sub and sub.metadata["type"] == "heading"
    assert subsub and subsub.metadata["type"] == "heading"
    # 字号越大层级越靠前：24 -> level1, 18 -> level2, 14 -> level3
    assert ch1.metadata["level"] == 1
    assert sub.metadata["level"] == 2
    assert subsub.metadata["level"] == 3
    assert ch1.metadata["level"] < sub.metadata["level"] < subsub.metadata["level"]


def test_body_text_not_heading(sample_pdf):
    blocks = parse_pdf(sample_pdf)
    body = _find(blocks, "人工智能技术在近年来")
    assert body is not None
    assert body.metadata["type"] == "text"
    assert body.metadata["level"] is None


def test_section_title_propagation(sample_pdf):
    blocks = parse_pdf(sample_pdf)
    body1 = _find(blocks, "人工智能技术在近年来")
    # 该正文位于 1.1 研究背景 之下
    assert body1.metadata["section_title"] == "1.1 研究背景"

    body2 = _find(blocks, "混合检索结合了")
    # 第二页正文归属于 第二章 方法
    assert body2.metadata["section_title"] == "第二章 方法"


def test_nonexistent_file_raises():
    with pytest.raises(FileNotFoundError):
        parse_pdf("no/such/file.pdf")


def test_blank_pdf_returns_empty(tmp_path):
    """无文本的空白 PDF 应返回空列表，而非报错。"""
    blank = tmp_path / "blank.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(blank))
    doc.close()
    assert parse_pdf(blank) == []


def test_invalid_file_raises(tmp_path):
    """非 PDF 内容应抛 ValueError。"""
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"this is not a pdf at all")
    with pytest.raises(ValueError):
        parse_pdf(bad)
