"""TXT 解析器单元测试（Day 8）

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_txt_parser.py -v
"""
from pathlib import Path

import pytest

from app.services.ingestion.txt_parser import parse_txt, read_text_file

SAMPLE = """第一章 绪论

这是第一章的正文内容，介绍研究背景与意义。

1.1 研究意义

这里是研究意义的详细说明，包含多个句子。

## Markdown 标题

这是 markdown 段落的内容。
"""


def _find(blocks, needle):
    for b in blocks:
        if needle in b.text:
            return b
    return None


@pytest.fixture()
def sample_txt(tmp_path: Path) -> Path:
    p = tmp_path / "sample.txt"
    p.write_text(SAMPLE, encoding="utf-8")
    return p


def test_paragraph_split(sample_txt):
    blocks = parse_txt(sample_txt)
    # 3 个标题 + 3 个正文段落
    assert len(blocks) == 6
    assert all(b.page_no is None for b in blocks), "TXT 无页码，page_no 应为 None"


def test_heading_detection(sample_txt):
    blocks = parse_txt(sample_txt)
    ch1 = _find(blocks, "第一章 绪论")
    sub = _find(blocks, "1.1 研究意义")
    md = _find(blocks, "Markdown 标题")
    assert ch1.metadata["type"] == "heading" and ch1.metadata["level"] == 1
    assert sub.metadata["type"] == "heading" and sub.metadata["level"] == 2
    # markdown ## -> level 2，标题文本去掉 # 前缀
    assert md.metadata["type"] == "heading" and md.metadata["level"] == 2
    assert md.text == "## Markdown 标题"
    assert md.metadata["section_title"] == "Markdown 标题"


def test_section_title_propagation(sample_txt):
    blocks = parse_txt(sample_txt)
    body1 = _find(blocks, "这是第一章的正文内容")
    body2 = _find(blocks, "这里是研究意义的详细说明")
    assert body1.metadata["type"] == "text"
    assert body1.metadata["section_title"] == "第一章 绪论"
    assert body2.metadata["section_title"] == "1.1 研究意义"


def test_read_gbk_encoding(tmp_path):
    """非 UTF-8（GBK/GB18030）文件应能容错读取。"""
    p = tmp_path / "gbk.txt"
    content = "中文内容测试\n\n第二段内容。"
    p.write_bytes(content.encode("gb18030"))
    assert read_text_file(p) == content
    blocks = parse_txt(p)
    assert len(blocks) == 2


def test_read_utf8_bom(tmp_path):
    p = tmp_path / "bom.txt"
    p.write_bytes("\ufeff带 BOM 的文本".encode("utf-8"))
    text = read_text_file(p)
    assert not text.startswith("\ufeff")
    assert "带 BOM 的文本" in text


def test_nonexistent_file_raises():
    with pytest.raises(FileNotFoundError):
        parse_txt("no/such/file.txt")


def test_empty_file_returns_empty(tmp_path):
    p = tmp_path / "empty.txt"
    p.write_text("   \n\n  \n", encoding="utf-8")
    assert parse_txt(p) == []


def test_long_paragraph_not_heading(tmp_path):
    """超长单行不应被误判为标题。"""
    p = tmp_path / "long.txt"
    long_line = "1.1 " + "很" * 80
    p.write_text(long_line, encoding="utf-8")
    blocks = parse_txt(p)
    assert len(blocks) == 1
    assert blocks[0].metadata["type"] == "text"
