"""文本清洗器单元测试（Day 8）

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_cleaner.py -v
"""
from app.services.ingestion.cleaner import (
    clean_blocks,
    clean_text,
    detect_header_footer_texts,
    is_page_number,
    join_wrapped_lines,
    normalize_whitespace,
    strip_abnormal_chars,
)
from app.services.ingestion.pdf_parser import ParsedBlock


def test_strip_abnormal_chars():
    raw = "正常\x00文本\u200b含控制\uFEFF字符\x07"
    assert strip_abnormal_chars(raw) == "正常文本含控制字符"


def test_normalize_whitespace():
    assert normalize_whitespace("a\t\tb   c") == "a b c"
    assert normalize_whitespace("  行首尾  ") == "行首尾"
    assert normalize_whitespace("x\r\ny\rz") == "x\ny\nz"
    assert normalize_whitespace("全\u3000角空格") == "全 角空格"


def test_join_cjk_without_space():
    assert join_wrapped_lines("人工智能技术\n在近年来发展") == "人工智能技术在近年来发展"


def test_join_english_with_space():
    assert join_wrapped_lines("the quick brown\nfox jumps") == "the quick brown fox jumps"


def test_join_mixed_boundary():
    # 中文与英文相邻不加空格
    assert join_wrapped_lines("使用 BM25\n算法检索") == "使用 BM25算法检索"


def test_clean_text_pipeline():
    raw = "第一段开头\n继续第一段\u200b\n\n"
    # clean_text 会合并软换行（无空行分隔视为同段）
    assert clean_text("机器\n学习") == "机器学习"
    assert clean_text("  \x00  ") == ""
    assert clean_text(raw) == "第一段开头继续第一段"


def test_is_page_number():
    for t in ["1", " 12 ", "- 3 -", "第 5 页", "Page 7", "p.9", "8 / 20"]:
        assert is_page_number(t), t
    for t in ["第一章", "hello", "2024年", "1.1 研究背景"]:
        assert not is_page_number(t), t


def _mk(text, page_no, type_="text"):
    return ParsedBlock(text=text, page_no=page_no, metadata={"type": type_})


def test_detect_header_footer():
    blocks = [
        _mk("人工智能课程资料", 1), _mk("正文第一页内容较长不会被误判为页眉。", 1), _mk("1", 1),
        _mk("人工智能课程资料", 2), _mk("正文第二页讲述检索增强生成的原理。", 2), _mk("2", 2),
        _mk("人工智能课程资料", 3), _mk("正文第三页介绍混合检索与重排序。", 3), _mk("3", 3),
    ]
    hf = detect_header_footer_texts(blocks)
    assert "人工智能课程资料" in hf
    # 正文各不相同，不应被判为页眉页脚
    assert all("正文" not in t for t in hf)


def test_clean_blocks_removes_header_footer_and_page_numbers():
    blocks = [
        _mk("人工智能课程资料", 1), _mk("正文第一页内容。", 1), _mk("1", 1),
        _mk("人工智能课程资料", 2), _mk("正文第二页内容。", 2), _mk("2", 2),
        _mk("人工智能课程资料", 3), _mk("正文第三页内容。", 3), _mk("3", 3),
    ]
    cleaned = clean_blocks(blocks)
    texts = [b.text for b in cleaned]
    assert "人工智能课程资料" not in texts
    assert not any(is_page_number(t) for t in texts)
    assert texts == ["正文第一页内容。", "正文第二页内容。", "正文第三页内容。"]


def test_clean_blocks_preserves_metadata_and_drops_empty():
    blocks = [
        _mk("第一章 绪论", 1, type_="heading"),
        _mk("  \x00 ", 1),               # 清洗后为空 -> 丢弃
        _mk("这是\n正文段落", 1),
    ]
    cleaned = clean_blocks(blocks, remove_repeated=False)
    assert len(cleaned) == 2
    assert cleaned[0].metadata["type"] == "heading"   # metadata 原样保留
    assert cleaned[1].text == "这是正文段落"


def test_clean_blocks_single_page_no_hf_removal():
    """页数不足 3 时不启用重复检测，避免误删正文。"""
    blocks = [_mk("重复行", 1), _mk("重复行", 2)]
    cleaned = clean_blocks(blocks)
    assert [b.text for b in cleaned] == ["重复行", "重复行"]
