"""文本清洗器（Day 8）

对解析器（PDF / TXT）产出的 ParsedBlock 列表做统一清洗：
- 去除控制字符、零宽字符等异常字符
- 归一化换行与空白（\r\n -> \n，多空格/制表符 -> 单空格，行首尾空白）
- 丢弃退化行：整行无任何字母/数字/汉字（如 OCR 把分隔线识成一串减号或转义下划线）
  的行直接删掉。这类行既进不了 Embedding（符号密集，真实 token 远超估算、被 API 拒 400），
  又会让 BM25 命中一堆无意义片段，不属正文，应在此处一次性清除
- CJK 感知的软换行合并：段内相邻行按中英文边界拼接（中文不加空格，英文加空格）
- 页眉页脚剔除：跨多页重复出现的短行（如页码、章节页眉）视为页眉页脚并移除

清洗不改变块顺序与 metadata（仅更新 text），空块被丢弃。
"""
from __future__ import annotations

import re
from collections import defaultdict
from math import ceil

from app.services.ingestion.pdf_parser import ParsedBlock
from app.services.ingestion.text_utils import join_cjk_aware

# 控制字符（保留 \t=\x09、\n=\x0a）；\r 在换行归一化后已不存在
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# 零宽 / 不可见格式字符
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
# 页码行：纯数字、- 1 -、第 1 页、Page 1 等
_PAGE_NO_RE = re.compile(
    r"^\s*(?:[-–—]?\s*)?(?:第\s*)?\d{1,4}\s*(?:页|/\s*\d{1,4})?(?:\s*[-–—])?\s*$",
    re.IGNORECASE,
)
_PAGE_WORD_RE = re.compile(r"^\s*(?:page|p\.?)\s*\d{1,4}\s*$", re.IGNORECASE)

# 判定页眉页脚的参数
_HF_MAX_LEN = 40          # 候选行最大长度
_HF_MIN_PAGES = 3         # 文档至少这么多页才启用重复检测
_HF_PAGE_RATIO = 0.5      # 重复出现在 >= 50% 的页面上才判为页眉页脚


def strip_abnormal_chars(text: str) -> str:
    """去除控制字符与零宽字符。"""
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _CONTROL_RE.sub("", text)
    return text


# 退化行判定的最短长度：低于此长度的一行符号可能是表格分隔等有意义内容
_DEGENERATE_MIN_LEN = 6


def is_degenerate_line(line: str) -> bool:
    """整行没有任何字母 / 数字 / 汉字（``str.isalnum()`` 对 CJK 也为 True）时视为退化行。

    典型样本：《MySQL》里 527 字符的减号表格线、《web前端》里 596 字符的转义下划线串
    （均来自扫描版教材分隔线的 OCR 误识）。
    """
    s = line.strip()
    if len(s) < _DEGENERATE_MIN_LEN:
        return False
    return not any(ch.isalnum() for ch in s)


def drop_degenerate_lines(text: str) -> str:
    """逐行剔除退化行（保留其余行的顺序与换行结构）。"""
    if not text:
        return text
    return "\n".join(ln for ln in text.split("\n") if not is_degenerate_line(ln))


def normalize_whitespace(text: str) -> str:
    """归一化换行与空白，但不合并行（保留 \n 结构）。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 全角空格 -> 半角空格
    text = text.replace("\u3000", " ")
    # 每行：制表符转空格、多空格折叠、去行首尾空白
    lines = [re.sub(r"[ \t\f\v]+", " ", ln).strip() for ln in text.split("\n")]
    return "\n".join(lines)


def join_wrapped_lines(text: str) -> str:
    """把段内软换行合并为单行：中文相邻不加空格，英文相邻加单空格。"""
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if not lines:
        return ""
    merged = lines[0]
    for nxt in lines[1:]:
        merged = join_cjk_aware(merged, nxt)
    return merged


def clean_text(text: str) -> str:
    """清洗单段文本：去异常字符 -> 归一化空白 -> 剔除退化行 -> 合并软换行。"""
    text = strip_abnormal_chars(text)
    text = normalize_whitespace(text)
    text = drop_degenerate_lines(text)
    text = join_wrapped_lines(text)
    return text.strip()


def is_page_number(text: str) -> bool:
    """判断是否为页码行。"""
    t = text.strip()
    if not t:
        return False
    return bool(_PAGE_NO_RE.match(t) or _PAGE_WORD_RE.match(t))


def detect_header_footer_texts(blocks: list[ParsedBlock]) -> set[str]:
    """找出跨多页重复出现的短文本（页眉/页脚），返回其规范化文本集合。

    仅在文档页数 >= _HF_MIN_PAGES 时启用；重复覆盖 >= 50% 页面才判定。
    """
    pages_with_no = {b.page_no for b in blocks if b.page_no is not None}
    total_pages = len(pages_with_no)
    if total_pages < _HF_MIN_PAGES:
        return set()

    text_pages: dict[str, set] = defaultdict(set)
    for b in blocks:
        if b.page_no is None:
            continue
        norm = clean_text(b.text)
        if not norm or len(norm) > _HF_MAX_LEN:
            continue
        if b.metadata.get("type") == "heading":
            continue
        text_pages[norm].add(b.page_no)

    threshold = max(2, ceil(total_pages * _HF_PAGE_RATIO))
    return {txt for txt, pgs in text_pages.items() if len(pgs) >= threshold}


def clean_blocks(blocks: list[ParsedBlock], remove_repeated: bool = True) -> list[ParsedBlock]:
    """清洗整个块列表。

    - 对每块文本执行 clean_text
    - 移除页码行、（可选）跨页重复的页眉页脚
    - 丢弃清洗后为空的块
    - 保持原有顺序与 metadata（text 更新为清洗后内容）
    """
    hf_texts = detect_header_footer_texts(blocks) if remove_repeated else set()

    cleaned: list[ParsedBlock] = []
    for b in blocks:
        text = clean_text(b.text)
        if not text:
            continue
        if is_page_number(text):
            continue
        if remove_repeated and text in hf_texts:
            continue
        cleaned.append(ParsedBlock(text=text, page_no=b.page_no, metadata=dict(b.metadata)))
    return cleaned
