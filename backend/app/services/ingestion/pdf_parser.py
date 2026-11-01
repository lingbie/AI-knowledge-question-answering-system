"""PDF 解析器

职责（Day 7）：
- 使用 pymupdf 逐页提取文本，保留页码（1-based）
- 通过字号（font size）判断标题层级：以全文出现最多的字号为正文基准，
  显著大于基准且较短的块视为标题，按字号大小聚类映射为 level 1..6
- 输出 List[ParsedBlock]，每块含 text / page_no / metadata
  metadata 携带 type(heading|text)、level、section_title（当前所属章节标题）、
  font_size、bold，供后续清洗（Day 8）与 Chunk 切分（Day 9）使用

设计要点：
- 直接 `import pymupdf`（PyMuPDF 2.0），不使用已弃用的 `fitz` 别名
- 直接采用 pymupdf 原生 block 分段（每个 block 通常是段落或标题），
  块按 (y, x) 排序以贴近单栏文档阅读顺序
- 章节标题跨页持续传递：遇到新标题即更新当前 section_title
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

logger = logging.getLogger(__name__)

# 判定标题的字号放大阈值：块代表字号 >= 正文字号 * HEADING_SIZE_RATIO 视为候选标题
HEADING_SIZE_RATIO = 1.15
# 粗体标题的放宽阈值（粗体即使字号接近正文也可能是标题）
HEADING_BOLD_RATIO = 1.05
# 标题最大字符数：过长的块即便字号大也不当作标题（多为正文强调）
HEADING_MAX_CHARS = 80
# 最大标题层级
MAX_HEADING_LEVEL = 6

# pymupdf span flags 位标志：bit4(=16) 表示粗体
_FLAG_BOLD = 16


@dataclass
class ParsedBlock:
    """解析后的文本块（段落 / 标题）"""

    text: str
    page_no: int | None                # 1-based 页码；TXT 等无页码文档为 None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转为计划约定的 {text, page_no, metadata} 字典结构"""
        return {"text": self.text, "page_no": self.page_no, "metadata": dict(self.metadata)}


def _block_text_and_style(block: dict[str, Any]) -> tuple[str, float, bool]:
    """从原生 block 聚合出：文本、代表字号（按字符数加权）、是否粗体。

    块内多行以换行连接（软换行的合并交由 Day 8 清洗处理）。
    """
    line_texts: list[str] = []
    size_weight = 0.0
    size_total = 0
    bold_chars = 0
    total_chars = 0
    for line in block.get("lines", []):
        parts: list[str] = []
        for span in line.get("spans", []):
            text = span.get("text", "")
            if not text:
                continue
            size = float(span.get("size", 0.0))
            n = len(text)
            parts.append(text)
            size_weight += size * n
            size_total += n
            if int(span.get("flags", 0)) & _FLAG_BOLD:
                bold_chars += n
            total_chars += n
        line_text = "".join(parts).strip()
        if line_text:
            line_texts.append(line_text)
    text = "\n".join(line_texts)
    if size_total == 0:
        return text, 0.0, False
    rep_size = size_weight / size_total
    is_bold = total_chars > 0 and bold_chars / total_chars >= 0.5
    return text, rep_size, is_bold


def _extract_blocks(doc: pymupdf.Document) -> list[dict[str, Any]]:
    """逐页提取原生文本块，返回带 page_no/text/size/bold 的块列表（按阅读顺序）。"""
    blocks: list[dict[str, Any]] = []
    for page_index in range(doc.page_count):
        page = doc.load_page(page_index)
        page_dict = page.get_text("dict")
        page_blocks = [b for b in page_dict.get("blocks", []) if b.get("type", 1) == 0]
        page_blocks.sort(key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))
        for block in page_blocks:
            text, size, bold = _block_text_and_style(block)
            if not text.strip():
                continue
            blocks.append({"page_no": page_index + 1, "text": text, "size": size, "bold": bold})
    return blocks


def _dominant_body_size(blocks: list[dict[str, Any]]) -> float:
    """以字符数加权统计最常见的字号，作为正文字号基准。"""
    weights: Counter[float] = Counter()
    for blk in blocks:
        # 字号四舍五入到 0.5，抵消渲染误差
        weights[round(blk["size"] * 2) / 2] += len(blk["text"])
    if not weights:
        return 0.0
    return weights.most_common(1)[0][0]


def _assign_heading_levels(heading_sizes: set[float]) -> dict[float, int]:
    """将去重后的标题字号从大到小映射为 level 1..MAX_HEADING_LEVEL。"""
    ordered = sorted(heading_sizes, reverse=True)
    return {size: min(idx + 1, MAX_HEADING_LEVEL) for idx, size in enumerate(ordered)}


def _is_heading(text: str, size: float, bold: bool, body_size: float) -> bool:
    """基于字号判定标题：显著大于正文，或粗体且略大于正文；且长度不太长。"""
    if body_size <= 0 or size <= 0:
        return False
    if len(text) > HEADING_MAX_CHARS:
        return False
    if size >= body_size * HEADING_SIZE_RATIO:
        return True
    if bold and size >= body_size * HEADING_BOLD_RATIO:
        return True
    return False


def parse_pdf(path: str | Path) -> list[ParsedBlock]:
    """解析 PDF，返回按阅读顺序排列的 ParsedBlock 列表。

    Args:
        path: PDF 文件路径

    Returns:
        List[ParsedBlock]，每块含 text / page_no(1-based) / metadata

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 文件加密无法打开或不是有效 PDF
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"PDF 文件不存在：{file_path}")

    try:
        doc = pymupdf.open(str(file_path))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"无法打开 PDF（可能已损坏或非 PDF 格式）：{exc}") from exc

    try:
        if doc.needs_pass:
            doc.authenticate("")  # 空口令尝试
            if doc.needs_pass:
                raise ValueError("PDF 已加密，无法解析")

        blocks = _extract_blocks(doc)
        if not blocks:
            logger.warning("PDF 未提取到任何文本（可能是扫描版）：%s", file_path)
            return []

        body_size = _dominant_body_size(blocks)

        # 第一遍：判定标题，收集标题字号用于层级映射
        heading_flags = [_is_heading(b["text"], b["size"], b["bold"], body_size) for b in blocks]
        heading_sizes = {round(b["size"] * 2) / 2 for b, is_h in zip(blocks, heading_flags) if is_h}
        level_map = _assign_heading_levels(heading_sizes)

        # 第二遍：生成 ParsedBlock，并传递 section_title
        result: list[ParsedBlock] = []
        current_section: str | None = None
        for block, is_heading in zip(blocks, heading_flags):
            rounded_size = round(block["size"] * 2) / 2
            if is_heading:
                current_section = block["text"]
                metadata = {
                    "type": "heading",
                    "level": level_map.get(rounded_size, MAX_HEADING_LEVEL),
                    "section_title": block["text"],
                    "font_size": round(block["size"], 2),
                    "bold": block["bold"],
                }
            else:
                metadata = {
                    "type": "text",
                    "level": None,
                    "section_title": current_section,
                    "font_size": round(block["size"], 2),
                    "bold": block["bold"],
                }
            result.append(ParsedBlock(text=block["text"], page_no=block["page_no"], metadata=metadata))
        return result
    finally:
        doc.close()
