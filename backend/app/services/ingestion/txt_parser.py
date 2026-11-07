"""TXT 解析器（Day 8）

职责：
- 以 UTF-8 读取文本文件（含 BOM），并按 gb18030/big5 容错回退
- 按空行分割段落
- 轻量标题识别（无字号信息，基于编号/Markdown/中文章节模式），
  为每个段落标注 section_title，保持与 PDF 解析一致的输出结构
- 输出 List[ParsedBlock]，TXT 无页码，page_no 统一为 None

清洗（去空白/异常字符/页眉页脚）由 cleaner 统一处理，本模块只做结构化解析。
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

from app.services.ingestion.pdf_parser import ParsedBlock

logger = logging.getLogger(__name__)

# 尝试解码的顺序：utf-8-sig 可兼容带/不带 BOM 的 UTF-8；gb18030 覆盖 GBK/GB2312
_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "big5")

# 段落分隔：一个或多个空行
_PARA_SPLIT_RE = re.compile(r"\n[ \t]*\n")

# 标题模式（TXT 无字号，按文本特征识别）
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_CN_CHAPTER_RE = re.compile(r"^第\s*[一二三四五六七八九十百千0-9]+\s*[章节篇部]")
_CN_ENUM_RE = re.compile(r"^[一二三四五六七八九十]+\s*[、.．]\s*\S")
_NUM_SECTION_RE = re.compile(r"^(\d+(?:\.\d+)*)[\s、.．]\s*\S")
_HEADING_MAX_LEN = 60


def read_text_file(path: Path) -> str:
    """读取文本文件内容，多编码容错。"""
    raw = path.read_bytes()
    for enc in _ENCODINGS:
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    logger.warning("TXT 无法按常见编码解码，使用 utf-8 replace 回退：%s", path)
    return raw.decode("utf-8", errors="replace")


def detect_heading(paragraph: str) -> tuple[bool, int | None, str | None]:
    """判断段落是否为标题，返回 (is_heading, level, 标题文本)。

    仅当段落为单行且不超过长度上限时才可能是标题。
    md_parser 共用此函数，OCR 产物的 Markdown 层级由此还原为 heading + level。
    """
    text = paragraph.strip()
    if not text or "\n" in text or len(text) > _HEADING_MAX_LEN:
        return False, None, None

    md = _MD_HEADING_RE.match(text)
    if md:
        return True, len(md.group(1)), md.group(2).strip()

    if _CN_CHAPTER_RE.match(text):
        return True, 1, text

    num = _NUM_SECTION_RE.match(text)
    if num:
        # 1 -> level1, 1.1 -> level2, 1.1.1 -> level3
        depth = num.group(1).count(".") + 1
        return True, min(depth, 6), text

    if _CN_ENUM_RE.match(text):
        return True, 2, text

    return False, None, None


def parse_txt(path: str | Path) -> list[ParsedBlock]:
    """解析 TXT 文件为 ParsedBlock 列表（按段落）。

    Args:
        path: TXT 文件路径

    Returns:
        List[ParsedBlock]，page_no 均为 None；metadata 含 type/level/section_title

    Raises:
        FileNotFoundError: 文件不存在
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"TXT 文件不存在：{file_path}")

    content = read_text_file(file_path)
    # 归一化换行：真实 TXT 常见 CRLF/CR，统一为 LF 后再按空行分段
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [p.strip() for p in _PARA_SPLIT_RE.split(content)]

    blocks: list[ParsedBlock] = []
    current_section: str | None = None
    for para in paragraphs:
        if not para:
            continue
        is_heading, level, heading_text = detect_heading(para)
        if is_heading:
            current_section = heading_text
            metadata = {
                "type": "heading",
                "level": level,
                "section_title": heading_text,
                "font_size": None,
                "bold": False,
            }
        else:
            metadata = {
                "type": "text",
                "level": None,
                "section_title": current_section,
                "font_size": None,
                "bold": False,
            }
        blocks.append(ParsedBlock(text=para, page_no=None, metadata=metadata))

    if not blocks:
        logger.warning("TXT 未解析出任何段落：%s", file_path)
    return blocks
