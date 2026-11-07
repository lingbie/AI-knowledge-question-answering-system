"""OCR 产物解析器（Markdown + 页码标记）

处理 scripts/ocr_textbook.py 的输出格式（页码标记行 + 该页 Markdown）：

    <!-- PAGE:13 -->

    # 第 4 章 查询与索引

    顺序文件的查找是……

    ```c
    #include <stdio.h>
    int main() { ... }
    ```

    <!-- PAGE:14 FAILED -->

职责：
- 按页码标记切页，为每块写入真实 page_no —— 引用卡片的「p98」依赖这一点
- 标题识别复用 txt_parser.detect_heading，把 Markdown 的 # 层级还原为 heading + level
- 代码围栏 ``` 内的内容整体作为一个块，且不参与标题识别
  （C 预处理指令 `# include`、伪代码编号都会被 Markdown 标题规则误判成章节）
- 跨页重复出现的「第N章 …」页首行按页眉丢弃：实测 VLM 会把纸质页眉一并转录，
  而它不是本节标题，不丢弃就会把后续正文的 section_title 带偏
- 编号启发式命中但「不像标题」的行降级为正文：习题与实验步骤会被原样转录成
  「1. 下载 MySQL 安装包，……服务器。」，当作章节名会污染整页的 section_title
- FAILED 占位页整页跳过并在日志汇总：OCR 没认出来的页不能变成检索证据
- 不绑定 OCR 来源：任何符合页码标记约定的 Markdown 都能解析；无标记时退化为
  普通 Markdown（page_no=None），与 txt_parser 行为一致

清洗（异常字符/软换行合并/页眉页脚）由 cleaner 统一处理，本模块只做结构化解析。
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from app.services.ingestion.pdf_parser import ParsedBlock
from app.services.ingestion.txt_parser import detect_heading, read_text_file
from app.services.ingestion.vlm_ocr import PAGE_MARKER_RE

logger = logging.getLogger(__name__)

# 段落分隔：一个或多个空行
_PARA_SPLIT_RE = re.compile(r"^[ \t]*$")
# Markdown 围栏（``` 或 ~~~）：进出各一行
_FENCE_RE = re.compile(r"^\s*(?:```|~~~)")
# Markdown 标题行：即使与正文之间没有空行也强制单独成块
_MD_HEADING_LINE_RE = re.compile(r"^#{1,6}\s+\S")
# 页首的「第N章 / 第N部分 / 第N篇」：靠编号归组，不靠全文相等
# —— 同一页眉被 OCR 认成「第5章 二叉树」/「第5章 树和二叉树」/「第 5 章」时，文本相等会失效
_CHAPTER_HEAD_RE = re.compile(r"^#{1,6}\s*第\s*([0-9〇一二三四五六七八九十百]{1,4})\s*([章篇部])")
# 同一章号作为页首标题出现这么多页即判为页眉（章首真标题只会占 1 页）
_HEADER_MIN_PAGES = 3
# 真小节名的长度上限：实测 12 本教材最长的小节标题约 25 字，超过 40 字必是句子
_MAX_HEADING_CHARS = 40
# 习题里的填空位「\_\_\_\_」或「____」
_BLANK_MARK_RE = re.compile(r"(?:\\?_){3,}")
# 句末标点：以这些结尾且不算短的行是陈述句，不是标题
_SENTENCE_END_CHARS = "。！？；"
_SENTENCE_MIN_CHARS = 12


def _looks_like_heading(text: str) -> bool:
    """标题候选行是否真的像标题（不能只信编号启发式）。

    VLM 会把书末习题、实验步骤原样转录为「1. 事务的 ACID 特性包括……、持久性。」，
    这种行同时命中 txt_parser 的「数字编号」规则，不拦就会把整页正文的
    section_title 换成一道题，引用卡片上就会显示不成句的长标题。
    """
    if len(text) > _MAX_HEADING_CHARS:
        return False
    if _BLANK_MARK_RE.search(text):
        return False
    if len(text) > _SENTENCE_MIN_CHARS and text[-1] in _SENTENCE_END_CHARS:
        return False
    return True


def _iter_pages(content: str) -> Iterator[tuple[int | None, bool, str]]:
    """按页码标记把全文切成 (page_no, failed, 该页文本)。

    首个标记之前的内容归入 page_no=None（手写的无标记 Markdown 走这条路径）。
    """
    page_no: int | None = None
    failed = False
    seen_marker = False
    buf: list[str] = []
    for line in content.split("\n"):
        match = PAGE_MARKER_RE.match(line.strip())
        if match:
            if seen_marker or buf:
                yield page_no, failed, "\n".join(buf)
            page_no = int(match.group(1))
            failed = bool(match.group(2))
            seen_marker = True
            buf = []
            continue
        buf.append(line)
    if seen_marker or buf:
        yield page_no, failed, "\n".join(buf)


def _split_blocks(text: str) -> list[tuple[str, bool]]:
    """把一页文本切成 (块文本, 是否代码块)。

    - 空行分段；Markdown 标题行强制单独成段
    - ``` 围栏内的内容整体保留为一个块（含围栏行），未闭合的围栏也照样收下来
    """
    blocks: list[tuple[str, bool]] = []
    para: list[str] = []
    code: list[str] = []
    in_fence = False

    def flush_para() -> None:
        if para:
            blocks.append(("\n".join(para), False))
            para.clear()

    for line in text.split("\n"):
        if _FENCE_RE.match(line):
            if in_fence:
                code.append(line)
                blocks.append(("\n".join(code), True))
                code.clear()
                in_fence = False
            else:
                flush_para()
                code.append(line)
                in_fence = True
            continue
        if in_fence:
            code.append(line)
            continue
        if _PARA_SPLIT_RE.match(line):
            flush_para()
            continue
        if _MD_HEADING_LINE_RE.match(line):
            flush_para()
            blocks.append((line, False))
            continue
        para.append(line)

    if code:  # 围栏未闭合（模型输出被 max_tokens 截断），仍作为代码块保留
        blocks.append(("\n".join(code), True))
    flush_para()
    return blocks


def _page_ranges(pages: list[int]) -> str:
    """把失败页码压成紧凑区间串，便于日志阅读（1,2,3,7 -> 1-3,7）。"""
    if not pages:
        return ""
    parts: list[str] = []
    start = prev = pages[0]
    for cur in pages[1:]:
        if cur == prev + 1:
            prev = cur
            continue
        parts.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = cur
    parts.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(parts)


def _chapter_key(text: str) -> tuple[str, str] | None:
    """块若为「第N章/篇/部」样式，返回归组键 (编号, 量词)；否则 None。"""
    match = _CHAPTER_HEAD_RE.match(text.strip())
    return (match.group(1), match.group(2)) if match else None


def _running_header_keys(pages: list[list[tuple[str, bool]]]) -> set[tuple[str, str]]:
    """找出跨多页重复出现在页首的章标题 —— 那就是被 OCR 一并转录下来的纸质页眉。

    按章号而非整串文本归组：VLM 对同一页眉会给出不一致的字面（实测「第5章 二叉树」
    「第5章 树和二叉树」「第 5 章」并存），相等判定会直接失效。
    """
    counts: Counter[tuple[str, str]] = Counter()
    for items in pages:
        if items and not items[0][1]:
            key = _chapter_key(items[0][0])
            if key is not None:
                counts[key] += 1
    return {key for key, n in counts.items() if n >= _HEADER_MIN_PAGES}


def parse_md(path: str | Path) -> list[ParsedBlock]:
    """解析带页码标记的 Markdown 为 ParsedBlock 列表。

    Args:
        path: Markdown 文件路径（一般为 OCR 产物）

    Returns:
        List[ParsedBlock]，metadata 含 type/level/section_title/font_size/bold，
        page_no 取自页码标记（无标记则为 None）

    Raises:
        FileNotFoundError: 文件不存在
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Markdown 文件不存在：{file_path}")

    content = read_text_file(file_path)
    # 归一化换行：Windows 写出的产物可能是 CRLF
    content = content.replace("\r\n", "\n").replace("\r", "\n")

    # 先按页收齐块，因为页眉识别需要跨页统计（一遍读完无法得知）
    pages: list[tuple[int | None, list[tuple[str, bool]]]] = []
    failed_pages: list[int] = []
    for page_no, failed, page_text in _iter_pages(content):
        if failed:
            failed_pages.append(page_no or 0)
            continue
        items = [(text.strip(), is_code) for text, is_code in _split_blocks(page_text)]
        items = [(text, is_code) for text, is_code in items if text]
        if items:
            pages.append((page_no, items))

    header_keys = _running_header_keys([items for _, items in pages])

    blocks: list[ParsedBlock] = []
    current_section: str | None = None
    dropped_headers = 0

    for page_no, items in pages:
        for index, (para, is_code) in enumerate(items):
            if index == 0 and _chapter_key(para) in header_keys:
                dropped_headers += 1   # 页眉不是本节标题，丢弃后正文沿用上一节的标题
                continue
            is_heading, level, heading_text = (False, None, None)
            if not is_code:
                is_heading, level, heading_text = detect_heading(para)
                if is_heading and not _looks_like_heading(heading_text or ""):
                    # 句子冒充的编号标题：当正文处理，不改变 current_section
                    is_heading, level, heading_text = False, None, None
            if is_heading:
                current_section = heading_text
            blocks.append(
                ParsedBlock(
                    text=para,
                    page_no=page_no,
                    metadata={
                        "type": "heading" if is_heading else "text",
                        "level": level,
                        "section_title": current_section,
                        "font_size": None,
                        "bold": False,
                    },
                )
            )

    if dropped_headers:
        logger.info(
            "OCR 产物 %s 丢弃 %d 个跨页重复的章页眉（章号：%s）",
            file_path.name, dropped_headers,
            ", ".join(f"第{k[0]}{k[1]}" for k in sorted(header_keys)),
        )
    if failed_pages:
        logger.warning(
            "OCR 产物 %s 有 %d 页转录失败已跳过：%s",
            file_path.name, len(failed_pages), _page_ranges(sorted(failed_pages)),
        )
    if not blocks:
        logger.warning("Markdown 未解析出任何内容：%s", file_path)
    return blocks
