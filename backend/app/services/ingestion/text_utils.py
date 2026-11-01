"""文本处理工具（跨 ingestion 模块共享）

提供：
- is_cjk：CJK 字符判定（中日韩表意文字、中文标点、全角符号、假名）
- count_tokens：无本地分词器下的近似 token 计数，用于 Chunk 尺寸控制
- join_cjk_aware：按中英文边界拼接文本片段（中文不加空格，英文加单空格）

token 计数策略（近似，够用于切分尺寸控制）：
- 每个 CJK 字符计 1 token
- 连续非 CJK 非空白字符按 ~4 字符/token 折算（向上取整）
该策略对中英混排的课程资料是合理估计；后续若接入真实分词器可替换此实现。
"""
from __future__ import annotations

from math import ceil

# 非 CJK 文本的字符/token 折算比例（类 GPT 分词器约 4 字符 = 1 token）
_LATIN_CHARS_PER_TOKEN = 4


def is_cjk(ch: str) -> bool:
    """判断单个字符是否为 CJK（含中文标点、全角符号、日文假名）。"""
    if not ch:
        return False
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF      # CJK 统一表意文字
        or 0x3400 <= code <= 0x4DBF   # 扩展 A
        or 0x3000 <= code <= 0x303F   # CJK 标点
        or 0xFF00 <= code <= 0xFFEF   # 全角字符
        or 0x3040 <= code <= 0x30FF   # 日文假名
    )


def count_tokens(text: str) -> int:
    """近似统计文本 token 数。"""
    if not text:
        return 0
    tokens = 0
    latin_run = 0
    for ch in text:
        if is_cjk(ch):
            if latin_run:
                tokens += ceil(latin_run / _LATIN_CHARS_PER_TOKEN)
                latin_run = 0
            tokens += 1
        elif ch.isspace():
            if latin_run:
                tokens += ceil(latin_run / _LATIN_CHARS_PER_TOKEN)
                latin_run = 0
        else:
            latin_run += 1
    if latin_run:
        tokens += ceil(latin_run / _LATIN_CHARS_PER_TOKEN)
    return tokens


def join_cjk_aware(left: str, right: str, sep: str | None = None) -> str:
    """拼接两段文本。

    sep 为 None 时按中英文边界自动决定分隔符：任一侧为 CJK 则不加空格，
    否则加单个空格；显式传入 sep 时按其拼接。
    """
    if not left:
        return right
    if not right:
        return left
    if sep is None:
        sep = "" if (is_cjk(left[-1]) or is_cjk(right[0])) else " "
    return f"{left}{sep}{right}"
