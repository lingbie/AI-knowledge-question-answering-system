"""Token 估算：切分与 Embedding 发送共用的唯一口径

为什么必须只有一套：
- 切分器按 token 预算决定「一个 chunk 装多少字」，Embedding 模型按自己的 BPE 分词决定
  「一条输入能吃多少 token」（bge-large-zh-v1.5 上限 512）
- 两处各写一套估算时实测会脱节：《推荐系统》OCR 产物 540 个 chunk 里有 112 个（20.7%）
  超出模型上限，只能在发送前截断，尾部文字进不了向量（BM25 仍在，语义召回静默丢失）
- 统一口径后超长内容会被切分成更小的 chunk，而不是被截断，信息不丢

估算规则（从严，宁小勿大）：
- CJK 字符按 1 token/字 计（bge 中文词表基本单字成词）
- 其余字符按 0.6 token/字符 计。教材 OCR 产物里的公式（LaTeX）、代码、英文串排版不规则，
  实测真实分词落在 0.5~1 token/字符之间；正常英文散文约 0.25，但宁可切细——
  多一刀只是多一次 Embedding 调用，截断则是永久丢内容
"""
from __future__ import annotations

from math import ceil

# 非 CJK 字符的保守 token 系数（见模块 docstring 的实测依据）
_NON_CJK_TOKEN_FACTOR = 0.6


def is_cjk(ch: str) -> bool:
    """判断单个字符是否为 CJK（含中文标点、全角符号、日文假名）。"""
    if not ch:
        return False
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF      # CJK 统一表意文字
        or 0x3400 <= code <= 0x4DBF   # 扩展 A
        or 0xF900 <= code <= 0xFAFF   # 兼容汉字
        or 0x3000 <= code <= 0x303F   # CJK 标点
        or 0xFF00 <= code <= 0xFFEF   # 全角字符
        or 0x3040 <= code <= 0x30FF   # 日文假名
    )


def estimate_tokens(text: str) -> int:
    """估算文本送入 Embedding / LLM API 后的 token 数（向上取整）。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if is_cjk(ch))
    return ceil(cjk + (len(text) - cjk) * _NON_CJK_TOKEN_FACTOR)
