"""Token 估算：切分与 Embedding 发送共用的唯一口径

为什么必须只有一套：
- 切分器按 token 预算决定「一个 chunk 装多少字」，Embedding 模型按自己的 BPE 分词决定
  「一条输入能吃多少 token」（bge-large-zh-v1.5 上限 512）
- 两处各写一套估算时实测会脱节：《推荐系统》OCR 产物 540 个 chunk 里有 112 个（20.7%）
  超出模型上限，只能在发送前截断，尾部文字进不了向量（BM25 仍在，语义召回静默丢失）
- 统一口径后超长内容会被切分成更小的 chunk，而不是被截断，信息不丢

估算规则（从严，宁小勿大）：
- CJK 字符按 1 token/字 计（bge 中文词表基本单字成词）
- 拉丁字母 / 数字 / 空白按 0.6 token/字符 计。教材 OCR 产物里的公式（LaTeX）、代码、英文串排版不规则，
  实测真实分词落在 0.5~1 token/字符之间；正常英文散文约 0.25，但宁可切细——
  多一刀只是多一次 Embedding 调用，截断则是永久丢内容
- 标点与符号（既非字母数字也非空白）按 1 token/字符 计：BPE 对不常见的符号会退化成
  字节级 token，一串符号的实际开销远高于 0.6。两个真实越线样本印证了这一点：
  《MySQL》chunk 1379（527 字符纯减号表格线）与《web前端》chunk 370（596 字符转义下划线），
  旧口径分别估为 317 / 358 token，因低于上限而直接发送，被 API 拒 400
"""
from __future__ import annotations

from math import ceil

# 非 CJK 的字母 / 数字 / 空白的保守 token 系数（见模块 docstring 的实测依据）
_NON_CJK_TOKEN_FACTOR = 0.6
# 非 CJK 的标点 / 符号系数：字节级分词使每个符号至少占一个 token
_SYMBOL_TOKEN_FACTOR = 1.0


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
    """估算文本送入 Embedding / LLM API 后的 token 数（向上取整）。

    三段计价：CJK 逐字 1 token，拉丁字母/数字/空白 ×0.6，符号/标点 ×1。
    切分器与 Embedding 发送均读此函数，修改会同时改变两边行为（口径必须唯一）。
    """
    if not text:
        return 0
    cjk = 0
    symbol = 0
    for ch in text:
        if is_cjk(ch):
            cjk += 1
        elif ch.isalnum() or ch.isspace():
            continue
        else:
            symbol += 1
    other = len(text) - cjk - symbol
    return ceil(cjk + symbol * _SYMBOL_TOKEN_FACTOR + other * _NON_CJK_TOKEN_FACTOR)
