"""文本处理工具（跨 ingestion 模块共享）

提供：
- is_cjk：CJK 字符判定（中日韩表意文字、中文标点、全角符号、假名）
- join_cjk_aware：按中英文边界拼接文本片段（中文不加空格，英文加单空格）

token 估算已下沉到 app.utils.tokens（切分与 Embedding 发送共用同一口径），
本模块沿用 re-export is_cjk，使旧的 `from ...text_utils import is_cjk` 继续可用。
"""
from __future__ import annotations

from app.utils.tokens import is_cjk

__all__ = ["is_cjk", "join_cjk_aware"]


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
