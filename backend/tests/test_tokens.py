"""app.utils.tokens 估算器单元测试

覆盖策略：
- 空串归零，空白按非 CJK 计入
- CJK 1 token/字（含兼容汉字、全角标点）
- 其余字符统一按 0.6 token/字符，全文累加后向上取整

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_tokens.py -v
"""
from app.utils.tokens import estimate_tokens, is_cjk


def test_empty_and_whitespace():
    assert estimate_tokens("") == 0
    # 空格不是 CJK，3 * 0.6 = 1.8 -> ceil 2
    assert estimate_tokens("   ") == 2


def test_pure_cjk():
    assert estimate_tokens("中") == 1
    assert estimate_tokens("中文测试") == 4
    # CJK 标点、全角字母、假名都算 CJK
    assert estimate_tokens("。") == 1
    assert estimate_tokens("Ａ") == 1
    assert estimate_tokens("あ") == 1


def test_pure_latin():
    # 4 字符 * 0.6 = 2.4 -> ceil = 3
    assert estimate_tokens("abcd") == 3
    # 8 字符 * 0.6 = 4.8 -> ceil = 5
    assert estimate_tokens("abcdefgh") == 5
    # 2 * 0.6 = 1.2 -> ceil = 2
    assert estimate_tokens("hi") == 2


def test_mixed():
    # 中(1) + 文(1) + abcd(3) = 1+1+ceil(4*0.6)=2+3=5
    assert estimate_tokens("中文abcd") == 5


def test_is_cjk_coverage():
    assert is_cjk("中")       # 基本区
    assert is_cjk("㐀")       # 扩展 A（0x3400）
    assert is_cjk("豈")       # 兼容汉字（0xF900 区）
    assert is_cjk("。")       # CJK 标点（0x3002）
    assert is_cjk("Ａ")       # 全角（0xFF21）
    assert is_cjk("あ")       # 平假名
    assert not is_cjk("a")
    assert not is_cjk("1")
    assert not is_cjk(" ")
    assert not is_cjk("")
