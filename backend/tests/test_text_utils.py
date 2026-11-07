"""ingestion/text_utils 核心单元测试（Day 35 补充）

覆盖跨 ingestion 共享的纯文本工具：
- is_cjk：汉字/CJK 标点/全角/假名 vs ASCII（实现在 app.utils.tokens，此处验证 re-export 仍可用）
- join_cjk_aware：空串退化、中英文边界是否加空格、显式 sep

token 估算的测试见 tests/test_tokens.py。
纯单元测试，无需 infra。
运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_text_utils.py -v
"""
from app.services.ingestion.text_utils import is_cjk, join_cjk_aware


def test_is_cjk():
    assert is_cjk("中")  # 汉字
    assert is_cjk("。")  # CJK 标点
    assert is_cjk("，")  # 全角逗号
    assert is_cjk("Ａ")  # 全角字母
    assert is_cjk("あ")  # 平假名
    assert is_cjk("ア")  # 片假名
    assert not is_cjk("a")
    assert not is_cjk("1")
    assert not is_cjk(" ")
    assert not is_cjk("")


def test_join_cjk_aware_empty():
    assert join_cjk_aware("", "x") == "x"
    assert join_cjk_aware("x", "") == "x"
    assert join_cjk_aware("", "") == ""


def test_join_cjk_aware_boundary():
    # 任一侧为 CJK -> 不加空格
    assert join_cjk_aware("人工", "智能") == "人工智能"
    assert join_cjk_aware("中", "abc") == "中abc"  # 左末 CJK
    assert join_cjk_aware("abc", "中") == "abc中"  # 右首 CJK
    # 两侧均为非 CJK -> 加单空格
    assert join_cjk_aware("hello", "world") == "hello world"


def test_join_cjk_aware_explicit_sep():
    assert join_cjk_aware("a", "b", sep="-") == "a-b"
    assert join_cjk_aware("中", "文", sep="\n") == "中\n文"
