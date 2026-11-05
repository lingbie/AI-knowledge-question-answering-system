"""ingestion/text_utils 核心单元测试（Day 35 补充）

覆盖跨 ingestion 共享的纯文本工具：
- is_cjk：汉字/CJK 标点/全角/假名 vs ASCII
- count_tokens：空/纯中文/拉丁折算/中英混排/空白切分 run
- join_cjk_aware：空串退化、中英文边界是否加空格、显式 sep

纯单元测试，无需 infra。
运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_text_utils.py -v
"""
from app.services.ingestion.text_utils import count_tokens, is_cjk, join_cjk_aware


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


def test_count_tokens_empty_and_cjk():
    assert count_tokens("") == 0
    assert count_tokens("人工智能") == 4  # 每个 CJK 计 1


def test_count_tokens_latin_rounding():
    assert count_tokens("abcd") == 1  # ceil(4/4)
    assert count_tokens("abcde") == 2  # ceil(5/4)
    assert count_tokens("abcdefgh") == 2  # ceil(8/4)
    assert count_tokens("hi") == 1  # ceil(2/4)


def test_count_tokens_mixed():
    # 中(1) 文(1) + "abcd"(1) = 3
    assert count_tokens("中文abcd") == 3


def test_count_tokens_whitespace_splits_runs():
    # 两个被空格分隔的 "abc"：各 ceil(3/4)=1 -> 2
    assert count_tokens("abc abc") == 2
    # 连续无空格 "abcabc"：ceil(6/4)=2
    assert count_tokens("abcabc") == 2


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
