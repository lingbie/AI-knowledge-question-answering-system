"""OCR 产物（Markdown + 页码标记）解析器单元测试

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_md_parser.py -v
"""
from pathlib import Path

import pytest

from app.services.ingestion.chunker import _parse_by_type, chunk_blocks
from app.services.ingestion.cleaner import clean_blocks
from app.services.ingestion.md_parser import parse_md
from app.services.ingestion.vlm_ocr import PAGE_MARKER_RE, format_page_marker

SAMPLE = """<!-- PAGE:13 -->

# 第 4 章 查询与索引

顺序文件的查找从表头开始逐个比较，时间开销为 O(n)。

## 4.1 顺序表

顺序表的随机存取特性使得按位号访问的时间复杂度为 O(1)。

<!-- PAGE:14 -->

链表插入时需要先修改新结点的指针域，再修改前驱结点的 next。

```c
#include <stdio.h>

typedef struct LNode {
    int data;
    struct LNode *next;
} LNode;
```

<!-- PAGE:15 FAILED -->

<!-- PAGE:16 -->

### 4.2.1 有序表的查找

折半查找每比较一次就排除一半的元素。
"""


# 同一页眉被 VLM 认成三种字面（实测数据 p100-120），必须靠章号而不是文本相等来归组
RUNNING_HEADER_MD = """<!-- PAGE:101 -->

# 第5章 二叉树

## 5.1 二叉树的定义

二叉树的每个结点至多有两棵子树，不存在分支度大于 2 的结点。

<!-- PAGE:102 -->

# 第5章 树和二叉树

度为 0 的结点称为叶结点，也称叶子。

<!-- PAGE:103 -->

# 第 5 章 二叉树

先序遍历的访问顺序是根、左、右。

<!-- PAGE:104 -->

# 第 6 章 图

## 6.1 图的定义

图由顶点集与边集构成，记为 G=(V, E)。
"""

# 直接摘自《MySQL数据库技术及应用》OCR 产物的习题页（实测 79/502 可疑标题的来源）
EXERCISE_MD = r"""<!-- PAGE:210 -->

## 实验与习题

1. 事务的 ACID 特性包括原子性、隔离性、\_\_\_\_\_\_\_\_、持久性。

2. 下载 MySQL 安装包，并在自己的笔记本电脑上安装 MySQL 服务器。

# 1. 使用图书情况表的数据创建视图 v_图书情况_T，显示 T 类图书的信息。

<!-- PAGE:211 -->

## 9.3 事务管理

事务是数据库中不可分割的最小逻辑单位。
"""


@pytest.fixture()
def running_header_md(tmp_path: Path) -> Path:
    p = tmp_path / "header.md"
    p.write_text(RUNNING_HEADER_MD, encoding="utf-8")
    return p


@pytest.fixture()
def sample_md(tmp_path: Path) -> Path:
    p = tmp_path / "sample.md"
    p.write_text(SAMPLE, encoding="utf-8")
    return p


def _find(blocks, needle):
    for b in blocks:
        if needle in b.text:
            return b
    return None


def test_page_marker_restores_page_no(sample_md):
    """页码标记必须还原成 page_no —— 引用卡片的「p13」依赖这一点。"""
    blocks = parse_md(sample_md)
    assert _find(blocks, "顺序文件的查找从表头开始").page_no == 13
    assert _find(blocks, "链表插入时需要先修改").page_no == 14
    assert _find(blocks, "折半查找每比较一次").page_no == 16


def test_heading_level_and_section_propagation(sample_md):
    blocks = parse_md(sample_md)
    ch = _find(blocks, "第 4 章 查询与索引")
    sub = _find(blocks, "4.2.1 有序表的查找")
    assert ch.metadata == {
        "type": "heading", "level": 1, "section_title": "第 4 章 查询与索引",
        "font_size": None, "bold": False,
    }
    assert sub.metadata["level"] == 3
    body = _find(blocks, "顺序表的随机存取特性")
    assert body.metadata["section_title"] == "4.1 顺序表"


def test_failed_page_is_skipped(sample_md):
    """FAILED 占位页不能产出任何块（否则会出现引用到空白页的假证据）。"""
    blocks = parse_md(sample_md)
    assert not [b for b in blocks if b.page_no == 15]
    # 13/14/16 三页共 1 章标题 + 1 节标题 + 3 正文 + 1 小节标题 + 1 正文 + 1 代码块
    assert len(blocks) == 8


def test_code_fence_not_treated_as_heading(sample_md):
    """C 预处理指令 `#include` 开头像 Markdown 标题，围栏内必须整块豁免。"""
    blocks = parse_md(sample_md)
    code = _find(blocks, "typedef struct LNode")
    assert code is not None
    assert code.metadata["type"] == "text"
    assert "#include <stdio.h>" in code.text, "围栏内容应整体保留为一个块"
    assert len(code.text.split("\n")) == 8, "围栏内的空行不应把代码块分成两段"


def test_running_chapter_header_dropped(running_header_md):
    """跨 ≥3 页页首重复的「第N章」是纸质页眉，不能污染 section_title。"""
    blocks = parse_md(running_header_md)
    assert not [b for b in blocks if b.metadata["type"] == "heading" and "第5章" in b.text.replace(" ", "")], \
        "页眉不该作为标题块进入检索结果"
    for page_no in (101, 102, 103):
        body = [b for b in blocks if b.page_no == page_no and b.metadata["type"] == "text"]
        assert body and all(b.metadata["section_title"] == "5.1 二叉树的定义" for b in body), \
            f"p{page_no} 正文应沿用上一节标题，而不是页眉"


def test_legit_chapter_opener_kept(running_header_md):
    """只在 1 页页首出现的「第 6 章 图」是真章标题，必须保留。"""
    blocks = parse_md(running_header_md)
    opener = _find(blocks, "第 6 章 图")
    assert opener is not None and opener.metadata["type"] == "heading"
    assert opener.page_no == 104
    assert _find(blocks, "图由顶点集与边集构成").metadata["section_title"] == "6.1 图的定义"


def test_dropped_header_leaves_no_text_trace(running_header_md):
    """页眉连同其文本一起丢弃，避免作为正文被 BM25 命中后出现在引用里。"""
    blocks = parse_md(running_header_md)
    assert not [b for b in blocks if "树和二叉树" in b.text]


def test_exercise_list_item_is_not_a_heading(tmp_path):
    """习题/实验步骤的「1. ……。」不是章节名，不能当标题污染 section_title。

    样本文本直接抄自《MySQL数据库技术及应用》OCR 产物（质量闸门报 79/502 = 16% 可疑标题），
    这类行会命中 txt_parser 的「数字编号」规则而被误判为一级章节。
    """
    p = tmp_path / "exercise.md"
    p.write_text(EXERCISE_MD, encoding="utf-8")
    blocks = parse_md(p)

    for needle in ("ACID", "下载 MySQL 安装包", "创建视图"):
        hit = _find(blocks, needle)
        assert hit is not None, f"样本内容不得丢失：{needle}"
        assert hit.metadata["type"] == "text", f"「{needle}」是句子，不应被当作标题"
        assert hit.metadata["section_title"] == "实验与习题", "应沿用上一真小节标题"
    assert [b.metadata["type"] for b in blocks].count("heading") == 2, "只剩两个真标题"


def test_short_real_heading_survives_demotion(tmp_path):
    """降级规则不能误伤真标题：短编号小节名仍须作为标题并带后续正文。"""
    p = tmp_path / "exercise.md"
    p.write_text(EXERCISE_MD, encoding="utf-8")
    blocks = parse_md(p)
    assert _find(blocks, "9.3 事务管理").metadata["type"] == "heading"
    assert _find(blocks, "不可分割的最小逻辑单位").metadata["section_title"] == "9.3 事务管理"


def test_no_heading_becomes_section_of_previous(sample_md):
    """小节标题之前的正文沿用上一节标题，不产生 None 空洞。"""
    blocks = parse_md(sample_md)
    assert _find(blocks, "顺序文件的查找从表头开始").metadata["section_title"] == "第 4 章 查询与索引"


def test_heading_without_blank_line(tmp_path):
    """模型偶尔不把标题空成一段，标题行仍须单独成块。"""
    p = tmp_path / "tight.md"
    p.write_text(
        "<!-- PAGE:7 -->\n\n## 3.4 假设空间\n此处给出假设空间的定义与两个假设。\n",
        encoding="utf-8",
    )
    blocks = parse_md(p)
    assert len(blocks) == 2
    assert blocks[0].metadata["type"] == "heading" and blocks[0].page_no == 7
    assert blocks[1].metadata["section_title"] == "3.4 假设空间"


def test_plain_markdown_without_markers(tmp_path):
    """无页码标记的普通 Markdown 退化为 txt_parser 行为（page_no=None）。"""
    p = tmp_path / "plain.md"
    p.write_text("# 标题\n\n正文一段。\n", encoding="utf-8")
    blocks = parse_md(p)
    assert [b.page_no for b in blocks] == [None, None]
    assert blocks[0].metadata["type"] == "heading"


def test_preamble_before_first_marker(tmp_path):
    """首个标记前的书名/前言归入 page_no=None，不丢内容也不串页。"""
    p = tmp_path / "pre.md"
    p.write_text("本书配套课件见出版社网站。\n\n<!-- PAGE:2 -->\n\n第二章正文。\n", encoding="utf-8")
    blocks = parse_md(p)
    assert blocks[0].page_no is None
    assert blocks[1].page_no == 2


def test_unclosed_fence_is_kept(tmp_path):
    """单页输出被 max_tokens 截断时围栏未闭合，内容仍应保留而不是丢失。"""
    p = tmp_path / "cut.md"
    p.write_text("<!-- PAGE:9 -->\n\n算法如下：\n\n```python\nfor i in range(n):\n    s += a[i]\n", encoding="utf-8")
    blocks = parse_md(p)
    assert any("for i in range(n):" in b.text for b in blocks)


def test_marker_contract_with_vlm_ocr():
    """写入端与读取端共用一套格式：format_page_marker 的产物必须能被 PAGE_MARKER_RE 解析。"""
    ok = PAGE_MARKER_RE.match(format_page_marker(123))
    assert ok and ok.group(1) == "123" and ok.group(2) is None
    bad = PAGE_MARKER_RE.match(format_page_marker(123, failed=True))
    assert bad and bad.group(1) == "123" and bad.group(2) == "FAILED"


def test_nonexistent_file_raises():
    with pytest.raises(FileNotFoundError):
        parse_md("no/such/file.md")


def test_empty_file_returns_empty(tmp_path):
    p = tmp_path / "empty.md"
    p.write_text("   \n\n  \n", encoding="utf-8")
    assert parse_md(p) == []


def test_parse_by_type_dispatches_md(sample_md):
    """上传 .md 后 chunker 必须走 md_parser（否则报「不支持的文件类型」）。"""
    blocks = _parse_by_type("md", sample_md)
    assert blocks and all(b.page_no is not None for b in blocks)
    with pytest.raises(ValueError):
        _parse_by_type("docx", sample_md)


def test_chunks_carry_real_page_and_title(sample_md):
    """端到端：解析 -> 清洗 -> 切分后，chunk 仍带真实页码与正确小节标题。"""
    chunks = chunk_blocks(clean_blocks(parse_md(sample_md)), document_id=1, kb_id=2, chunk_size=120, overlap=20)
    assert chunks
    assert all(c.page_no in {13, 14, 16} for c in chunks)
    assert all(c.section_title for c in chunks), "OCR 产物的每个 chunk 都应有小节标题"
    titles = {c.section_title for c in chunks}
    assert "第 4 章 查询与索引" in titles and "4.1 顺序表" in titles
    assert not any("第 4 章" in c.section_title and c.page_no == 16 for c in chunks)
