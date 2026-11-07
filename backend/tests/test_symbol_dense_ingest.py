"""符号密集文本的入库回归测试（缺陷修复：两条 OCR 分隔线 chunk 被 embedding 拒 400、永久缺向量）

真实背景：《MySQL数据库技术及应用》chunk 1379（527 字符纯减号表格线）与
《web前端设计与开发》chunk 370（596 字符转义下划线串）被硅基流动 embedding 返回 400，
旧口径估为 317 / 358 token（"安全"）而直接发送，最终整条丢向量，只剩 BM25 兜底。

覆盖三层修复：
1. token 估算：符号/标点按 1 token/字符 从严计价，纯符号串不再被低估
2. 清洗：退化行（整行无任何字母/数字/汉字）在 clean_text 阶段即被剔除，不再产生这类 chunk
3. Embedding 兜底：裁切后仍被 400 拒收的单条输入用二分探测取「API 能吃下的最长前缀」，
   探测次数封顶；非 400 异常不浪费探测；批内不确定是哪条时保持原样抛出交给逐条降级
4. 建库协作：一条坏 chunk 不再拖累同批其余条目（_encode_safely + 真实 encode + 假 _embed_batch）

全程不打真实 API（假 _embed_batch 以字符数模拟 token 上限）。
运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_symbol_dense_ingest.py -v -s
"""
import pytest

from app.services.ingestion.cleaner import (
    clean_text,
    drop_degenerate_lines,
    is_degenerate_line,
)
from app.services.ingestion.chunker import chunk_blocks
from app.services.ingestion.pdf_parser import ParsedBlock
from app.services.retrieval.embedding import (
    EmbeddingInputRejected,
    EmbeddingService,
    clip_to_token_limit,
)
from app.services.retrieval.index_builder import _encode_safely
from app.utils.tokens import estimate_tokens

# 真实越线样本的字符构成（长度取自线上数据）
DASH_RUN = "-" * 527
ESCAPED_UNDERSCORE = ("_\\_" * 298)[:596]


# ---------------- 1. token 估算：符号从严 ----------------

def test_estimate_tokens_counts_symbols_conservatively():
    """纯符号串不再被 0.6 系数低估：两个真实样本的估算值都应越过发送上限。"""
    from app.services.retrieval.embedding import MAX_INPUT_TOKENS

    assert estimate_tokens(DASH_RUN) == 527, "527 个减号应估 527 token"
    assert estimate_tokens(ESCAPED_UNDERSCORE) >= 596, "转义下划线串含 \\' 反斜杠与下划线，均按符号计"
    assert estimate_tokens(DASH_RUN) > MAX_INPUT_TOKENS, "应超出发送上限从而触发裁切（旧口径估 317 放行）"


def test_estimate_tokens_keeps_normal_text_unchanged_in_shape():
    """常规中英混排仍以字母数字/空白为主，估算不应因新规则大幅膨胀。"""
    zh = "注意力机制通过查询、键、值三组向量加权求和得到输出。"
    en = "Self-attention computes weights for each token. "
    assert estimate_tokens(zh) == len(zh), "全 CJK（含中文标点）逐字 1 token，与旧口径一致"
    # 同长度下符号越多，估算越大（口径单调，不会反向变松）
    assert estimate_tokens(en) < estimate_tokens(en.replace("a", "#"))


def test_clip_resolves_symbol_run_below_limit():
    """裁切函数在新口径下能把纯符号串压到上限内。"""
    clipped = clip_to_token_limit(DASH_RUN)
    assert estimate_tokens(clipped) <= 480
    assert len(clipped) < len(DASH_RUN)


# ---------------- 2. 清洗：退化行剔除 ----------------

@pytest.mark.parametrize("bad", [DASH_RUN, ESCAPED_UNDERSCORE, "=" * 40, "+ - * _ | ~" * 3])
def test_is_degenerate_line_detects_pure_symbol_lines(bad):
    assert is_degenerate_line(bad) is True


@pytest.mark.parametrize("good", [
    "第 3 章 数据库范式",
    "| id | name |",          # 表格分隔虽含符号，但整体行含字母/数字
    "conv2 = tf.nn.relu(conv1)",
    "$$ \\sum_{i=1}^{n} \\alpha_i V_i $$",  # 公式含字母，属真实内容，不能删
    "--- 短横线（不足退化长度阈值）",
])
def test_is_degenerate_line_keeps_informative_lines(good):
    assert is_degenerate_line(good) is False, f"该行含有效内容，不应被判为退化行：{good!r}"


def test_clean_text_drops_degenerate_lines_only():
    """正文行保留、退化行删除，且不会因为删行而吞掉换行结构。"""
    text = "数据库三范式要求消除传递依赖。\n" + DASH_RUN + "\n满足 3NF 的表结构更紧凑。"
    out = clean_text(text)
    assert "三范式" in out and "3NF" in out
    assert "-" * 20 not in out, "527 个连续减号应被清除"


def test_drop_degenerate_lines_is_noop_for_plain_text():
    plain = "第一行\n第二行"
    assert drop_degenerate_lines(plain) == plain
    assert drop_degenerate_lines("") == ""


def test_chunk_blocks_yields_nothing_for_degenerate_block_only():
    """退化内容经清洗后为空块，切分结果为空列表（不产生无向量的孤儿 chunk）。"""
    blocks = [ParsedBlock(text=DASH_RUN, page_no=3, metadata={})]
    # chunk_blocks 之前必须先过 clean_blocks（run_chunking 的顺序），此处按同一顺序复现
    from app.services.ingestion.cleaner import clean_blocks

    cleaned = clean_blocks(blocks)
    assert chunk_blocks(cleaned, document_id=1, kb_id=1) == [], "纯符号块不应产生任何 chunk"


# ---------------- 3. Embedding 二分探测 ----------------

class _LenCapped(EmbeddingService):
    """假服务：超过 limit 字符的输入按 API 行为拒 400，其余返回以长度为向量的假结果。

    attempts 记录「调用次数与每次条数」，sizes 记录「送出去的每条文本长度」，
    两者分开才能既断言探测封顶、又断言批量失败不多发调用。
    """

    def __init__(self, limit: int):
        super().__init__(api_key="sk-fake", base_url="http://fake", model="fake", dim=4)
        self.limit = limit
        self.attempts: list[int] = []
        self.sizes: list[int] = []

    def _embed_batch(self, texts):
        self.attempts.append(len(texts))
        self.sizes.extend(len(t) for t in texts)
        if any(len(t) > self.limit for t in texts):
            raise EmbeddingInputRejected("Error code: 400 - The parameter is invalid")
        return [[float(len(t)), 0.0, 0.0, 0.0] for t in texts]


def test_probe_finds_longest_encodable_prefix():
    """单条被拒后应二分定位可编码最长前缀，而不是整条失败。"""
    svc = _LenCapped(limit=300)
    text = "字" * 400
    vec = svc.encode([text])[0]
    assert vec[0] == 300, f"应取到最长可编码前缀 300 字符，实际 {vec[0]}"
    assert len(svc.attempts) <= 10, "探测次数必须封顶，不能无限重试"
    assert svc.attempts[1:] and all(n == 1 for n in svc.attempts[1:]), "探测每次都只发单条"


def test_probe_gives_up_when_nothing_encodable():
    """全长度都被拒（例如服务对任何输入都 400）时抛原始异常，交由上层跳过。"""
    svc = _LenCapped(limit=0)
    with pytest.raises(EmbeddingInputRejected):
        svc.encode(["x" * 400])
    # 1 次正式调用 + 最多 10 次探测
    assert len(svc.attempts) <= 11, "失败路径同样受 max_probes 约束"


def test_probe_not_used_for_multi_item_batch():
    """一批多条时无法定位是哪条越线，原样抛出交给调用方逐条降级。"""
    svc = _LenCapped(limit=300)
    with pytest.raises(EmbeddingInputRejected):
        svc.encode(["x" * 400, "y" * 10, "z" * 20])
    assert svc.attempts == [3], "批量失败不应立刻发起前缀探测"


def test_non_rejection_error_is_not_probed():
    """网络/鉴权类失败（非 400 分型）不做探测，直接冒落。"""
    class _Boom(_LenCapped):
        def _embed_batch(self, texts):
            self.attempts.append(len(texts))
            self.sizes.extend(len(t) for t in texts)
            from app.services.retrieval.embedding import EmbeddingError
            raise EmbeddingError("connection reset")

    svc = _Boom(limit=300)
    with pytest.raises(Exception) as exc:
        svc.encode(["x" * 50])
    assert "connection reset" in str(exc.value)
    assert svc.attempts == [1], "非拒收异常只应尝试一次"


def test_short_input_never_enters_probe():
    """正常长度输入一次成功，不为探测多花调用。"""
    svc = _LenCapped(limit=300)
    vec = svc.encode_one("短文本")
    assert vec[0] == len("短文本")
    assert svc.attempts == [1]


# ---------------- 4. 与建库降级链路协作 ----------------

def test_encode_safely_recovers_all_chunks_via_probe():
    """真实 encode + 假 _embed_batch：坏 chunk 由探测救回，同批其余条目不受影响。

    旧行为下这一批会整批失败并逐条重试，超限那条最终返回 None（即线上缺失的 2 条向量）。
    """
    svc = _LenCapped(limit=300)
    svc.max_batch = 32
    texts = ["正常片段" * 10] * 40
    texts[7] = "字" * 600  # 超限的坏 chunk（首批内）
    vectors = _encode_safely(svc, texts)
    assert all(v is not None for v in vectors), "探测兜底后不应再有缺向量的 chunk"
    assert vectors[7][0] == 300, "坏 chunk 取可编码前缀，语义召回不再整条丢失"
    assert vectors[0][0] == len(texts[0]), "其余 chunk 仍按全文编码"
