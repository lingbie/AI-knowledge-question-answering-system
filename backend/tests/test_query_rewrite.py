"""Query 改写（加分项 3）单元测试

覆盖：开关与输入护栏透传、成功改写与输出清洗、LLM 异常/无效输出回退原始 query。
mock LLMService，不依赖外部 API/DB。

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_query_rewrite.py -v
"""
import pytest

from app.core.config import settings
from app.services.llm.siliconflow_service import LLMError, LLMResponse
from app.services.retrieval.query_rewriter import contextualize_query, rewrite_query


class MockLLM:
    """mock LLMService.chat：按预设返回内容或抛异常。"""

    def __init__(self, content: str | None = None, error: bool = False):
        self.content = content
        self.error = error
        self.calls: list[dict] = []

    def chat(self, messages, *, system=None, model=None, max_tokens=None, temperature=None):
        self.calls.append({"messages": messages, "system": system,
                           "max_tokens": max_tokens, "temperature": temperature})
        if self.error:
            raise LLMError("mock 网络异常")
        return LLMResponse(
            content=self.content or "", model="mock", prompt_tokens=10,
            completion_tokens=10, total_tokens=20, latency_ms=5.0, finish_reason="stop",
        )


def test_disabled_passthrough():
    """开关关闭：不调 LLM，原样返回。"""
    llm = MockLLM()
    q, ms = rewrite_query("  attention 是什么  ", llm=llm, enabled=False)
    assert q == "attention 是什么"  # 仅 strip
    assert ms == 0.0
    assert llm.calls == []


def test_empty_and_overlong_input_passthrough():
    """空 query / 超长 query：跳过改写（超长视为已精确，改写收益低）。"""
    llm = MockLLM("改写结果")
    q, ms = rewrite_query("", llm=llm, enabled=True)
    assert q == "" and ms == 0.0
    long_q = "长" * 201
    q2, _ = rewrite_query(long_q, llm=llm, enabled=True)
    assert q2 == long_q
    assert llm.calls == []


def test_rewrite_success():
    """成功改写：返回清洗后的改写 query，Prompt/温度/长度约束正确传入。"""
    llm = MockLLM('  "Self-Attention 的计算复杂度与序列长度的关系"\n')
    q, ms = rewrite_query("self-attention 的复杂度跟句子长度有啥关系呀", llm=llm, enabled=True)
    assert q == "Self-Attention 的计算复杂度与序列长度的关系"
    assert ms > 0
    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call["messages"] == "self-attention 的复杂度跟句子长度有啥关系呀"
    assert call["system"] and "检索查询改写器" in call["system"]
    assert call["temperature"] == settings.QUERY_REWRITE_TEMPERATURE
    assert call["max_tokens"] == settings.QUERY_REWRITE_MAX_TOKENS


def test_prefix_and_multiline_cleaned():
    """输出清洗：取首行、去'改写：'类前缀与包裹引号。"""
    llm = MockLLM("改写：Transformer 中多头注意力的作用\n第二行解释不应出现")
    q, _ = rewrite_query("多头注意力干嘛用的", llm=llm, enabled=True)
    assert q == "Transformer 中多头注意力的作用"


def test_llm_error_fallback():
    """LLM 异常：回退原始 query，链路不中断。"""
    llm = MockLLM(error=True)
    original = "英语怎么读 attention"
    q, ms = rewrite_query(original, llm=llm, enabled=True)
    assert q == original
    assert ms >= 0


def test_invalid_output_fallback():
    """空输出 / 超长输出（跑偏）：回退原始 query（rewrite_query 内部会先 strip）。"""
    original = "rnn 和 lstm 区别"
    llm_empty = MockLLM("   ")
    q, _ = rewrite_query(original, llm=llm_empty, enabled=True)
    assert q == original

    llm_long = MockLLM("冗" * 121)
    q2, _ = rewrite_query(original, llm=llm_long, enabled=True)
    assert q2 == original


def test_unchanged_output_returns_original():
    """改写结果与原 query 一致：直接返回原 query。"""
    llm = MockLLM("Self-Attention 是什么")
    q, _ = rewrite_query("Self-Attention 是什么", llm=llm, enabled=True)
    assert q == "Self-Attention 是什么"


def test_default_follows_settings(monkeypatch):
    """enabled=None 时跟随 settings.QUERY_REWRITE_ENABLED 开关。"""
    monkeypatch.setattr(settings, "QUERY_REWRITE_ENABLED", False)
    llm = MockLLM("任意")
    q, _ = rewrite_query("什么是 RRF", llm=llm, enabled=None)
    assert q == "什么是 RRF"
    assert llm.calls == []

    monkeypatch.setattr(settings, "QUERY_REWRITE_ENABLED", True)
    q2, _ = rewrite_query("什么是 RRF", llm=MockLLM("RRF 倒数排名融合的原理"), enabled=None)
    assert q2 == "RRF 倒数排名融合的原理"


# ---------------- 多轮追问改写（contextualize_query）----------------

HISTORY = [
    {"role": "user", "content": "Transformer 的自注意力机制是什么"},
    {"role": "assistant", "content": "自注意力用 QKV 加权求和……"},
]


def test_contextualize_no_history_passthrough():
    """首问无历史：不改写、不调 LLM、零额外延迟。"""
    llm = MockLLM("不应被调用")
    q, ms = contextualize_query(" 什么是自注意力 ", [], llm=llm)
    assert q == "什么是自注意力" and ms == 0.0
    assert llm.calls == []


def test_contextualize_resolves_reference():
    """追问改写：Prompt 带上历史与本轮问题，输出独立检索查询。"""
    llm = MockLLM("自注意力机制的计算复杂度")
    q, ms = contextualize_query("它的计算复杂度是多少", HISTORY, llm=llm)
    assert q == "自注意力机制的计算复杂度"
    assert ms > 0
    call = llm.calls[0]
    assert "Transformer 的自注意力机制是什么" in call["messages"]
    assert "它的计算复杂度是多少" in call["messages"]
    assert "改写器" in call["system"]


def test_contextualize_error_and_empty_fallback():
    """LLM 异常 / 空输出：回退原始 query，链路不中断。"""
    original = "那它有什么缺点"
    q, ms = contextualize_query(original, HISTORY, llm=MockLLM(error=True))
    assert q == original and ms >= 0
    q2, _ = contextualize_query(original, HISTORY, llm=MockLLM("   "))
    assert q2 == original
