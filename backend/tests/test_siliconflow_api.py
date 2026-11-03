"""Day 26 硅基流动 LLM API（DeepSeek-V3）集成测试

分两类：
1. 单元测试（mock openai 客户端，无需 Key/网络）：client 鉴权校验、消息规范化、
   普通调用返回内容与 Token 计数、异常转换、空消息、流式增量拼接
2. 连通性测试（需有效 SILICONFLOW_API_KEY，否则 skip）：真实调 deepseek-ai/DeepSeek-V3，
   覆盖计划要求的 6 项——API Key 认证、流式输出、中文质量、长文本、异常处理、延迟基线

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_siliconflow_api.py -v
"""
import json
import time

import pytest

from app.core.config import PROJECT_ROOT, settings
from app.services.llm.siliconflow_service import LLMError, LLMResponse, LLMService


def _has_key() -> bool:
    k = settings.SILICONFLOW_API_KEY
    return bool(k) and not k.startswith("sk-xxxx")


requires_api = pytest.mark.skipif(not _has_key(), reason="需有效 SILICONFLOW_API_KEY")


# ---------------- mock 基础设施（伪造 openai chat.completions 响应，绕过网络） ----------------

class _FakeUsage:
    def __init__(self, p, c, t):
        self.prompt_tokens = p
        self.completion_tokens = c
        self.total_tokens = t


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content, finish_reason="stop"):
        self.message = _FakeMessage(content)
        self.finish_reason = finish_reason


class _FakeChatResp:
    """伪造非流式 chat.completions.create 返回对象。"""

    def __init__(self, content, usage=(12, 34, 46), model="deepseek-ai/DeepSeek-V3",
                 finish_reason="stop"):
        self.choices = [_FakeChoice(content, finish_reason)]
        self.usage = _FakeUsage(*usage)
        self.model = model


class _FakeDelta:
    def __init__(self, content):
        self.content = content


class _FakeStreamChoice:
    def __init__(self, content):
        self.delta = _FakeDelta(content)


class _FakeChunk:
    """伪造流式 chunk：content 非空则带一个 choice；末个 chunk 只带 usage（choices 为空）。"""

    def __init__(self, content=None, usage=None):
        self.choices = [_FakeStreamChoice(content)] if content is not None else []
        self.usage = _FakeUsage(*usage) if usage else None


class _FakeCompletions:
    def __init__(self, resp=None, exc=None, chunks=None):
        self.resp = resp
        self.exc = exc
        self.chunks = chunks or []
        self.calls: list = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc is not None:
            raise self.exc
        if kwargs.get("stream"):
            return iter(self.chunks)
        return self.resp


class _FakeChat:
    def __init__(self, completions):
        self.completions = completions


class _FakeClient:
    def __init__(self, completions):
        self.chat = _FakeChat(completions)


def _service_with_fake(completions, **kw) -> tuple[LLMService, _FakeCompletions]:
    svc = LLMService(api_key="sk-test", **kw)
    svc._client = _FakeClient(completions)  # 注入 fake，client property 直接返回它
    return svc, completions


# ---------------- 1. 单元测试（mock，无需 Key） ----------------

def test_missing_api_key_raises():
    """未配置 / 占位符 Key：访问 client 抛 LLMError（不触网）。"""
    with pytest.raises(LLMError):
        _ = LLMService(api_key="").client
    with pytest.raises(LLMError):
        _ = LLMService(api_key="sk-xxxx-placeholder").client


def test_build_messages_from_str():
    """str 入参规范化为单条 user 消息。"""
    msgs = LLMService._build_messages("你好")
    assert msgs == [{"role": "user", "content": "你好"}]


def test_build_messages_prepends_system():
    """system 非空时前置一条 system 消息。"""
    msgs = LLMService._build_messages("问题", system="你是助手")
    assert msgs[0] == {"role": "system", "content": "你是助手"}
    assert msgs[1] == {"role": "user", "content": "问题"}


def test_build_messages_passthrough_and_no_duplicate_system():
    """已是 system 开头则不重复前置；列表拷贝不改原对象。"""
    original = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    msgs = LLMService._build_messages(original, system="另一个")
    assert len(msgs) == 2 and msgs[0]["content"] == "s"  # 未重复前置
    assert msgs is not original  # 拷贝


def test_chat_returns_content_and_tokens():
    """普通调用：解析 content + Token 用量 + finish_reason + 请求参数正确。"""
    svc, fake = _service_with_fake(_FakeCompletions(resp=_FakeChatResp("这是答案", usage=(10, 20, 30))))
    resp = svc.chat("问题", system="sys", max_tokens=100, temperature=0.5)
    assert isinstance(resp, LLMResponse)
    assert resp.content == "这是答案"
    assert (resp.prompt_tokens, resp.completion_tokens, resp.total_tokens) == (10, 20, 30)
    assert resp.finish_reason == "stop"
    assert resp.latency_ms >= 0
    # 请求参数核验
    call = fake.calls[0]
    assert call["model"] == settings.LLM_MODEL
    assert call["max_tokens"] == 100
    assert call["temperature"] == 0.5
    assert call["messages"][0]["role"] == "system"


def test_chat_http_error_raises_llm_error():
    """create 抛异常 → 统一转 LLMError。"""
    svc, _ = _service_with_fake(_FakeCompletions(exc=RuntimeError("boom 500")))
    with pytest.raises(LLMError):
        svc.chat("问题")


def test_empty_messages_raises():
    """空消息列表抛 LLMError（不触网）。"""
    svc, fake = _service_with_fake(_FakeCompletions(resp=_FakeChatResp("x")))
    with pytest.raises(LLMError):
        svc.chat([])
    assert fake.calls == []


def test_stream_yields_deltas():
    """流式：逐段 yield 增量，拼接为完整答案；stream_options 带 include_usage。"""
    chunks = [_FakeChunk("你"), _FakeChunk("好"), _FakeChunk("世界"), _FakeChunk(usage=(5, 3, 8))]
    svc, fake = _service_with_fake(_FakeCompletions(chunks=chunks))
    pieces = list(svc.stream("问题"))
    assert "".join(pieces) == "你好世界"
    assert fake.calls[0]["stream"] is True
    assert fake.calls[0]["stream_options"] == {"include_usage": True}


def test_stream_error_raises_llm_error():
    """流式 create 抛异常 → LLMError。"""
    svc, _ = _service_with_fake(_FakeCompletions(exc=RuntimeError("connect fail")))
    with pytest.raises(LLMError):
        list(svc.stream("问题"))


# ---------------- 2. 连通性测试（真实 DeepSeek-V3，需有效 Key） ----------------

@requires_api
def test_real_api_key_auth():
    """① API Key 认证：有效 Key 成功返回非空答案 + Token 用量。"""
    svc = LLMService()
    resp = svc.chat("用一句话说明你是谁。", max_tokens=64)
    assert resp.content.strip(), "返回内容为空"
    assert resp.total_tokens > 0, "Token 用量应 > 0"
    assert resp.prompt_tokens > 0 and resp.completion_tokens > 0


@requires_api
def test_real_stream_output():
    """② 流式输出：多次 yield 增量，拼接后为非空连贯答案。"""
    svc = LLMService()
    pieces = list(svc.stream("从 1 数到 5，用中文。", max_tokens=64))
    assert len(pieces) >= 2, f"流式应分多段返回，实际 {len(pieces)} 段"
    full = "".join(pieces)
    assert full.strip() and ("1" in full or "一" in full)


@requires_api
def test_real_chinese_quality():
    """③ 中文质量：中文知识问答，答案含中文且切题。"""
    svc = LLMService()
    resp = svc.chat("什么是机器学习？请用中文简要回答。", max_tokens=200)
    text = resp.content
    assert any("\u4e00" <= ch <= "\u9fff" for ch in text), "答案应含中文"
    assert ("学习" in text) or ("数据" in text) or ("模型" in text), f"答案疑似不切题：{text[:60]}"


@requires_api
def test_real_long_text():
    """④ 长文本：长输入上下文 + 提问，模型正确处理并基于上下文作答。"""
    svc = LLMService()
    long_ctx = "人工智能是计算机科学的一个分支，致力于创造能够执行通常需要人类智能的任务的系统。" * 30
    prompt = f"阅读以下资料并用一句话概括主题：\n{long_ctx}\n问题：这段文字的主题是什么？"
    resp = svc.chat(prompt, max_tokens=128)
    assert resp.content.strip(), "长文本调用返回为空"
    assert resp.prompt_tokens > 200, f"长输入 prompt_tokens 应较大，实际 {resp.prompt_tokens}"


@requires_api
def test_real_exception_invalid_model():
    """⑤ 异常处理：非法模型名触发 API 错误，统一转 LLMError。"""
    svc = LLMService(model="deepseek-ai/不存在的模型-xyz")
    with pytest.raises(LLMError):
        svc.chat("你好", max_tokens=16)


@requires_api
def test_real_latency_baseline():
    """⑥ 延迟基线：测量普通调用端到端延迟并落盘（供论文性能数据）。"""
    svc = LLMService()
    resp = svc.chat("用一句话介绍深度学习。", max_tokens=128)
    latency = resp.latency_ms
    assert latency > 0
    assert latency < 30000, f"LLM 调用延迟 {latency:.0f}ms 异常偏高"

    baseline = {
        "model": resp.model,
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "total_tokens": resp.total_tokens,
        "latency_ms": round(latency, 1),
        "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Day 26 DeepSeek-V3 单次普通调用延迟基线（max_tokens=128）",
    }
    out = PROJECT_ROOT / "data" / "processed" / "llm_latency_baseline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[LLM 延迟基线] {latency:.1f}ms tokens={resp.total_tokens} -> {out.name}")
