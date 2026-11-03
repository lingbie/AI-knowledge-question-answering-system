"""硅基流动 LLM 服务（Day 26）

通过硅基流动（SiliconFlow）OpenAI 兼容 API 调用 deepseek-ai/DeepSeek-V3 大模型，
提供普通调用、流式调用与 Token 计数，供 Day 27+ 的 RAG 答案生成注入证据后生成回答。

要点：
- OpenAI 客户端（chat/completions 兼容协议），懒加载并复用；未配置有效 API Key 时抛清晰异常
- 重试：max_retries=3（openai SDK 内置指数退避），应对偶发网络抖动 / 5xx
- 普通调用 chat() 返回 LLMResponse（content + Token 用量 + 延迟 + finish_reason）
- 流式调用 stream() 逐段 yield 内容增量（供 Day 29 SSE），结束记录 Token 用量
- Token 计数：从 API 响应 usage 提取 prompt/completion/total_tokens（流式用 include_usage）
- 复用 embedding.py 约定：懒加载 client property、api_key 校验、自定义异常、模块级默认实例
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Iterator, Sequence

from openai import OpenAI

from app.core.config import settings

logger = logging.getLogger(__name__)

# 单次 HTTP 请求超时（秒）；大模型生成较慢，给足超时
_REQUEST_TIMEOUT = 120.0
# 客户端内置重试次数（指数退避），应对偶发网络抖动 / 限流 / 5xx
_MAX_RETRIES = 3


class LLMError(RuntimeError):
    """LLM 调用或结果解析失败。"""


@dataclass
class LLMResponse:
    """一次（非流式）LLM 调用的结构化结果。

    - content：模型生成的完整文本
    - prompt/completion/total_tokens：Token 用量（成本核算 / 日志）
    - latency_ms：端到端调用延迟
    - finish_reason：结束原因（stop / length 等，length 表示被 max_tokens 截断）
    """

    content: str = ""
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    finish_reason: str = ""


class LLMService:
    """硅基流动 DeepSeek-V3 封装。

    默认参数取自 settings；也可显式传入以便测试或切换模型。
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else settings.SILICONFLOW_API_KEY
        self.base_url = base_url or settings.LLM_BASE_URL
        self.model = model or settings.LLM_MODEL
        self.max_tokens = max_tokens or settings.LLM_MAX_TOKENS
        self.temperature = settings.LLM_TEMPERATURE if temperature is None else temperature
        self._client: OpenAI | None = None

    @property
    def client(self) -> OpenAI:
        """懒加载并复用 OpenAI 客户端。"""
        if self._client is None:
            if not self.api_key or self.api_key.startswith("sk-xxxx"):
                raise LLMError(
                    "未配置有效的 SILICONFLOW_API_KEY，请在 backend/.env 中填写真实密钥"
                )
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=_REQUEST_TIMEOUT,
                max_retries=_MAX_RETRIES,
            )
        return self._client

    @staticmethod
    def _build_messages(
        messages: str | Sequence[dict], system: str | None = None
    ) -> list[dict]:
        """规范化消息为 OpenAI chat 格式 [{"role", "content"}]。

        - messages 为 str：视为单条 user 消息（便捷单轮调用）
        - messages 为序列：按 OpenAI 格式透传（拷贝，不改原对象）
        - system 非空且首条不是 system：前置一条 system 消息
        """
        if isinstance(messages, str):
            msgs: list[dict] = [{"role": "user", "content": messages}]
        else:
            msgs = [dict(m) for m in messages]
        if system and (not msgs or msgs[0].get("role") != "system"):
            msgs = [{"role": "system", "content": system}, *msgs]
        return msgs

    def chat(
        self,
        messages: str | Sequence[dict],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        """普通（非流式）调用，一次性返回完整答案 + Token 用量。

        供 Day 27 RAG 答案生成使用（注入证据 Prompt -> 生成回答）。
        """
        msgs = self._build_messages(messages, system)
        if not msgs:
            raise LLMError("messages 不能为空")
        use_model = model or self.model
        t0 = time.perf_counter()
        try:
            resp = self.client.chat.completions.create(
                model=use_model,
                messages=msgs,
                max_tokens=max_tokens or self.max_tokens,
                temperature=self.temperature if temperature is None else temperature,
            )
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"硅基流动 LLM 调用失败：{exc}") from exc
        latency_ms = (time.perf_counter() - t0) * 1000

        choice = resp.choices[0] if resp.choices else None
        content = ""
        finish_reason = ""
        if choice is not None:
            content = (choice.message.content if choice.message else "") or ""
            finish_reason = choice.finish_reason or ""
        usage = getattr(resp, "usage", None)
        result = LLMResponse(
            content=content,
            model=getattr(resp, "model", use_model) or use_model,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage, "total_tokens", 0) or 0,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
        )
        logger.info(
            "LLM chat model=%s tokens(p/c/t)=%d/%d/%d finish=%s 耗时=%.1fms",
            result.model, result.prompt_tokens, result.completion_tokens,
            result.total_tokens, result.finish_reason, latency_ms,
        )
        return result

    def stream(
        self,
        messages: str | Sequence[dict],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[str]:
        """流式调用，逐段 yield 内容增量（供 Day 29 SSE token 事件）。

        - 使用 stream_options={"include_usage": True}，末个 chunk 携带 Token 用量
        - 消费方拼接所有增量即为完整答案；结束后本方法记录 Token 用量与延迟日志
        """
        msgs = self._build_messages(messages, system)
        if not msgs:
            raise LLMError("messages 不能为空")
        use_model = model or self.model
        t0 = time.perf_counter()
        try:
            stream_obj = self.client.chat.completions.create(
                model=use_model,
                messages=msgs,
                max_tokens=max_tokens or self.max_tokens,
                temperature=self.temperature if temperature is None else temperature,
                stream=True,
                stream_options={"include_usage": True},
            )
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"硅基流动 LLM 流式调用失败：{exc}") from exc

        total_chars = 0
        total_tokens = 0
        try:
            for chunk in stream_obj:
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    total_tokens = getattr(chunk_usage, "total_tokens", 0) or total_tokens
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                piece = getattr(delta, "content", None) if delta else None
                if piece:
                    total_chars += len(piece)
                    yield piece
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"硅基流动 LLM 流式读取中断：{exc}") from exc
        latency_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "LLM stream model=%s chars=%d total_tokens=%d 耗时=%.1fms",
            use_model, total_chars, total_tokens, latency_ms,
        )


# 模块级默认实例与便捷函数（Day 27+ 直接复用，避免重复构造客户端）
_default_service = LLMService()


def chat(
    messages: str | Sequence[dict], *, system: str | None = None, **kwargs
) -> LLMResponse:
    """便捷函数：使用默认服务进行普通调用。"""
    return _default_service.chat(messages, system=system, **kwargs)


def stream(
    messages: str | Sequence[dict], *, system: str | None = None, **kwargs
) -> Iterator[str]:
    """便捷函数：使用默认服务进行流式调用。"""
    return _default_service.stream(messages, system=system, **kwargs)
