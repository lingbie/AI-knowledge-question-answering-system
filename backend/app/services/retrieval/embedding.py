"""Embedding 服务（Day 11）

通过硅基流动（SiliconFlow）OpenAI 兼容 API 调用 BAAI/bge-large-zh-v1.5，
将文本编码为 1024 维稠密向量，供 Day 12+ 的 Qdrant 建库与 Dense 检索使用。

要点：
- batch 调用，单次请求最多 MAX_BATCH_SIZE(=32) 条文本，超出自动分批
- 返回顺序与输入严格一致（按 API 返回的 index 排序）
- 维度校验：每条向量必须为 settings.EMBEDDING_DIM(=1024) 维
- 懒加载并复用 OpenAI 客户端；未配置有效 API Key 时抛出清晰异常
- 输入长度防护：模型单条上限 512 token 且**超限直接返回 400（不会自动截断）**，
  故发送前按保守估算裁切到 MAX_INPUT_TOKENS 以内，避免个别超长 chunk 打断整库建库
- 估算盲区兜底：裁切后仍被 400 拒收的单条输入，用二分探测找出「API 实际能吃下的
  最长前缀」再编码，而不是整条丢向量（符号密集的 OCR 残留就是这类样本）
"""
from __future__ import annotations

import logging
import time
from typing import Sequence

from openai import BadRequestError, OpenAI

from app.core.config import settings
from app.utils.tokens import estimate_tokens

logger = logging.getLogger(__name__)

# 硅基流动 bge-large-zh-v1.5 单次请求文本条数上限
MAX_BATCH_SIZE = 32
# 单次 HTTP 请求超时（秒）
_REQUEST_TIMEOUT = 60.0
# 客户端内置重试次数（指数退避），应对偶发网络抖动
_MAX_RETRIES = 3

# 模型单条输入上限 512 token，留出余量后作为发送前截断目标
MAX_INPUT_TOKENS = 480


def estimate_api_tokens(text: str) -> int:
    """估算单条输入在 Embedding API 侧的 token 数。

    实现已下沉到 app.utils.tokens，与切分器共用。两处口径不一致会造成
    “切得过大、导致发送前被截断”（历史问题：《推荐系统》20.7% chunk 的尾部文字丢失）。
    保留本函数名是因为它是“API 侧看到的长度”这一概念在读侧的自然入口。
    """
    return estimate_tokens(text)


def clip_to_token_limit(text: str, limit: int = MAX_INPUT_TOKENS) -> str:
    """把单条输入裁切到 limit token 以内（保留开头）；未超限则原样返回。

    估算随前缀长度单调不降，故二分找「估算不超 limit」的最大前缀长度；
    不用比例折算是因为头部字符组成偏离全文均值时（如中文集中在开头）仍可能越线。
    """
    if not text or estimate_api_tokens(text) <= limit:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_api_tokens(text[:mid]) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip()


class EmbeddingError(RuntimeError):
    """Embedding 调用或结果校验失败。"""


class EmbeddingInputRejected(EmbeddingError):
    """API 以 400 拒收输入（实测成因只有一个：超出模型 token 上限）。

    单独分型是为了只对这类输入做二分探测；网络 / 鉴权类失败重试前缀没有意义。
    """


class EmbeddingService:
    """硅基流动 Embedding 封装。

    默认参数取自 settings；也可显式传入以便测试或切换模型。
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        dim: int | None = None,
        max_batch: int = MAX_BATCH_SIZE,
    ) -> None:
        self.api_key = api_key if api_key is not None else settings.SILICONFLOW_API_KEY
        self.base_url = base_url or settings.LLM_BASE_URL
        self.model = model or settings.EMBEDDING_MODEL
        self.dim = dim or settings.EMBEDDING_DIM
        self.max_batch = max(1, max_batch)
        self._client: OpenAI | None = None

    @property
    def client(self) -> OpenAI:
        """懒加载并复用 OpenAI 客户端。"""
        if self._client is None:
            if not self.api_key or self.api_key.startswith("sk-xxxx"):
                raise EmbeddingError(
                    "未配置有效的 SILICONFLOW_API_KEY，请在 backend/.env 中填写真实密钥"
                )
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=_REQUEST_TIMEOUT,
                max_retries=_MAX_RETRIES,
            )
        return self._client

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """对单批（<= max_batch）文本调用 API，返回按输入顺序排列的向量。"""
        try:
            resp = self.client.embeddings.create(model=self.model, input=list(texts))
        except BadRequestError as exc:
            raise EmbeddingInputRejected(f"硅基流动 embedding 拒收输入(400)：{exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(f"硅基流动 embedding 调用失败：{exc}") from exc

        # 按 index 排序，保证与输入顺序一致（OpenAI 兼容协议约定 data[i].index）
        items = sorted(resp.data, key=lambda d: d.index)
        vectors = [list(it.embedding) for it in items]

        if len(vectors) != len(texts):
            raise EmbeddingError(
                f"返回向量数量({len(vectors)})与输入文本数量({len(texts)})不一致"
            )
        for vec in vectors:
            if len(vec) != self.dim:
                raise EmbeddingError(
                    f"向量维度异常：期望 {self.dim} 维，实际 {len(vec)} 维"
                )
        return vectors

    def _encode_with_probe(
        self, text: str, err: EmbeddingInputRejected, *, max_probes: int = 10
    ) -> list[float]:
        """二分探测「API 实际能吃下的最长前缀」并编码它。

        估算口径与模型 BPE 之间总有盲区（符号密集的 OCR 残留就是典型），
        与其整条丢向量（该 chunk 永久失去语义召回，只能靠 BM25 兜底），
        不如把 API 自身当尺子：宁可少覆盖尾部，也保留主题内容的向量。
        探测次数以 max_probes 封顶；连最短前缀也编不出时抛原始异常（维持原有跳过行为）。
        """
        lo, hi = 1, len(text)
        best_len, best_vec = 0, None
        last: EmbeddingInputRejected = err
        probes = 0
        while lo <= hi and probes < max_probes:
            mid = (lo + hi) // 2
            probes += 1
            try:
                vec = self._embed_batch([text[:mid]])[0]
            except EmbeddingInputRejected as exc:
                hi = mid - 1
                last = exc
                continue
            best_len, best_vec = mid, vec
            lo = mid + 1
        if best_vec is None:
            raise last
        logger.warning(
            "embedding 被拒后取可编码前缀 %d/%d 字符（探测 %d 次）", best_len, len(text), probes
        )
        return best_vec

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """将文本列表编码为向量列表，自动按 max_batch 分批。

        - 空列表返回空列表
        - 返回顺序与输入严格一致
        - 发送前统一 strip + 超长裁切（API 对 >512 token 的输入返回 400、不会自行截断）
        """
        if not texts:
            return []
        raw = [("" if t is None else str(t)).strip() for t in texts]
        cleaned = [clip_to_token_limit(s) for s in raw]
        clipped = sum(1 for a, b in zip(raw, cleaned) if a != b)
        if clipped:
            logger.info(
                "embedding 输入超长已截断 %d/%d 条（上限 %d token）", clipped, len(raw), MAX_INPUT_TOKENS
            )
        vectors: list[list[float]] = []
        total_batches = (len(cleaned) + self.max_batch - 1) // self.max_batch
        for i in range(0, len(cleaned), self.max_batch):
            batch = cleaned[i : i + self.max_batch]
            batch_no = i // self.max_batch + 1
            t0 = time.perf_counter()
            try:
                vecs = self._embed_batch(batch)
            except EmbeddingInputRejected as exc:
                # 批内无法定位是哪条越线，只在单条时做前缀探测；多条交给调用方逐条降级
                if len(batch) != 1:
                    raise
                vecs = [self._encode_with_probe(batch[0], exc)]
            cost_ms = (time.perf_counter() - t0) * 1000
            logger.debug(
                "embedding batch %d/%d size=%d 耗时=%.1fms",
                batch_no, total_batches, len(batch), cost_ms,
            )
            vectors.extend(vecs)
        return vectors

    def encode_one(self, text: str) -> list[float]:
        """编码单条文本，返回一个向量。"""
        return self.encode([text])[0]


# 模块级默认实例与便捷函数（Day 12+ 直接复用，避免重复构造客户端）
_default_service = EmbeddingService()


def encode(texts: Sequence[str]) -> list[list[float]]:
    """便捷函数：使用默认服务编码文本列表。"""
    return _default_service.encode(texts)


def encode_one(text: str) -> list[float]:
    """便捷函数：使用默认服务编码单条文本。"""
    return _default_service.encode_one(text)
