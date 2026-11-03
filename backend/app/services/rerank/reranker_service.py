"""Reranker 重排序服务（Day 21）

通过硅基流动 /v1/rerank API 调用 BAAI/bge-reranker-v2-m3 Cross-Encoder，对混合检索
（RRF 融合 Top-M=15）的候选做精排，取 Top-N（默认 RERANK_TOP_N=5）作为最终检索证据，
是 RAG 四阶段链路的第三环（Day 22 接入 hybrid_search 之后）。

要点：
- batch 推理（优化方案 P1-2）：一次请求传入全部候选对 (query, document)，而非逐条循环，
  15 次模型调用压缩为 1 次 HTTP 请求，延迟显著降低
- rerank 非 OpenAI 标准协议（无 client.rerank），用 httpx 直接调硅基流动扩展端点 /v1/rerank
- API results[i].index 为输入 documents 的原始下标，据此把 relevance_score 映射回候选
- 复用 embedding.py 约定：懒加载客户端、api_key 校验、自定义异常、延迟日志
"""
from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import Sequence

import httpx

from app.core.config import settings
from app.services.retrieval.dense_retriever import RetrievedChunk

logger = logging.getLogger(__name__)

# 单次 rerank 请求超时（秒）：Cross-Encoder 对一批候选对推理，给足余量
_REQUEST_TIMEOUT = 30.0


class RerankerError(RuntimeError):
    """Reranker 调用或结果解析失败。"""


class RerankerService:
    """硅基流动 Reranker（bge-reranker-v2-m3）封装。

    默认参数取自 settings；也可显式传入以便测试或切换模型。
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        top_n: int | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else settings.SILICONFLOW_API_KEY
        self.base_url = (base_url or settings.LLM_BASE_URL).rstrip("/")
        self.model = model or settings.RERANKER_MODEL
        self.top_n = top_n or settings.RERANK_TOP_N
        self._client: httpx.Client | None = None
        self.last_latency_ms: float = 0.0  # 最近一次 API 端到端延迟（供测试/日志/Day24 检索日志）

    @property
    def client(self) -> httpx.Client:
        """懒加载并复用 httpx 客户端（含鉴权头）。"""
        if self._client is None:
            if not self.api_key or self.api_key.startswith("sk-xxxx"):
                raise RerankerError(
                    "未配置有效的 SILICONFLOW_API_KEY，请在 backend/.env 中填写真实密钥"
                )
            self._client = httpx.Client(
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=_REQUEST_TIMEOUT,
            )
        return self._client

    def rerank_scores(
        self, query: str, documents: Sequence[str], top_n: int | None = None
    ) -> list[tuple[int, float]]:
        """底层 API 封装：一次请求对全部 (query, doc) 对打分（batch 推理，P1-2）。

        返回 [(原始下标, relevance_score), ...]，按 score 降序，最多 top_n 条。
        空 query 或全空文档直接返回 []（不发请求）。
        """
        query = (query or "").strip()
        docs = [("" if d is None else str(d)) for d in documents]
        if not query or not any(d.strip() for d in docs):
            return []
        # top_n 不能超过候选数（API 约束），且至少为 1
        n = max(1, min(top_n or self.top_n, len(docs)))
        payload = {
            "model": self.model,
            "query": query,
            "documents": docs,
            "top_n": n,
            "return_documents": False,
        }
        t0 = time.perf_counter()
        try:
            resp = self.client.post(f"{self.base_url}/rerank", json=payload)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise RerankerError(f"硅基流动 rerank 调用失败：{exc}") from exc
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        try:
            data = resp.json()
        except ValueError as exc:  # 非法 JSON（json.JSONDecodeError 是 ValueError 子类）
            raise RerankerError(f"硅基流动 rerank 响应非法 JSON：{exc}") from exc

        results = data.get("results") or []
        scored = [(int(r["index"]), float(r["relevance_score"])) for r in results]
        scored.sort(key=lambda x: x[1], reverse=True)  # API 已按分降序，此处双保险
        logger.info(
            "rerank query=%r 候选=%d top_n=%d 返回=%d 耗时=%.1fms",
            query, len(docs), n, len(scored), self.last_latency_ms,
        )
        usage = data.get("usage")
        if usage:
            logger.debug("rerank usage=%s", usage)
        return scored

    def rerank(
        self, query: str, candidates: Sequence[RetrievedChunk], top_n: int | None = None
    ) -> list[RetrievedChunk]:
        """高层：对 RetrievedChunk 候选精排，返回 Top-N（score=relevance_score, source="rerank"）。

        - candidates 为 RRF 融合后的 Top-M；用 chunk.content 作为 rerank 文档
        - content 为空的候选无法打分，跳过（不参与 API 调用）
        - API 返回的 index 为「过滤后 documents」的下标，据此映射回原 candidate
        - 空 query / 空候选 / 全空正文返回 []
        """
        query = (query or "").strip()
        if not query or not candidates:
            return []
        valid = [(i, c) for i, c in enumerate(candidates) if (c.content or "").strip()]
        if not valid:
            return []
        docs = [c.content for _, c in valid]
        scored = self.rerank_scores(query, docs, top_n=top_n)
        reranked: list[RetrievedChunk] = []
        for local_idx, score in scored:
            if 0 <= local_idx < len(valid):
                _, chunk = valid[local_idx]
                reranked.append(replace(chunk, score=score, source="rerank"))
        return reranked


# 模块级默认实例与便捷函数（Day 22 流程集成直接复用，避免重复构造客户端）
_default_service = RerankerService()


def rerank(
    query: str, candidates: Sequence[RetrievedChunk], top_n: int | None = None
) -> list[RetrievedChunk]:
    """便捷函数：使用默认服务对候选精排，返回 Top-N。"""
    return _default_service.rerank(query, candidates, top_n=top_n)
