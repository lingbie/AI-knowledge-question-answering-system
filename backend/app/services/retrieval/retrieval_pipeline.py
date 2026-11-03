"""检索管道（Day 22）：四阶段完整链路编排

query -> [BM25(20) ∥ Dense(20)] -> RRF(15) -> Reranker(5) -> Top-N 证据

串联 Day 19 hybrid_search（并行双路召回 + RRF 融合）与 Day 21 RerankerService（Cross-Encoder 精排），
产出 RAG 四阶段检索链路的最终 Top-N 证据，供 Day 26+ 答案生成注入 Prompt。

- 降级：Reranker 调用失败（网络/API 异常）时降级为 RRF Top-N，检索链路不中断（Reranker 是增强非必需）
- 结构化返回 RetrievalResult：含最终 chunks + RRF 中间结果 + 各阶段延迟 + 降级标志 + top_score，
  供 Day 24 检索日志与 Day 29 硬拒答（top_score < 阈值）直接复用
- dense_retriever / reranker 可注入（测试用独立 Qdrant collection 与 mock）
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from app.core.config import settings
from app.services.rerank.reranker_service import RerankerService
from app.services.retrieval.dense_retriever import DenseRetriever, RetrievedChunk
from app.services.retrieval.hybrid_search import hybrid_search

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """四阶段检索结果（含各阶段中间产物与延迟，供日志/拒答复用）。

    - chunks：最终 Top-N 证据（正常为 Reranker 精排、降级时为 RRF 截断）
    - rrf_hits：RRF 融合后的 Top-M 候选（Reranker 的输入）
    - hybrid_ms / rerank_ms / total_ms：召回融合、精排、总延迟（Day 24 检索日志）
    - degraded：Reranker 是否降级（True 表示精排失败、回退 RRF Top-N）
    """

    chunks: list[RetrievedChunk] = field(default_factory=list)
    rrf_hits: list[RetrievedChunk] = field(default_factory=list)
    hybrid_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0
    degraded: bool = False

    @property
    def top_score(self) -> float | None:
        """最终首条证据的分数。

        注意量纲：degraded=False 时为 Reranker 的 relevance_score(0~1)，可直接用于 Day 29
        硬拒答（< 阈值拒答）；degraded=True 时为 RRF 分（量纲不同、偏小），此时不应套用
        relevance_score 阈值，Day 29 需结合 degraded 标志判断。
        """
        return self.chunks[0].score if self.chunks else None


_default_reranker = RerankerService()


def retrieve(
    query: str,
    kb_id: int | None = None,
    *,
    dense_retriever: DenseRetriever | None = None,
    reranker: RerankerService | None = None,
    bm25_top_k: int | None = None,
    dense_top_k: int | None = None,
    rrf_k: int | None = None,
    top_m: int | None = None,
    top_n: int | None = None,
) -> RetrievalResult:
    """执行四阶段检索链路，返回 RetrievalResult。

    链路：query -> hybrid_search(BM25 ∥ Dense -> RRF Top-M) -> Reranker(Top-N)。
    - Reranker 失败自动降级为 RRF Top-N（degraded=True），保证链路不中断
    - dense_retriever / reranker 可注入（测试隔离）；top_m / top_n 默认 RRF_TOP_M / RERANK_TOP_N
    - 空 query 或无召回返回空 RetrievalResult
    """
    query = (query or "").strip()
    top_n = top_n or settings.RERANK_TOP_N
    if not query:
        return RetrievalResult()

    t_start = time.perf_counter()
    # 阶段 1-3：并行双路召回 + RRF 融合（复用 Day 19 hybrid_search，内含单路降级）
    t0 = time.perf_counter()
    rrf_hits = hybrid_search(
        query, kb_id,
        dense_retriever=dense_retriever,
        bm25_top_k=bm25_top_k, dense_top_k=dense_top_k,
        rrf_k=rrf_k, top_m=top_m,
    )
    hybrid_ms = (time.perf_counter() - t0) * 1000
    if not rrf_hits:
        total_ms = (time.perf_counter() - t_start) * 1000
        logger.info("检索无召回 query=%r kb_id=%s 耗时=%.1fms", query, kb_id, total_ms)
        return RetrievalResult(hybrid_ms=hybrid_ms, total_ms=total_ms)

    # 阶段 4：Reranker Cross-Encoder 精排 Top-N（失败降级为 RRF Top-N，链路不中断）
    rn = reranker or _default_reranker
    t1 = time.perf_counter()
    try:
        chunks = rn.rerank(query, rrf_hits, top_n=top_n)
        degraded = False
    except Exception:  # noqa: BLE001
        logger.warning(
            "Reranker 精排失败，降级为 RRF Top-N query=%r kb_id=%s", query, kb_id, exc_info=True
        )
        chunks = rrf_hits[:top_n]
        degraded = True
    rerank_ms = (time.perf_counter() - t1) * 1000

    total_ms = (time.perf_counter() - t_start) * 1000
    logger.info(
        "检索完成 query=%r kb_id=%s RRF=%d -> Top-N=%d degraded=%s "
        "hybrid=%.1fms rerank=%.1fms total=%.1fms",
        query, kb_id, len(rrf_hits), len(chunks), degraded, hybrid_ms, rerank_ms, total_ms,
    )
    return RetrievalResult(
        chunks=chunks, rrf_hits=rrf_hits,
        hybrid_ms=hybrid_ms, rerank_ms=rerank_ms, total_ms=total_ms,
        degraded=degraded,
    )
