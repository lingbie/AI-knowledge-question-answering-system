"""混合检索（Day 19）：并行 BM25 + Dense 双路召回 -> RRF 融合

BM25（本地 jieba+rank_bm25，擅长精确关键词）与 Dense（Embedding API + Qdrant，擅长语义相似）
两路并行召回，交 rrf_fuse 融合去重，输出 Top-M（默认 RRF_TOP_M=15），供 Day 21 重排序精排。

- 并行：Dense 为网络 IO 密集，用 ThreadPoolExecutor 与本地 BM25 重叠执行，降低总延迟
- 降级：任一路异常/无结果自动降级为空列表，另一路仍可用（混合检索稳健性）
- dense_retriever 可注入（测试用独立 Qdrant collection 隔离；默认用模块级 dense_search）
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor

from app.core.config import settings
from app.services.retrieval.bm25_retriever import bm25_search
from app.services.retrieval.dense_retriever import DenseRetriever, RetrievedChunk, dense_search
from app.services.retrieval.rrf_fusion import rrf_fuse

logger = logging.getLogger(__name__)


def _safe_bm25(query: str, kb_id: int | None, top_k: int) -> list[RetrievedChunk]:
    """BM25 召回（异常降级为空，不阻断 Dense 路）。"""
    try:
        return bm25_search(query, kb_id=kb_id, top_k=top_k)
    except Exception:  # noqa: BLE001
        logger.warning("BM25 召回失败，降级为空 kb_id=%s", kb_id, exc_info=True)
        return []


def _safe_dense(dense_fn, query: str, kb_id: int | None, top_k: int) -> list[RetrievedChunk]:
    """Dense 召回（异常降级为空，不阻断 BM25 路）。"""
    try:
        return dense_fn(query, kb_id=kb_id, top_k=top_k)
    except Exception:  # noqa: BLE001
        logger.warning("Dense 召回失败，降级为空 kb_id=%s", kb_id, exc_info=True)
        return []


def hybrid_search(
    query: str,
    kb_id: int | None = None,
    *,
    dense_retriever: DenseRetriever | None = None,
    bm25_top_k: int | None = None,
    dense_top_k: int | None = None,
    rrf_k: int | None = None,
    top_m: int | None = None,
) -> list[RetrievedChunk]:
    """并行 BM25 + Dense 双路召回 -> RRF 融合，返回按 RRF 分降序的 Top-M。

    参数：
    - dense_retriever：注入自定义 DenseRetriever（测试用独立 collection 隔离）；
      为 None 时用模块级 dense_search（默认生产 collection）
    - bm25_top_k / dense_top_k：两路各自召回条数（默认 BM25_TOP_K / DENSE_TOP_K = 20）
    - rrf_k / top_m：RRF 平滑常数与融合输出条数（默认 RRF_K=60 / RRF_TOP_M=15）

    返回：融合去重后的 RetrievedChunk（score 为 RRF 分、source="rrf"）；空 query 或两路皆空返回 []。
    """
    query = (query or "").strip()
    if not query:
        return []
    bm25_top_k = bm25_top_k or settings.BM25_TOP_K
    dense_top_k = dense_top_k or settings.DENSE_TOP_K
    dense_fn = dense_retriever.search if dense_retriever is not None else dense_search

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_bm25 = ex.submit(_safe_bm25, query, kb_id, bm25_top_k)
        f_dense = ex.submit(_safe_dense, dense_fn, query, kb_id, dense_top_k)
        bm25_hits = f_bm25.result()
        dense_hits = f_dense.result()

    fused = rrf_fuse([dense_hits, bm25_hits], k=rrf_k, top_m=top_m)
    logger.info(
        "混合检索 query=%r kb_id=%s BM25=%d Dense=%d -> RRF=%d 耗时=%.1fms",
        query, kb_id, len(bm25_hits), len(dense_hits), len(fused),
        (time.perf_counter() - t0) * 1000,
    )
    return fused
