"""混合检索（Day 19）：并行 BM25 + Dense 双路召回 -> RRF 融合

BM25（本地 jieba+rank_bm25，擅长精确关键词）与 Dense（Embedding API + Qdrant，擅长语义相似）
两路并行召回，交 rrf_fuse 融合去重，输出 Top-M（默认 RRF_TOP_M=15），供 Day 21 重排序精排。

- 并行：Dense 为网络 IO 密集，用 ThreadPoolExecutor 与本地 BM25 重叠执行，降低总延迟
- 降级：任一路异常/无结果自动降级为空列表，另一路仍可用（混合检索稳健性）
- 多库范围（多租户加分项 6）：kb_id 可为 list[int]。Dense 一路用 Qdrant MatchAny 跨库过滤；
  BM25 索引按库独立构建、分数量纲不可跨库直接拼接，故逐库独立召回 Top-20 形成 BM25 多路
  ranked list，与 Dense 一路共同喂 rrf_fuse（RRF 只看排名不看原始分数，天然可跨库融合）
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


def _normalize_kb_ids(kb_id: int | list[int] | None) -> int | list[int] | None:
    """归一化知识库范围：int -> [int]；list 原样；None 原样（上层已收敛为公共库范围）。"""
    if isinstance(kb_id, int):
        return [kb_id]
    return kb_id


def _safe_bm25(query: str, kb_id: int | None, top_k: int) -> list[RetrievedChunk]:
    """BM25 召回（异常降级为空，不阻断 Dense 路）。"""
    try:
        return bm25_search(query, kb_id=kb_id, top_k=top_k)
    except Exception:  # noqa: BLE001
        logger.warning("BM25 召回失败，降级为空 kb_id=%s", kb_id, exc_info=True)
        return []


def _safe_dense(dense_fn, query: str, kb_id, top_k: int) -> list[RetrievedChunk]:
    """Dense 召回（异常降级为空，不阻断 BM25 路）。"""
    try:
        return dense_fn(query, kb_id=kb_id, top_k=top_k)
    except Exception:  # noqa: BLE001
        logger.warning("Dense 召回失败，降级为空 kb_id=%s", kb_id, exc_info=True)
        return []


def hybrid_search(
    query: str,
    kb_id: int | list[int] | None = None,
    *,
    dense_retriever: DenseRetriever | None = None,
    bm25_top_k: int | None = None,
    dense_top_k: int | None = None,
    rrf_k: int | None = None,
    top_m: int | None = None,
) -> list[RetrievedChunk]:
    """并行 BM25 + Dense 双路召回 -> RRF 融合，返回按 RRF 分降序的 Top-M。

    参数：
    - kb_id：知识库范围（多租户加分项 6）。int=单库；list[int]=多库（Dense MatchAny 跨库、
      BM25 逐库独立多路）；None=不过滤（调用方须先收敛为可见/公共库范围）；[]=无可见库，
      直接返回 []（任何内容都不允许召回）
    - dense_retriever：注入自定义 DenseRetriever（测试用独立 collection 隔离）；
      为 None 时用模块级 dense_search（默认生产 collection）
    - bm25_top_k / dense_top_k：两路各自召回条数（默认 BM25_TOP_K / DENSE_TOP_K = 20）
    - rrf_k / top_m：RRF 平滑常数与融合输出条数（默认 RRF_K=60 / RRF_TOP_M=15）

    返回：融合去重后的 RetrievedChunk（score 为 RRF 分、source="rrf"）；空 query 或各路皆空返回 []。
    """
    query = (query or "").strip()
    if not query:
        return []
    kb_ids = _normalize_kb_ids(kb_id)
    if isinstance(kb_ids, list) and not kb_ids:
        logger.info("混合检索跳过：知识库范围为空（无可见库）query=%r", query)
        return []
    bm25_top_k = bm25_top_k or settings.BM25_TOP_K
    dense_top_k = dense_top_k or settings.DENSE_TOP_K
    dense_fn = dense_retriever.search if dense_retriever is not None else dense_search

    t0 = time.perf_counter()
    # BM25 路：单库一个 ranked list；多库逐库独立召回（分数量纲不可跨库拼接，只以排名参与 RRF）；
    # None 不过滤（bm25_search 对 None 返回 []，保持历史行为）
    if isinstance(kb_ids, list):
        bm25_tasks = [(kid, bm25_top_k) for kid in kb_ids]
    else:
        bm25_tasks = [(None, bm25_top_k)]

    with ThreadPoolExecutor(max_workers=1 + len(bm25_tasks)) as ex:
        f_dense = ex.submit(_safe_dense, dense_fn, query, kb_ids, dense_top_k)
        f_bm25s = [
            ex.submit(_safe_bm25, query, kid, k) for kid, k in bm25_tasks
        ]
        dense_hits = f_dense.result()
        bm25_lists = [f.result() for f in f_bm25s]

    # Dense 一路 + BM25 多路一起融合（rrf_fuse 本就支持任意多路 ranked list）
    fused = rrf_fuse([dense_hits, *bm25_lists], k=rrf_k, top_m=top_m)
    logger.info(
        "混合检索 query=%r kb_id=%s BM25=%s Dense=%d -> RRF=%d 耗时=%.1fms",
        query, kb_ids, [len(l) for l in bm25_lists], len(dense_hits), len(fused),
        (time.perf_counter() - t0) * 1000,
    )
    return fused
