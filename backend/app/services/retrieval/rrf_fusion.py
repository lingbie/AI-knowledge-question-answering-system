"""RRF 排名融合（Day 18）

Reciprocal Rank Fusion：RRF(d) = Σ_i 1/(k + rank_i(d))，k 默认 RRF_K=60，rank 从 1 起。
融合 BM25 + Dense 两路（或任意多路）已排序结果，按 chunk_id 去重，输出 Top-M（默认 RRF_TOP_M=15）。

RRF 仅依赖各路的排名而非原始分数，天然规避 BM25 分与余弦相似度量纲不可比的问题；
同一 chunk 被多路召回时分数叠加（共识），排名更靠前，是混合检索稳健融合的经典做法。
纯内存计算，无 IO；供 Day 19 hybrid_search 调用。
"""
from __future__ import annotations

import logging
from dataclasses import replace

from app.core.config import settings
from app.services.retrieval.dense_retriever import RetrievedChunk

logger = logging.getLogger(__name__)


def _merge_meta(base: RetrievedChunk, other: RetrievedChunk) -> RetrievedChunk:
    """合并同一 chunk_id 的元数据：以 base 为主，用 other 的非空字段填补空缺。

    dense 命中带 point_id、bm25 命中不带，跨路合并后元数据尽量完整，供重排与引用溯源。
    仅合并 payload 元数据，score / source 由调用方统一覆盖为 RRF 分与 "rrf"。
    """
    return replace(
        base,
        content=base.content or other.content,
        kb_id=base.kb_id if base.kb_id is not None else other.kb_id,
        document_id=base.document_id if base.document_id is not None else other.document_id,
        chunk_no=base.chunk_no if base.chunk_no is not None else other.chunk_no,
        page_no=base.page_no if base.page_no is not None else other.page_no,
        section_title=base.section_title or other.section_title,
        point_id=base.point_id or other.point_id,
    )


def rrf_fuse(
    ranked_lists: list[list[RetrievedChunk]],
    k: int | None = None,
    top_m: int | None = None,
) -> list[RetrievedChunk]:
    """对多路排序结果做 RRF 融合，按 chunk_id 去重，返回 RRF 分降序的 Top-M。

    参数：
    - ranked_lists：每个元素为一路检索结果（已按各自分数降序），如 [dense_hits, bm25_hits]
    - k：RRF 平滑常数（默认 settings.RRF_K=60）；单路内 rank 从 1 起，score = Σ 1/(k+rank)
    - top_m：输出条数上限（默认 settings.RRF_TOP_M=15）

    返回：融合去重后的 RetrievedChunk 列表（score 为 RRF 分、source="rrf"）；空输入返回 []。
    排序对同分 chunk 以 chunk_id 升序兜底，保证结果确定、可复现。
    """
    k = k or settings.RRF_K
    top_m = top_m or settings.RRF_TOP_M

    scores: dict[int, float] = {}
    merged: dict[int, RetrievedChunk] = {}

    for ranked in ranked_lists or []:
        if not ranked:
            continue
        seen: set[int] = set()  # 单路内去重：同一 chunk 只取最优（最小）rank
        for rank, chunk in enumerate(ranked, start=1):
            cid = chunk.chunk_id
            if cid is None or cid in seen:
                continue
            seen.add(cid)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            merged[cid] = _merge_meta(merged[cid], chunk) if cid in merged else chunk

    if not scores:
        return []

    fused = [replace(merged[cid], score=sc, source="rrf") for cid, sc in scores.items()]
    # RRF 分降序；同分按 chunk_id 升序，保证结果确定、可复现
    fused.sort(key=lambda c: (-c.score, c.chunk_id))
    result = fused[:top_m]
    logger.debug(
        "RRF 融合 路数=%d 去重后=%d top_m=%d 输出=%d k=%d",
        len(ranked_lists or []), len(fused), top_m, len(result), k,
    )
    return result
