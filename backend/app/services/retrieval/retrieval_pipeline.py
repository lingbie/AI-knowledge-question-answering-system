"""检索管道（Day 22）：四阶段完整链路编排

query -> [Query 改写（加分项 3，可开关）] -> [BM25(20) ∥ Dense(20)] -> RRF(15) -> [parent 去重] -> Reranker(5) -> Top-N 证据

串联 Day 19 hybrid_search（并行双路召回 + RRF 融合）与 Day 21 RerankerService（Cross-Encoder 精排），
产出 RAG 四阶段检索链路的最终 Top-N 证据，供 Day 26+ 答案生成注入 Prompt。

- 降级：Reranker 调用失败（网络/API 异常）时降级为 RRF Top-N，检索链路不中断（Reranker 是增强非必需）
- Query 改写：口语化问题先经 LLM 改写为精确查询再检索（settings.QUERY_REWRITE_ENABLED 或
  rewrite= 参数切换）；改写失败自动回退原始 query，链路不中断（query_rewriter 模块）
- 结构化返回 RetrievalResult：含最终 chunks + RRF 中间结果 + 各阶段延迟 + 降级标志 + top_score，
  供 Day 24 检索日志与 Day 29 硬拒答（top_score < 阈值）直接复用
- dense_retriever / reranker 可注入（测试用独立 Qdrant collection 与 mock）
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from app.core.config import settings
from app.core.database import SessionLocal
from app.models import DocumentChunk
from app.services.rerank.reranker_service import RerankerService
from app.services.retrieval.dense_retriever import DenseRetriever, RetrievedChunk
from app.services.retrieval.hybrid_search import hybrid_search
from app.services.retrieval.query_rewriter import rewrite_query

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
    rewrite_ms: float = 0.0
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


def _parent_lookup(chunk_ids: list[int]) -> dict[int, int | None]:
    """批量查询 chunk -> parent_chunk_id（仅含 DB 中存在的 id；session 用完即关）。"""
    if not chunk_ids:
        return {}
    db = SessionLocal()
    try:
        rows = (
            db.query(DocumentChunk.id, DocumentChunk.parent_chunk_id)
            .filter(DocumentChunk.id.in_(chunk_ids))
            .all()
        )
        return dict(rows)
    finally:
        db.close()


def dedup_candidates_by_parent(
    candidates: list[RetrievedChunk],
    parent_lookup: dict[int, int | None] | None = None,
) -> list[RetrievedChunk]:
    """Rerank 候选按 parent 去重：同一 parent 的多个 child 只保留 RRF 名次最高的一个。

    动机（双层结构实测）：细粒度 child 使同 parent / 同主题邻居块同时入围精排候选，
    Cross-Encoder 分数互相挤压（相邻候选分差常 < 0.05），首 gold 名次被邻居块顶后。
    去重后候选为不同 parent 的代表性块，恢复 Reranker 区分度；RAG 层本就要把 child
    扩展回 parent 生成答案，对最终上下文无损。

    去重键约定：
    - DB 中 parent_chunk_id 非空：按 parent 归并
    - parent_chunk_id 为空（存量单层 chunk）：各视为独立 parent，不归并
    - DB 查不到（测试注入的 mock chunk）：各视为独立 parent，不归并
    parent_lookup 可注入（测试隔离）；为 None 时按 settings.RERANK_PARENT_DEDUP 开关走 DB 查询。
    """
    if not candidates:
        return []
    if parent_lookup is None:
        if not settings.RERANK_PARENT_DEDUP:
            return candidates
        parent_lookup = _parent_lookup([c.chunk_id for c in candidates])

    seen: set[tuple] = set()
    out: list[RetrievedChunk] = []
    for c in candidates:
        if c.chunk_id in parent_lookup:
            p = parent_lookup[c.chunk_id]
            # parent 为空（存量单层 chunk）时以自身 id 为键，避免把所有无主块错误归并
            key = ("p", p) if p is not None else ("self", c.chunk_id)
        else:
            key = ("ext", c.chunk_id)
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    if len(out) < len(candidates):
        logger.info("Rerank 候选按 parent 去重：%d -> %d", len(candidates), len(out))
    return out


def retrieve(
    query: str,
    kb_id: int | list[int] | None = None,
    *,
    rewrite: bool | None = None,
    dense_retriever: DenseRetriever | None = None,
    reranker: RerankerService | None = None,
    bm25_top_k: int | None = None,
    dense_top_k: int | None = None,
    rrf_k: int | None = None,
    top_m: int | None = None,
    top_n: int | None = None,
) -> RetrievalResult:
    """执行四阶段检索链路，返回 RetrievalResult。

    链路：query -> Query 改写（可选）-> hybrid_search(BM25 ∥ Dense -> RRF Top-M) -> Reranker(Top-N)。
    - kb_id：知识库范围（多租户加分项 6）。int=单库；list[int]=多库（Dense MatchAny + BM25
      逐库多路 RRF）；[]=无可见库直接空结果；None=不过滤，调用方（rag/stream 层）须先
      把「全部知识库」收敛为公共库范围后再传入
    - rewrite：Query 改写开关（None=跟随 settings.QUERY_REWRITE_ENABLED；显式 False 便于
      对比实验）；改写失败自动回退原始 query，链路不中断
    - Reranker 失败自动降级为 RRF Top-N（degraded=True），保证链路不中断
    - dense_retriever / reranker 可注入（测试隔离）；top_m / top_n 默认 RRF_TOP_M / RERANK_TOP_N
    - 空 query 或无召回返回空 RetrievalResult
    """
    query = (query or "").strip()
    top_n = top_n or settings.RERANK_TOP_N
    if not query:
        return RetrievalResult()

    t_start = time.perf_counter()
    # 阶段 0：Query 改写（加分项 3）——口语化问题改写为精确查询，失败/未启用回退原始 query
    q_effective, rewrite_ms = rewrite_query(query, enabled=rewrite)
    # 阶段 1-3：并行双路召回 + RRF 融合（复用 Day 19 hybrid_search，内含单路降级）
    t0 = time.perf_counter()
    rrf_hits = hybrid_search(
        q_effective, kb_id,
        dense_retriever=dense_retriever,
        bm25_top_k=bm25_top_k, dense_top_k=dense_top_k,
        rrf_k=rrf_k, top_m=top_m,
    )
    hybrid_ms = (time.perf_counter() - t0) * 1000
    if not rrf_hits:
        total_ms = (time.perf_counter() - t_start) * 1000
        logger.info("检索无召回 query=%r kb_id=%s 耗时=%.1fms", query, kb_id, total_ms)
        return RetrievalResult(rewrite_ms=rewrite_ms, hybrid_ms=hybrid_ms, total_ms=total_ms)

    # 阶段 3.5：Rerank 候选按 parent 去重（双层优化）——同 parent 只留 RRF 最优 child；
    # rrf_hits 保持原样（降级回退与 RetrievalResult.rrf_hits 用完整版）
    rerank_candidates = dedup_candidates_by_parent(rrf_hits)

    # 阶段 4：Reranker Cross-Encoder 精排 Top-N（失败降级为 RRF Top-N，链路不中断）
    # 注意用 q_effective 打分：候选是按改写后 query 召回的，query-candidate 对需同一口径
    rn = reranker or _default_reranker
    t1 = time.perf_counter()
    try:
        chunks = rn.rerank(q_effective, rerank_candidates, top_n=top_n)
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
        "检索完成 query=%r q_effective=%r kb_id=%s RRF=%d -> Top-N=%d degraded=%s "
        "rewrite=%.1fms hybrid=%.1fms rerank=%.1fms total=%.1fms",
        query, q_effective, kb_id, len(rrf_hits), len(chunks), degraded,
        rewrite_ms, hybrid_ms, rerank_ms, total_ms,
    )
    return RetrievalResult(
        chunks=chunks, rrf_hits=rrf_hits,
        rewrite_ms=rewrite_ms, hybrid_ms=hybrid_ms, rerank_ms=rerank_ms, total_ms=total_ms,
        degraded=degraded,
    )
