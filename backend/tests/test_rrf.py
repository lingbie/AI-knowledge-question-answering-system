"""Day 18 RRF 融合测试（纯内存函数，无需 DB / Qdrant / API Key）

覆盖：
1. RRF 分数精确性：score == Σ 1/(k+rank)
2. 共识排序：被多路召回的 chunk 排名高于单路（RRF 核心价值）
3. chunk_id 去重（跨路合并 + 单路内去重）
4. Top-M 截断（显式传参 + settings 默认）
5. 元数据合并（dense 的 point_id 补 bm25 空缺）、source="rrf"
6. 边界：空输入 / 单路保序 / 自定义 k

RRF 只依赖排名而非原始分数，故构造结果时 score 初值无意义，rank 由列表位置决定。

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_rrf.py -v
"""
import pytest

from app.core.config import settings
from app.services.retrieval.dense_retriever import RetrievedChunk
from app.services.retrieval.rrf_fusion import rrf_fuse


def _c(chunk_id: int, source: str = "dense", content: str = "", **kw) -> RetrievedChunk:
    """构造 RetrievedChunk（score 初值对 RRF 无意义，RRF 只看列表位置排名）。"""
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=kw.pop("score", 0.5),
        content=content or f"content-{chunk_id}",
        source=source,
        **kw,
    )


# ---------------- 1. RRF 分数精确性 ----------------

def test_rrf_score_is_sum_of_reciprocal_ranks():
    """两路都召回同一 chunk：score == 1/(k+rank_dense) + 1/(k+rank_bm25)。"""
    dense = [_c(1), _c(2)]                    # chunk1 rank1, chunk2 rank2
    bm25 = [_c(1, source="bm25")]             # chunk1 rank1
    k = 60
    fused = rrf_fuse([dense, bm25], k=k, top_m=10)
    c1 = next(c for c in fused if c.chunk_id == 1)
    assert c1.score == pytest.approx(1 / (k + 1) + 1 / (k + 1))


# ---------------- 2. 共识排序（RRF 核心价值） ----------------

def test_rrf_consensus_outranks_single_source():
    """被两路召回的 chunk 排在只在单路 rank1 的 chunk 之前。"""
    dense = [_c(1), _c(2), _c(3)]                          # 1,2,3
    bm25 = [_c(2, "bm25"), _c(3, "bm25"), _c(4, "bm25")]   # 2,3,4
    fused = rrf_fuse([dense, bm25], k=60, top_m=10)
    order = [c.chunk_id for c in fused]
    # chunk2/3 两路共识 -> 最前；chunk1 仅 dense、chunk4 仅 bm25 -> 靠后
    assert order == [2, 3, 1, 4]


def test_rrf_scores_descending():
    """融合结果按 RRF 分降序。"""
    dense = [_c(1), _c(2), _c(3)]
    bm25 = [_c(3, "bm25"), _c(2, "bm25"), _c(1, "bm25")]
    fused = rrf_fuse([dense, bm25], k=60, top_m=10)
    scores = [c.score for c in fused]
    assert scores == sorted(scores, reverse=True)


# ---------------- 3. 去重 ----------------

def test_rrf_dedup_within_single_list():
    """同一路内同一 chunk_id 重复出现，只按首次（最优 rank）计分一次。"""
    dense = [_c(1), _c(1), _c(2)]
    fused = rrf_fuse([dense], k=60, top_m=10)
    ids = [c.chunk_id for c in fused]
    assert ids.count(1) == 1
    c1 = next(c for c in fused if c.chunk_id == 1)
    assert c1.score == pytest.approx(1 / 61)   # 只算 rank1 一次，不重复累加


def test_rrf_dedup_across_lists_merges_to_one():
    """跨路同一 chunk_id 合并为一条结果。"""
    fused = rrf_fuse([[_c(7)], [_c(7, "bm25")]], k=60, top_m=10)
    assert len(fused) == 1
    assert fused[0].chunk_id == 7


# ---------------- 4. Top-M 截断 ----------------

def test_rrf_top_m_truncation():
    """显式 top_m 截断，保留排名靠前的。"""
    dense = [_c(i) for i in range(1, 21)]      # 20 个
    fused = rrf_fuse([dense], k=60, top_m=5)
    assert len(fused) == 5
    assert [c.chunk_id for c in fused] == [1, 2, 3, 4, 5]


def test_rrf_default_top_m_from_settings():
    """不传 top_m 时用 settings.RRF_TOP_M。"""
    dense = [_c(i) for i in range(1, 31)]      # 30 个 > 默认 15
    fused = rrf_fuse([dense])
    assert len(fused) == settings.RRF_TOP_M


# ---------------- 5. 元数据合并 + source ----------------

def test_rrf_merges_metadata_and_marks_source():
    """bm25 不带 point_id、dense 带；融合后互补，source=rrf，元数据完整。"""
    bm25 = [RetrievedChunk(chunk_id=5, score=3.2, content="深度学习", source="bm25",
                           document_id=50, chunk_no=0, page_no=2, section_title="第三章")]
    dense = [_c(5, "dense", content="深度学习", point_id="pt-5", document_id=50, chunk_no=0)]
    fused = rrf_fuse([bm25, dense], k=60, top_m=10)   # bm25 先，dense 后补 point_id
    assert len(fused) == 1
    r = fused[0]
    assert r.source == "rrf"
    assert r.point_id == "pt-5"          # 由 dense 补齐（bm25 该字段为空）
    assert r.page_no == 2                # 来自 bm25
    assert r.section_title == "第三章"    # 来自 bm25
    assert r.content == "深度学习"
    assert r.document_id == 50


# ---------------- 6. 边界 ----------------

def test_rrf_empty_inputs():
    """空输入 / 全空列表安全返回 []。"""
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


def test_rrf_single_list_preserves_order():
    """单路输入：RRF 分随 rank 单调递减，顺序与原列表一致。"""
    dense = [_c(3), _c(1), _c(2)]
    fused = rrf_fuse([dense], k=60, top_m=10)
    assert [c.chunk_id for c in fused] == [3, 1, 2]


def test_rrf_custom_k_affects_scores():
    """k 越大，不同 rank 的分差越小（融合更平滑）。"""
    dense = [_c(1), _c(2)]
    small = rrf_fuse([dense], k=1, top_m=10)
    large = rrf_fuse([dense], k=1000, top_m=10)
    gap_small = small[0].score - small[1].score
    gap_large = large[0].score - large[1].score
    assert gap_small > gap_large
