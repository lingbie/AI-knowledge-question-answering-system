"""Rerank 候选按 parent 去重（双层结构优化）测试

覆盖：
- 同 parent 的多个 child 只保留 RRF 名次最高的一个（保持原顺序）
- 存量单层 chunk（parent NULL）与 DB 外 mock chunk 各视为独立 parent，不受影响
- settings.RERANK_PARENT_DEDUP=False 时完全旁路
- retrieve() 集成：去重只作用于送入 Reranker 的候选，rrf_hits 保持完整版
"""
from dataclasses import replace

from app.services.retrieval.dense_retriever import RetrievedChunk
from app.services.retrieval.retrieval_pipeline import (
    RetrievalResult,
    dedup_candidates_by_parent,
    retrieve,
)


def _chunk(cid: int, score: float = 1.0) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=cid, score=score, content=f"c{cid}")


class TestDedupCandidatesByParent:
    def test_same_parent_keeps_first(self):
        """同 parent 的 3 个 child 只留第一个（RRF 名次最高），顺序保持。"""
        cands = [_chunk(1), _chunk(2), _chunk(3), _chunk(4)]
        lookup = {1: 10, 2: 10, 3: 10, 4: 11}
        out = dedup_candidates_by_parent(cands, parent_lookup=lookup)
        assert [c.chunk_id for c in out] == [1, 4]

    def test_null_parent_not_merged(self):
        """存量单层 chunk（parent NULL）各自独立，绝不互相归并。"""
        cands = [_chunk(1), _chunk(2)]
        lookup = {1: None, 2: None}
        out = dedup_candidates_by_parent(cands, parent_lookup=lookup)
        assert [c.chunk_id for c in out] == [1, 2]

    def test_unknown_chunk_not_merged(self):
        """DB 查不到的 mock chunk（测试注入场景）各视为独立 parent。"""
        cands = [_chunk(1), _chunk(2)]
        out = dedup_candidates_by_parent(cands, parent_lookup={})
        assert [c.chunk_id for c in out] == [1, 2]

    def test_mixed(self):
        """双层 child 归并 + 存量块/mock 块保留的混合场景。"""
        cands = [_chunk(1), _chunk(2), _chunk(3), _chunk(4), _chunk(5)]
        lookup = {1: 10, 2: 10, 3: None, 4: 12}
        out = dedup_candidates_by_parent(cands, parent_lookup=lookup)
        # 1(双10)、3(NULL 自身)、4(parent 12)、5(DB外) 保留；2 被 1 归并
        assert [c.chunk_id for c in out] == [1, 3, 4, 5]

    def test_flag_off_bypasses(self):
        """开关关闭且未注入 lookup 时原样返回（消融实验/回退用，不查 DB）。"""
        from app.core import config as cfg

        cands = [_chunk(1), _chunk(2)]
        old = cfg.settings.RERANK_PARENT_DEDUP
        cfg.settings.RERANK_PARENT_DEDUP = False
        try:
            assert dedup_candidates_by_parent(cands) == cands
        finally:
            cfg.settings.RERANK_PARENT_DEDUP = old

    def test_empty(self):
        assert dedup_candidates_by_parent([]) == []


class TestRetrieveIntegration:
    def test_retrieve_dedup_before_rerank(self, monkeypatch):
        """retrieve() 把去重后的候选送 Reranker；RetrievalResult.rrf_hits 保持完整版。"""
        import app.services.retrieval.retrieval_pipeline as rp

        rrf = [_chunk(1, 0.9), _chunk(2, 0.8), _chunk(3, 0.7)]
        monkeypatch.setattr(rp, "hybrid_search", lambda *a, **k: rrf)
        monkeypatch.setattr(rp, "rewrite_query", lambda q, enabled=None: (q, 0.0))
        monkeypatch.setattr(rp, "_parent_lookup", lambda ids: {1: 10, 2: 10, 3: 11})

        captured: dict = {}

        class FakeReranker:
            def rerank(self, query, candidates, top_n=None):
                captured["candidates"] = list(candidates)
                return [replace(c, score=0.99, source="rerank") for c in candidates[:top_n]]

        res = retrieve("测试", kb_id=1, rewrite=False, reranker=FakeReranker(), top_n=2)
        # 同 parent(10) 的 1/2 只剩 1 进精排
        assert [c.chunk_id for c in captured["candidates"]] == [1, 3]
        # rrf_hits 字段保留完整版
        assert [c.chunk_id for c in res.rrf_hits] == [1, 2, 3]
        assert res.degraded is False
        assert isinstance(res, RetrievalResult)
