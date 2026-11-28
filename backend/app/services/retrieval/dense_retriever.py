"""Dense 向量检索（Day 13）

query -> Embedding -> Qdrant 相似度搜索 -> Top-K（默认 DENSE_TOP_K=20），支持按 kb_id 过滤。
检索结果结构 RetrievedChunk 为 dense/bm25 通用，供 RRF 融合（Day 18）、重排（Day 21）与引用溯源复用。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from app.core.config import settings
from app.services.retrieval.embedding import EmbeddingService
from app.services.retrieval.qdrant_service import QdrantService

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """检索命中的 chunk（dense / bm25 通用结构）。

    - chunk_id：RRF 融合按此去重
    - score：dense 为余弦相似度，bm25 为 BM25 分
    - source："dense" / "bm25"
    - 其余为 payload 元数据，供引用溯源（文档/页码/章节）
    """

    chunk_id: int
    score: float
    content: str = ""
    kb_id: int | None = None
    document_id: int | None = None
    chunk_no: int | None = None
    page_no: int | None = None
    section_title: str | None = None
    point_id: str | None = None
    source: str = "dense"

    @classmethod
    def from_qdrant_point(cls, point) -> "RetrievedChunk":
        """由 Qdrant ScoredPoint 构造（payload 见 index_builder._build_payload）。"""
        pl = point.payload or {}
        return cls(
            chunk_id=pl.get("chunk_id"),
            score=float(point.score),
            content=pl.get("content", ""),
            kb_id=pl.get("kb_id"),
            document_id=pl.get("document_id"),
            chunk_no=pl.get("chunk_no"),
            page_no=pl.get("page_no"),
            section_title=pl.get("section_title"),
            point_id=str(point.id) if point.id is not None else None,
            source="dense",
        )


class DenseRetriever:
    """稠密向量检索器：Embedding + Qdrant。"""

    def __init__(
        self,
        embedding: EmbeddingService | None = None,
        qdrant: QdrantService | None = None,
    ) -> None:
        self.embedding = embedding or EmbeddingService()
        self.qdrant = qdrant or QdrantService()

    def search(
        self,
        query: str,
        kb_id: int | list[int] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """query -> 向量 -> Qdrant Top-K 相似度搜索。

        - kb_id 支持多库范围（多租户加分项 6）：int=单库过滤；list[int]=多库
          MatchAny 过滤（kb_id ∈ 列表）；None=不过滤；空列表=无可见范围，直接返回 []
        - 空 query、collection 不存在（尚未建库）均安全返回 []
        - 结果按相似度降序（Qdrant 默认已排序）
        """
        top_k = top_k or settings.DENSE_TOP_K
        query = (query or "").strip()
        if not query:
            return []
        if isinstance(kb_id, list) and not kb_id:
            return []  # 无可见知识库：任何向量都不允许召回
        if not self.qdrant.collection_exists():
            logger.warning("Dense 检索跳过：collection 不存在 %s", self.qdrant.collection)
            return []

        vec = self.embedding.encode_one(query)
        qfilter = None
        if kb_id is not None:
            if isinstance(kb_id, list):
                condition = FieldCondition(key="kb_id", match=MatchAny(any=kb_id))
            else:
                condition = FieldCondition(key="kb_id", match=MatchValue(value=kb_id))
            qfilter = Filter(must=[condition])

        resp = self.qdrant.client.query_points(
            collection_name=self.qdrant.collection,
            query=vec,
            query_filter=qfilter,
            limit=top_k,
            with_payload=True,
        )
        hits = [RetrievedChunk.from_qdrant_point(p) for p in resp.points]
        logger.debug(
            "Dense 检索 query=%r kb_id=%s top_k=%d 命中=%d", query, kb_id, top_k, len(hits)
        )
        return hits


_default_retriever = DenseRetriever()


def dense_search(
    query: str, kb_id: int | list[int] | None = None, top_k: int | None = None
) -> list[RetrievedChunk]:
    """模块级便捷函数（复用默认 DenseRetriever 实例）。"""
    return _default_retriever.search(query, kb_id=kb_id, top_k=top_k)
