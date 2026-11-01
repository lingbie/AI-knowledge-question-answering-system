"""Qdrant 向量库服务（Day 12）

封装 Collection 管理与向量增删，供建库脚本（Day 12）与文档入库后自动索引（Day 14）复用。
- Collection 配置：settings.EMBEDDING_DIM(=1024) 维 / Cosine 距离（对应 bge-large-zh-v1.5）
- Payload 字段：kb_id, document_id, chunk_id, chunk_no, page_no, section_title, content
  （计划要求的 5 个字段 + chunk_no/content，便于检索与重排直接取文本，减少回表）
"""
from __future__ import annotations

import logging

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.core.config import settings

logger = logging.getLogger(__name__)

# 单次 upsert 的点数上限，超出分批写入，避免单请求过大
_UPSERT_BATCH = 256


class QdrantService:
    """Qdrant 向量库操作封装。

    默认参数取自 settings；collection 可显式传入（测试用独立 collection 隔离）。
    """

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        collection: str | None = None,
        dim: int | None = None,
        timeout: int = 30,
    ) -> None:
        self.host = host or settings.QDRANT_HOST
        self.port = port or settings.QDRANT_PORT
        self.collection = collection or settings.QDRANT_COLLECTION
        self.dim = dim or settings.EMBEDDING_DIM
        self.timeout = timeout
        self._client: QdrantClient | None = None

    @property
    def client(self) -> QdrantClient:
        """懒加载并复用 Qdrant 客户端。"""
        if self._client is None:
            self._client = QdrantClient(host=self.host, port=self.port, timeout=self.timeout)
        return self._client

    def collection_exists(self) -> bool:
        return bool(self.client.collection_exists(self.collection))

    def ensure_collection(self) -> str:
        """创建 Collection（若不存在），1024 维 / Cosine。返回 collection 名。"""
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )
            logger.info(
                "已创建 Qdrant collection=%s dim=%d distance=COSINE", self.collection, self.dim
            )
        return self.collection

    def recreate_collection(self) -> str:
        """删除并重建 Collection（全量重建索引时用）。"""
        self.delete_collection()
        return self.ensure_collection()

    def upsert_vectors(self, points: list[PointStruct]) -> int:
        """批量写入向量点，返回写入数量。自动确保 collection 存在并分批。"""
        if not points:
            return 0
        self.ensure_collection()
        for i in range(0, len(points), _UPSERT_BATCH):
            self.client.upsert(
                collection_name=self.collection,
                points=points[i : i + _UPSERT_BATCH],
                wait=True,
            )
        return len(points)

    def _delete_by_field(self, key: str, value: int) -> None:
        if not self.collection_exists():
            return
        self.client.delete(
            collection_name=self.collection,
            points_selector=Filter(
                must=[FieldCondition(key=key, match=MatchValue(value=value))]
            ),
            wait=True,
        )

    def delete_by_document_id(self, document_id: int) -> None:
        """删除某文档的全部向量（按 payload.document_id 过滤）。"""
        self._delete_by_field("document_id", document_id)

    def delete_by_kb_id(self, kb_id: int) -> None:
        """删除某知识库的全部向量（按 payload.kb_id 过滤）。"""
        self._delete_by_field("kb_id", kb_id)

    def count(self) -> int:
        """当前 collection 的向量点数量（collection 不存在返回 0）。"""
        if not self.collection_exists():
            return 0
        return int(self.client.count(collection_name=self.collection, exact=True).count)

    def delete_collection(self) -> None:
        """删除整个 collection（存在才删）。"""
        if self.collection_exists():
            self.client.delete_collection(self.collection)
