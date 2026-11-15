"""文档路由（Day 10；Day 14 补充向量清理与索引状态；Day 17 补充 BM25 索引重建）

GET    /api/documents/{document_id}：查询文档处理状态（含 chunk 数量、向量建库状态）
DELETE /api/documents/{document_id}：删除文档（仅所属库的创建者/管理员；
                                    清理 Qdrant 向量 + 重建 BM25 + 级联删 chunks + 物理文件）
"""
import logging
import time

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.dependencies import assert_kb_manageable, assert_kb_visible, get_current_active_user
from app.models import Document, DocumentChunk, KnowledgeBase, User
from app.schemas.kb import DocIndexStatus, DocumentDetail
from app.services.ingestion.storage import remove_file
from app.services.ingestion.versioning import bump_version
from app.services.retrieval import index_status
from app.services.retrieval.bm25_retriever import build_bm25_index
from app.services.retrieval.qdrant_service import QdrantService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


def _get_doc_or_404(db: Session, document_id: int) -> Document:
    doc = db.get(Document, document_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"文档不存在 (id={document_id})",
        )
    return doc


@router.get("/{document_id}", response_model=DocumentDetail, summary="查询文档状态")
def get_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> DocumentDetail:
    """返回文档元信息与处理状态；chunk_count 为已切分入库的片段数量（私有库不可见者 403）。"""
    doc = _get_doc_or_404(db, document_id)
    kb = db.get(KnowledgeBase, doc.kb_id)
    if kb is not None:
        assert_kb_visible(kb, current_user)
    chunk_count = (
        db.query(func.count(DocumentChunk.id))
        .filter(DocumentChunk.document_id == doc.id)
        .scalar()
    )
    detail = DocumentDetail.model_validate(doc)
    detail.chunk_count = chunk_count
    st = index_status.get_doc_status(document_id)
    if st:
        detail.index_status = DocIndexStatus(
            state=st.get("state", "unknown"),
            chunk_count=st.get("chunk_count"),
            vector_count=st.get("vector_count"),
            error=st.get("error"),
            updated_at=st.get("updated_at"),
        )
    return detail


@router.delete("/{document_id}", summary="删除文档")
def delete_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> dict:
    """删除文档：清理 Qdrant 向量 + 级联删除 chunks + 移除物理文件 + 递增 kb.version 并记版本流水。

    权限：按所属知识库的归属校验（创建者本人与管理员），与 DELETE /api/kb/{id} 一致。
    """
    doc = _get_doc_or_404(db, document_id)
    kb_owner_check = db.get(KnowledgeBase, doc.kb_id)
    if kb_owner_check is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"所属知识库不存在 (id={doc.kb_id})",
        )
    assert_kb_manageable(kb_owner_check, current_user)

    rel_path = doc.path
    filename = doc.filename
    kb_id = doc.kb_id

    # 清理 Qdrant 向量（Day 14：删除文档同步删除其向量，失败不阻断；短重试降低孤儿向量概率）
    vector_removed = True
    try:
        for attempt in range(3):
            try:
                QdrantService().delete_by_document_id(document_id)
                break
            except Exception:  # noqa: BLE001
                if attempt == 2:
                    raise
                time.sleep(0.5)
    except Exception:  # noqa: BLE001
        vector_removed = False
        logger.warning(
            "删除文档向量失败（已重试 3 次），document_id=%s 可按 payload.document_id 手工清理",
            document_id, exc_info=True,
        )

    # ORM 级联（cascade=all, delete-orphan + FK ondelete=CASCADE）会一并删除 chunks
    # 先单独提交删除：文档已不存在，流水不能再引用它（FK 会直接报错），只把文件名写进 detail
    db.delete(doc)
    db.commit()

    # 递增知识库版本号（并写版本流水），使 QA 缓存失效
    bump_version(
        db,
        kb_id,
        action="document_delete",
        detail=f"删除文档「{filename}」",
        operator_id=current_user.id,
    )

    # 删除文档后重建知识库 BM25 索引（移除其 chunks；若库已空则清除 pkl，Day 17）
    try:
        build_bm25_index(db, kb_id)
    except Exception:  # noqa: BLE001
        logger.warning("删除文档后重建 BM25 索引失败 kb_id=%s", kb_id, exc_info=True)

    # 清理 Redis 索引状态
    index_status.clear_doc_status(document_id)

    # 删除物理文件（失败不阻断，仅记录到响应）
    file_removed = True
    try:
        remove_file(rel_path)
    except Exception:  # noqa: BLE001
        file_removed = False

    return {
        "detail": "文档已删除",
        "id": document_id,
        "filename": filename,
        "file_removed": file_removed,
        "vector_removed": vector_removed,
    }
