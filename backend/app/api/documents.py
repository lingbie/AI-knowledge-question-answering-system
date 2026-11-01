"""文档路由（Day 10）

GET    /api/documents/{document_id}：查询文档处理状态（含 chunk 数量）
DELETE /api/documents/{document_id}：删除文档（级联删除 chunks + 物理文件）
"""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.dependencies import get_current_active_user
from app.models import Document, DocumentChunk, User
from app.schemas.kb import DocumentDetail
from app.services.ingestion.storage import remove_file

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
    _: User = Depends(get_current_active_user),
) -> DocumentDetail:
    """返回文档元信息与处理状态；chunk_count 为已切分入库的片段数量。"""
    doc = _get_doc_or_404(db, document_id)
    chunk_count = (
        db.query(func.count(DocumentChunk.id))
        .filter(DocumentChunk.document_id == doc.id)
        .scalar()
    )
    detail = DocumentDetail.model_validate(doc)
    detail.chunk_count = chunk_count
    return detail


@router.delete("/{document_id}", summary="删除文档")
def delete_document(
    document_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_active_user),
) -> dict:
    """删除文档：级联删除其全部 chunks，并移除物理文件。

    注：向量库（Qdrant）中的向量清理在 Day 12+ 建库后补充。
    """
    doc = _get_doc_or_404(db, document_id)
    rel_path = doc.path
    filename = doc.filename

    # ORM 级联（cascade=all, delete-orphan + FK ondelete=CASCADE）会一并删除 chunks
    db.delete(doc)
    db.commit()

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
    }
