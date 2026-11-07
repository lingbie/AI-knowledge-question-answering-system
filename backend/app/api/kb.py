"""知识库路由

POST /api/kb                    ：创建知识库
GET  /api/kb                    ：知识库列表（含文档数量）
GET  /api/kb/{kb_id}            ：知识库详情
DELETE /api/kb/{kb_id}          ：删除知识库（向量 + BM25 + 文档/切片 + 物理目录 + Redis 状态）
POST /api/kb/{kb_id}/documents  ：上传文档（类型/大小校验、hash 去重、落盘）
GET  /api/kb/{kb_id}/documents  ：文档列表（含处理状态，供前端知识库管理页轮询）
"""
import logging

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.dependencies import get_current_active_user
from app.models import Document, KnowledgeBase, User
from app.schemas.kb import DocumentOut, KBCreate, KBOut, ReindexStart, ReindexStatusOut
from app.services.ingestion.pipeline import process_document, reindex_kb_task
from app.services.ingestion.storage import remove_file, remove_kb_dir, save_upload
from app.services.retrieval import index_status
from app.services.retrieval.bm25_retriever import clear_bm25_index
from app.services.retrieval.qdrant_service import QdrantService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/kb", tags=["kb"])


def _get_kb_or_404(db: Session, kb_id: int) -> KnowledgeBase:
    kb = db.get(KnowledgeBase, kb_id)
    if kb is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"知识库不存在 (id={kb_id})",
        )
    return kb


def _kb_to_out(kb: KnowledgeBase, doc_count: int) -> KBOut:
    out = KBOut.model_validate(kb)
    out.document_count = doc_count
    return out


@router.post("", response_model=KBOut, status_code=status.HTTP_201_CREATED, summary="创建知识库")
def create_kb(
    payload: KBCreate,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_active_user),
) -> KBOut:
    """创建知识库。名称需全局唯一，重复返回 409。"""
    exists = db.query(KnowledgeBase).filter(KnowledgeBase.name == payload.name).first()
    if exists is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"知识库名称已存在：{payload.name}",
        )

    kb = KnowledgeBase(name=payload.name, description=payload.description)
    db.add(kb)
    db.commit()
    db.refresh(kb)
    return _kb_to_out(kb, 0)


@router.get("", response_model=list[KBOut], summary="知识库列表")
def list_kb(
    db: Session = Depends(get_db),
    _: User = Depends(get_current_active_user),
) -> list[KBOut]:
    """返回全部知识库及其文档数量，按创建时间倒序。"""
    doc_count_subq = (
        select(func.count(Document.id))
        .where(Document.kb_id == KnowledgeBase.id)
        .correlate(KnowledgeBase)
        .scalar_subquery()
    )
    rows = (
        db.query(KnowledgeBase, doc_count_subq.label("doc_count"))
        .order_by(KnowledgeBase.created_at.desc())
        .all()
    )
    return [_kb_to_out(kb, doc_count) for kb, doc_count in rows]


@router.get("/{kb_id}", response_model=KBOut, summary="知识库详情")
def get_kb(
    kb_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_active_user),
) -> KBOut:
    kb = _get_kb_or_404(db, kb_id)
    doc_count = db.query(func.count(Document.id)).filter(Document.kb_id == kb_id).scalar()
    return _kb_to_out(kb, doc_count)


@router.delete("/{kb_id}", summary="删除知识库")
def delete_kb(
    kb_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_active_user),
) -> dict:
    """删除知识库及其全部派生数据（不可恢复）。

    顺序：先清 Qdrant 向量（库还在时可按 kb_id 定位，残留向量会被检索到）
    -> ORM 级联删 documents/chunks（会话由 DB 层 FK ondelete=CASCADE 清理）
    -> 删 BM25 pkl 与内存缓存 -> 删上传目录 data/raw/{kb_id} -> 清 Redis 索引状态。
    外部资源清理失败不阻断删除，仅在响应中回报 vector_removed / bm25_removed / file_removed。
    """
    kb = _get_kb_or_404(db, kb_id)
    name = kb.name

    vector_removed = True
    try:
        QdrantService().delete_by_kb_id(kb_id)
    except Exception:  # noqa: BLE001
        vector_removed = False
        logger.warning("删除知识库向量失败 kb_id=%s", kb_id, exc_info=True)

    # ORM 级联（cascade=all, delete-orphan + FK ondelete=CASCADE）一并删除 documents -> chunks
    db.delete(kb)
    db.commit()

    bm25_removed = True
    try:
        clear_bm25_index(kb_id)
    except Exception:  # noqa: BLE001
        bm25_removed = False
        logger.warning("删除知识库 BM25 索引失败 kb_id=%s", kb_id, exc_info=True)

    file_removed = True
    try:
        remove_kb_dir(kb_id)
    except Exception:  # noqa: BLE001
        file_removed = False
        logger.warning("删除知识库上传目录失败 kb_id=%s", kb_id, exc_info=True)

    # 残留的 QA 缓存 key（qa:{kb_id}:*）因不再被读而自然过期，无需主动扫描
    index_status.clear_kb_status(kb_id)

    return {
        "detail": "知识库已删除",
        "id": kb_id,
        "name": name,
        "vector_removed": vector_removed,
        "bm25_removed": bm25_removed,
        "file_removed": file_removed,
    }


@router.post(
    "/{kb_id}/documents",
    response_model=DocumentOut,
    status_code=status.HTTP_201_CREATED,
    summary="上传文档",
)
async def upload_document(
    kb_id: int,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="PDF / TXT / Markdown（后者为 OCR 产物）文件"),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_active_user),
) -> DocumentOut:
    """上传文档到指定知识库，并异步触发入库流水线。

    流程：校验知识库存在 -> 类型/大小校验并落盘 -> 计算 hash 去重 -> 写入 documents 表
    -> 响应后由 BackgroundTasks 执行解析/清洗/切分/建库。
    .md 走 md_parser，能还原页码与标题层级（扫描版教材 OCR 产物的入库通道）。
    去重范围：同一知识库内相同 hash 视为重复，返回 409。
    重复时只在「本次落盘路径与已有记录不同」时才删副本：同名重复上传写回的是同一个
    路径，无条件删除会把已入库文档的原始文件清掉（后果：该文档再也无法重建索引）。
    上传后状态为 pending，处理完成后由流水线置为 completed/failed。
    """
    kb = _get_kb_or_404(db, kb_id)

    stored = await save_upload(kb.id, file)

    duplicate = (
        db.query(Document)
        .filter(Document.kb_id == kb.id, Document.hash == stored.hash)
        .first()
    )
    if duplicate is not None:
        if stored.rel_path != duplicate.path:
            remove_file(stored.rel_path)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"文件内容重复，已存在同名同内容文档 (id={duplicate.id}, filename={duplicate.filename})",
        )

    doc = Document(
        kb_id=kb.id,
        filename=stored.path.name,
        file_type=stored.file_type,
        size=stored.size,
        path=stored.rel_path,
        hash=stored.hash,
        status="pending",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    # 响应返回后异步执行：解析 -> 清洗 -> 切分 -> 入库 -> 向量建库
    background_tasks.add_task(process_document, doc.id)
    return DocumentOut.model_validate(doc)


@router.get("/{kb_id}/documents", response_model=list[DocumentOut], summary="文档列表")
def list_documents(
    kb_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_active_user),
) -> list[DocumentOut]:
    """返回指定知识库下的全部文档（按创建时间倒序），含处理状态（pending/processing/completed/failed）。"""
    _get_kb_or_404(db, kb_id)
    docs = (
        db.query(Document)
        .filter(Document.kb_id == kb_id)
        .order_by(Document.created_at.desc())
        .all()
    )
    return [DocumentOut.model_validate(d) for d in docs]


@router.post("/{kb_id}/reindex", response_model=ReindexStart, summary="重建向量索引")
def reindex_kb(
    kb_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_active_user),
) -> ReindexStart:
    """重建知识库向量索引：删旧向量 -> 重新编码写入（异步）。

    立即返回 pending，实际进度由 GET /api/kb/{kb_id}/reindex/status 查询。
    """
    _get_kb_or_404(db, kb_id)
    index_status.set_kb_status(kb_id, index_status.PENDING)
    background_tasks.add_task(reindex_kb_task, kb_id)
    return ReindexStart(detail="重建索引任务已启动", kb_id=kb_id, state=index_status.PENDING)


@router.get("/{kb_id}/reindex/status", response_model=ReindexStatusOut, summary="查询重建索引状态")
def get_reindex_status(
    kb_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_active_user),
) -> ReindexStatusOut:
    """从 Redis 读取知识库重建索引状态（无记录时 state=unknown）。"""
    _get_kb_or_404(db, kb_id)
    st = index_status.get_kb_status(kb_id) or {}
    return ReindexStatusOut(
        kb_id=kb_id,
        state=st.get("state", index_status.UNKNOWN),
        total_vectors=st.get("total_vectors"),
        doc_count=st.get("doc_count"),
        error=st.get("error"),
        updated_at=st.get("updated_at"),
    )
