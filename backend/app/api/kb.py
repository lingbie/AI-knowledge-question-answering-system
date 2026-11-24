"""知识库路由

POST /api/kb                    ：创建知识库（记录 owner_id = 当前用户；普通用户恒 private，仅管理员可建 public）
GET  /api/kb                    ：知识库列表（仅返回当前用户可见：public + 本人私有，管理员全部可见）
GET  /api/kb/{kb_id}            ：知识库详情（私有库非创建者访问 403）
DELETE /api/kb/{kb_id}          ：删除知识库（仅创建者/管理员；向量 + BM25 + 文档/切片 + 物理目录 + Redis 状态）
POST /api/kb/{kb_id}/documents  ：上传文档（仅创建者/管理员；类型/大小校验、hash 去重、落盘）
GET  /api/kb/{kb_id}/documents  ：文档列表（含处理状态，供前端知识库管理页轮询；私有库不可见者 403）
GET  /api/kb/{kb_id}/versions   ：版本流水（谁在何时因何把库从 vN 推到 vN+1，倒序分页）

权限（多租户隔离，加分项 6）：写操作一律过 assert_kb_manageable；读操作过 assert_kb_visible——
public 库对所有登录用户可读，private 库仅创建者与管理员可见。
版本流水：递增由 versioning.bump_version 统一完成（入库/删文档/重建索引），写入失败只告警不阻断主链路。
"""
import logging
import time

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.dependencies import (
    assert_kb_manageable,
    assert_kb_visible,
    can_manage_kb,
    get_current_active_user,
)
from app.models import Document, KbVersionLog, KnowledgeBase, User
from app.schemas.kb import (
    VERSION_ACTION_TEXT,
    DocumentOut,
    KBCreate,
    KBOut,
    KBVersionOut,
    ReindexStart,
    ReindexStatusOut,
)
from app.services.ingestion.pipeline import process_document, reindex_kb_task
from app.services.ingestion.storage import remove_file, remove_kb_dir, save_upload
from app.services.ingestion.versioning import log_creation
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


def _kb_to_out(
    kb: KnowledgeBase,
    doc_count: int,
    user: User,
    owner_username: str | None = None,
) -> KBOut:
    out = KBOut.model_validate(kb)
    out.document_count = doc_count
    out.manageable = can_manage_kb(kb, user)
    out.owner_username = owner_username
    return out


def _owner_usernames(db: Session, kbs: list[KnowledgeBase]) -> dict[int, str]:
    """批量解析 owner_id -> username（供列表/详情显示创建者；无主库返回空映射）"""
    owner_ids = {kb.owner_id for kb in kbs if kb.owner_id is not None}
    if not owner_ids:
        return {}
    rows = db.query(User.id, User.username).filter(User.id.in_(owner_ids)).all()
    return {uid: uname for uid, uname in rows}


@router.post("", response_model=KBOut, status_code=status.HTTP_201_CREATED, summary="创建知识库")
def create_kb(
    payload: KBCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> KBOut:
    """创建知识库。名称在同一创建者内唯一，重名返回 409（不同用户之间可重名）。

    可见性（多租户隔离）：默认 private；仅管理员可建 public，
    普通用户即使传 public 也收敛为 private（防止误开公共库）。
    """
    exists = (
        db.query(KnowledgeBase)
        .filter(
            KnowledgeBase.name == payload.name,
            KnowledgeBase.owner_id == current_user.id,
        )
        .first()
    )
    if exists is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"你已存在同名知识库：{payload.name}",
        )

    # 普通用户恒 private；管理员按传参建 public/private
    effective_visibility = payload.visibility if current_user.role == "admin" else "private"
    kb = KnowledgeBase(
        name=payload.name,
        description=payload.description,
        owner_id=current_user.id,
        visibility=effective_visibility,
    )
    db.add(kb)
    db.commit()
    db.refresh(kb)
    # 建库基线流水（v0 -> v1），使版本历史有起点；写入失败不影响建库
    log_creation(db, kb.id, operator_id=current_user.id, name=kb.name)
    return _kb_to_out(kb, 0, current_user, owner_username=current_user.username)


@router.get("", response_model=list[KBOut], summary="知识库列表")
def list_kb(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> list[KBOut]:
    """返回当前用户可见的知识库及其文档数量，按创建时间倒序。

    可见范围：public + 本人私有库；管理员可见全部（含他人私有库）。
    """
    doc_count_subq = (
        select(func.count(Document.id))
        .where(Document.kb_id == KnowledgeBase.id)
        .correlate(KnowledgeBase)
        .scalar_subquery()
    )
    query = db.query(KnowledgeBase, doc_count_subq.label("doc_count"))
    if current_user.role != "admin":
        query = query.filter(
            or_(
                KnowledgeBase.visibility == "public",
                KnowledgeBase.owner_id == current_user.id,
            )
        )
    rows = query.order_by(KnowledgeBase.created_at.desc()).all()
    kbs = [kb for kb, _ in rows]
    owner_names = _owner_usernames(db, kbs)
    return [
        _kb_to_out(kb, doc_count, current_user, owner_username=owner_names.get(kb.owner_id))
        for kb, doc_count in rows
    ]


@router.get("/{kb_id}", response_model=KBOut, summary="知识库详情")
def get_kb(
    kb_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> KBOut:
    kb = _get_kb_or_404(db, kb_id)
    assert_kb_visible(kb, current_user)
    doc_count = db.query(func.count(Document.id)).filter(Document.kb_id == kb_id).scalar()
    owner_names = _owner_usernames(db, [kb])
    return _kb_to_out(kb, doc_count, current_user, owner_username=owner_names.get(kb.owner_id))


@router.delete("/{kb_id}", summary="删除知识库")
def delete_kb(
    kb_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> dict:
    """删除知识库及其全部派生数据（不可恢复）。

    顺序：先清 Qdrant 向量（库还在时可按 kb_id 定位，残留向量会被检索到）
    -> ORM 级联删 documents/chunks（会话由 DB 层 FK ondelete=CASCADE 清理）
    -> 删 BM25 pkl 与内存缓存 -> 删上传目录 data/raw/{kb_id} -> 清 Redis 索引状态。
    外部资源清理失败不阻断删除，仅在响应中回报 vector_removed / bm25_removed / file_removed。
    """
    kb = _get_kb_or_404(db, kb_id)
    assert_kb_manageable(kb, current_user)
    name = kb.name

    vector_removed = True
    try:
        # 短重试 3 次：Qdrant 瞬时不可用时降低残留孤儿向量的概率
        for attempt in range(3):
            try:
                QdrantService().delete_by_kb_id(kb_id)
                break
            except Exception:  # noqa: BLE001
                if attempt == 2:
                    raise
                time.sleep(0.5)
    except Exception:  # noqa: BLE001
        vector_removed = False
        logger.warning(
            "删除知识库向量失败（已重试 3 次），存在孤儿向量，kb_id=%s 可按 payload.kb_id=%s 手工清理",
            kb_id, kb_id, exc_info=True,
        )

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
    current_user: User = Depends(get_current_active_user),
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
    assert_kb_manageable(kb, current_user)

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

    # 响应返回后异步执行：解析 -> 清洗 -> 切分 -> 入库 -> 向量建库（operator 用于版本流水归属）
    background_tasks.add_task(process_document, doc.id, current_user.id)
    return DocumentOut.model_validate(doc)


@router.get("/{kb_id}/documents", response_model=list[DocumentOut], summary="文档列表")
def list_documents(
    kb_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> list[DocumentOut]:
    """返回指定知识库下的全部文档（按创建时间倒序），含处理状态（pending/processing/completed/failed）。"""
    kb = _get_kb_or_404(db, kb_id)
    assert_kb_visible(kb, current_user)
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
    current_user: User = Depends(get_current_active_user),
) -> ReindexStart:
    """重建知识库向量索引：删旧向量 -> 重新编码写入（异步）。

    立即返回 pending，实际进度由 GET /api/kb/{kb_id}/reindex/status 查询。
    """
    kb = _get_kb_or_404(db, kb_id)
    assert_kb_manageable(kb, current_user)
    index_status.set_kb_status(kb_id, index_status.PENDING)
    background_tasks.add_task(reindex_kb_task, kb_id, current_user.id)
    return ReindexStart(detail="重建索引任务已启动", kb_id=kb_id, state=index_status.PENDING)


@router.get("/{kb_id}/versions", response_model=list[KBVersionOut], summary="版本流水")
def list_kb_versions(
    kb_id: int,
    limit: int = 50,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> list[KBVersionOut]:
    """返回知识库版本变更流水（按版本号倒序）。

    只读操作，可见性与详情/文档列表一致（public 全员可读，private 仅创建者与管理员）。
    limit 夹在 1..200，避免前端传大值把全量流水拉下来。
    操作者名称用一次 IN 查询补齐（不逐条查），已注销用户自然返回 None，前端降级显示“已注销”。
    """
    kb = _get_kb_or_404(db, kb_id)
    assert_kb_visible(kb, current_user)
    logs = (
        db.query(KbVersionLog)
        .filter(KbVersionLog.kb_id == kb_id)
        .order_by(KbVersionLog.version.desc())
        .limit(max(1, min(limit, 200)))
        .all()
    )
    op_ids = {lg.operator_id for lg in logs if lg.operator_id is not None}
    names = (
        dict(
            db.query(User.id, User.username).filter(User.id.in_(op_ids)).all()
        )
        if op_ids
        else {}
    )
    out: list[KBVersionOut] = []
    for lg in logs:
        item = KBVersionOut.model_validate(lg)
        item.action_text = VERSION_ACTION_TEXT.get(lg.action, lg.action)
        item.operator_name = names.get(lg.operator_id) if lg.operator_id else None
        out.append(item)
    return out


@router.get("/{kb_id}/reindex/status", response_model=ReindexStatusOut, summary="查询重建索引状态")
def get_reindex_status(
    kb_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> ReindexStatusOut:
    """从 Redis 读取知识库重建索引状态（无记录时 state=unknown）。"""
    kb = _get_kb_or_404(db, kb_id)
    assert_kb_visible(kb, current_user)
    st = index_status.get_kb_status(kb_id) or {}
    return ReindexStatusOut(
        kb_id=kb_id,
        state=st.get("state", index_status.UNKNOWN),
        total_vectors=st.get("total_vectors"),
        doc_count=st.get("doc_count"),
        error=st.get("error"),
        updated_at=st.get("updated_at"),
    )
