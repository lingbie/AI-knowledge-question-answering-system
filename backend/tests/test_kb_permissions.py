"""知识库归属权限测试（缺陷修复：原「权限区分」只做在会话/反馈层，知识库与文档无任何归属隔离）

覆盖：
1. can_manage_kb 纯函数语义：创建者本人 / 他人 / 管理员 / 无主库四种组合
2. 建库记录 owner_id，且响应 manageable=True
3. 非创建者的写操作一律 403：删库、上传文档、删库内文档、重建索引
4. 创建者本人这些写操作可正常通过
5. 管理员对他人库的写操作放行（role=admin 优先于归属）
6. 无主库（owner_id=NULL）：学生 403、管理员放行
7. manageable 标志：列表/详情对创建者、他人、管理员分别给出正确值
8. 读操作不受归属限制（未引入可见性字段，检索只读）：他人可看详情与文档列表
9. 不存在的知识库仍先返回 404（权限判定不掩盖资源缺失）

上传用例把 process_document 置为空操作，避免触发真实解析与 embedding；
删库/删文档的外部资源清理（Qdrant / BM25 / 物理文件）本身失败不阻断，无需 Redis 之外的依赖。
运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_kb_permissions.py -v -s
"""
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text as sql_text

from app.core.database import SessionLocal, engine
from app.core.dependencies import assert_kb_manageable, can_manage_kb
from app.core.security import create_access_token, hash_password
from app.main import app
from app.models import Document, KnowledgeBase, User
from app.api import kb as kb_api

client = TestClient(app)
PASSWORD = "kb-perm-pw"


def _mysql_available() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(sql_text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


requires_mysql = pytest.mark.skipif(not _mysql_available(), reason="权限用例需 MySQL")


def _hdr(user: User) -> dict:
    return {"Authorization": f"Bearer {create_access_token(user.id, {'role': user.role})}"}


class Ctx:
    """测试上下文：临时用户 + 其 token + 建库助手（创建的库一律先登记再断言，保证异常也能清理）。"""

    def __init__(self, db, reap):
        self.reap = reap
        self.db = db

    def new_kb(self, owner: User, *, name: str | None = None,
               owner_id: int | None = ...) -> KnowledgeBase:
        kb = KnowledgeBase(
            name=name or f"perm_{uuid.uuid4().hex[:10]}",
            description="权限测试库",
            owner_id=owner.id if owner_id is ... else owner_id,
        )
        self.db.add(kb)
        self.db.commit()
        self.db.refresh(kb)
        self.reap["kb"].append(kb.id)  # 先登记，后续断言失败也不会残留
        return kb

    def new_doc(self, kb: KnowledgeBase, *, name: str = "perm.txt") -> Document:
        doc = Document(
            kb_id=kb.id, filename=name, file_type="txt", size=12,
            path=f"data/raw/{kb.id}/{name}", hash=uuid.uuid4().hex, status="completed",
        )
        self.db.add(doc)
        self.db.commit()
        self.db.refresh(doc)
        self.reap["doc"].append(doc.id)
        return doc


@pytest.fixture()
def reap():
    """按 文档 -> 知识库 -> 用户 的顺序分次提交删除，避免同一次 flush 中层级联与显式删除重叠。"""
    created: dict = {"kb": [], "doc": [], "user": []}
    yield created
    db = SessionLocal()
    try:
        for did in created["doc"]:
            obj = db.get(Document, did)
            if obj is not None:
                db.delete(obj)
        db.commit()
        for kid in created["kb"]:
            obj = db.get(KnowledgeBase, kid)
            if obj is not None:
                db.delete(obj)
        db.commit()
        for uid in created["user"]:
            obj = db.get(User, uid)
            if obj is not None:
                db.delete(obj)
        db.commit()
    finally:
        db.close()


@pytest.fixture()
def ctx(reap):
    """建两个学生（owner / 他人）、一个管理员，均为临时账号。"""
    db = SessionLocal()
    try:
        users = {}
        for key, role in (("owner", "student"), ("other", "student"), ("admin", "admin")):
            user = User(
                username=f"perm_{key}_{uuid.uuid4().hex[:8]}",
                password_hash=hash_password(PASSWORD),
                role=role,
                status="active",
            )
            db.add(user)
            db.commit()
            db.refresh(user)
            reap["user"].append(user.id)
            users[key] = user
        yield Ctx(db, reap), users
    finally:
        db.close()


# ---------------- 1. can_manage_kb 纯函数语义 ----------------

def test_can_manage_kb_pure_semantics():
    """不触库校验四条规则：本人是、他人否、管理员恒是、无主库只归管理员。"""
    owner = User(id=101, role="student", status="active")
    other = User(id=102, role="student", status="active")
    boss = User(id=103, role="admin", status="active")

    mine = KnowledgeBase(id=1, name="mine", owner_id=101)
    orphan = KnowledgeBase(id=2, name="orphan", owner_id=None)

    assert can_manage_kb(mine, owner) is True, "创建者应可管理自己的库"
    assert can_manage_kb(mine, other) is False, "他人不应可管理"
    assert can_manage_kb(mine, boss) is True, "管理员应无视归属放行"
    assert can_manage_kb(orphan, owner) is False, "无主库不归任何学生（含 id 相同的学生）"
    assert can_manage_kb(orphan, boss) is True, "无主库应由管理员接管"

    with pytest.raises(Exception) as exc:
        assert_kb_manageable(mine, other)
    assert exc.value.status_code == 403, "越权应抛 403 而非 404"


# ---------------- 2. 建库记录归属 ----------------

@requires_mysql
def test_create_kb_records_owner_and_manageable(ctx):
    c, users = ctx
    res = client.post(
        "/api/kb", json={"name": f"perm_own_{uuid.uuid4().hex[:8]}"},
        headers=_hdr(users["owner"]),
    )
    assert res.status_code == 201, res.text
    body = res.json()
    c.reap["kb"].append(body["id"])

    assert body["owner_id"] == users["owner"].id, "建库应把 owner_id 记为当前用户"
    assert body["manageable"] is True, "创建者视角下自己的库应可管理"

    db = SessionLocal()
    try:
        kb = db.get(KnowledgeBase, body["id"])
        assert kb is not None and kb.owner_id == users["owner"].id
    finally:
        db.close()


# ---------------- 3. 非创建者写操作全部 403 ----------------

@requires_mysql
def test_non_owner_write_operations_are_forbidden(ctx, monkeypatch):
    c, users = ctx
    kb = c.new_kb(users["owner"])
    doc = c.new_doc(kb)
    other = _hdr(users["other"])
    monkeypatch.setattr(kb_api, "process_document", lambda *a: None)  # 签名含新增的 operator_id

    res = client.delete(f"/api/kb/{kb.id}", headers=other)
    assert res.status_code == 403, f"删他人库应 403，实际 {res.status_code}: {res.text}"
    assert kb.id in c.reap["kb"], "被拒的删除不应生效，库仍需被清理"

    res = client.post(
        f"/api/kb/{kb.id}/documents",
        files={"file": ("injected.txt", b"hello kb", "text/plain")},
        headers=other,
    )
    assert res.status_code == 403, "向他人库上传应 403"

    res = client.post(f"/api/kb/{kb.id}/reindex", headers=other)
    assert res.status_code == 403, "对他人库重建索引应 403"

    res = client.delete(f"/api/documents/{doc.id}", headers=other)
    assert res.status_code == 403, "删除他人库内文档应 403"

    db = SessionLocal()
    try:
        assert db.get(KnowledgeBase, kb.id) is not None, "越权请求不得产生实际删除"
        assert db.get(Document, doc.id) is not None
    finally:
        db.close()


# ---------------- 4. 创建者本人可管理 ----------------

@requires_mysql
def test_owner_can_perform_write_operations(ctx, monkeypatch):
    c, users = ctx
    kb = c.new_kb(users["owner"])
    doc = c.new_doc(kb)
    own = _hdr(users["owner"])
    monkeypatch.setattr(kb_api, "process_document", lambda *a: None)  # 签名含新增的 operator_id
    monkeypatch.setattr(kb_api, "reindex_kb_task", lambda *a: None)  # 签名含新增的 operator_id

    res = client.post(
        f"/api/kb/{kb.id}/documents",
        files={"file": (f"own_{uuid.uuid4().hex[:6]}.txt", b"owner upload", "text/plain")},
        headers=own,
    )
    assert res.status_code == 201, f"本人上传应 201，实际 {res.status_code}: {res.text}"
    new_doc_id = res.json()["id"]
    c.reap["doc"].append(new_doc_id)

    res = client.post(f"/api/kb/{kb.id}/reindex", headers=own)
    assert res.status_code == 200, f"本人重建索引应 200，实际 {res.status_code}: {res.text}"

    res = client.delete(f"/api/documents/{new_doc_id}", headers=own)
    assert res.status_code == 200, f"本人删除文档应 200，实际 {res.status_code}: {res.text}"

    # 删掉自己刚建的库：API 删除成功后从清理登记中移除，顺带验证删除链路可用
    res = client.delete(f"/api/kb/{kb.id}", headers=own)
    assert res.status_code == 200, f"本人删库应 200，实际 {res.status_code}: {res.text}"
    c.reap["kb"].remove(kb.id)


# ---------------- 5. 管理员放行他人库 ----------------

@requires_mysql
def test_admin_can_manage_others_kb(ctx, monkeypatch):
    c, users = ctx
    kb = c.new_kb(users["owner"])
    monkeypatch.setattr(kb_api, "reindex_kb_task", lambda *a: None)  # 签名含新增的 operator_id

    res = client.post(f"/api/kb/{kb.id}/reindex", headers=_hdr(users["admin"]))
    assert res.status_code == 200, f"管理员对他人库重建索引应放行，实际 {res.text}"

    res = client.delete(f"/api/kb/{kb.id}", headers=_hdr(users["admin"]))
    assert res.status_code == 200, f"管理员删除他人库应放行，实际 {res.text}"
    c.reap["kb"].remove(kb.id)


# ---------------- 6. 无主库只归管理员 ----------------

@requires_mysql
def test_orphan_kb_is_admin_only(ctx, monkeypatch):
    c, users = ctx
    kb = c.new_kb(users["owner"], owner_id=None)  # 模拟建库者已注销
    monkeypatch.setattr(kb_api, "reindex_kb_task", lambda *a: None)  # 签名含新增的 operator_id

    res = client.post(f"/api/kb/{kb.id}/reindex", headers=_hdr(users["owner"]))
    assert res.status_code == 403, "无主库不得被普通学生管理（即便其本人建的同名库）"

    res = client.delete(f"/api/kb/{kb.id}", headers=_hdr(users["other"]))
    assert res.status_code == 403, "无主库对学生一律 403"

    res = client.post(f"/api/kb/{kb.id}/reindex", headers=_hdr(users["admin"]))
    assert res.status_code == 200, f"无主库管理员应可管理，实际 {res.text}"


# ---------------- 7. manageable 标志 ----------------

@requires_mysql
def test_manageable_flag_in_list_and_detail(ctx):
    c, users = ctx
    mine = c.new_kb(users["owner"])
    theirs = c.new_kb(users["other"])

    db = SessionLocal()
    try:
        mine_name, theirs_name = mine.name, theirs.name
    finally:
        db.close()

    def _flags(headers):
        res = client.get("/api/kb", headers=headers)
        assert res.status_code == 200, res.text
        by_name = {k["name"]: k for k in res.json()}
        return by_name[mine_name]["manageable"], by_name[theirs_name]["manageable"]

    assert _flags(_hdr(users["owner"])) == (True, False), "创建者只能管理自己的库"
    assert _flags(_hdr(users["other"])) == (False, True), "他人视角应互换"
    assert _flags(_hdr(users["admin"])) == (True, True), "管理员对全部库可管理"

    res = client.get(f"/api/kb/{mine.id}", headers=_hdr(users["other"]))
    assert res.status_code == 200 and res.json()["manageable"] is False, "详情同样按当前用户计算 manageable"


# ---------------- 8. 读操作不受归属限制 ----------------

@requires_mysql
def test_read_operations_visible_to_all_logged_in_users(ctx):
    c, users = ctx
    kb = c.new_kb(users["owner"])
    doc = c.new_doc(kb)
    other = _hdr(users["other"])

    res = client.get(f"/api/kb/{kb.id}", headers=other)
    assert res.status_code == 200, "知识库详情对所有登录用户开放（尚未引入可见性字段）"

    res = client.get(f"/api/kb/{kb.id}/documents", headers=other)
    assert res.status_code == 200, "文档列表对所有登录用户开放"
    assert any(d["id"] == doc.id for d in res.json())

    res = client.get(f"/api/kb/{kb.id}/reindex/status", headers=other)
    assert res.status_code == 200, "索引状态查询属只读操作，不应受归属限制"

    res = client.get(f"/api/documents/{doc.id}", headers=other)
    assert res.status_code == 200, "单文档状态查询属只读操作"


# ---------------- 9. 404 优先于 403 ----------------

@requires_mysql
def test_missing_kb_returns_404_before_permission_check(ctx):
    _, users = ctx
    other = _hdr(users["other"])
    ghost = 999_999_999

    res = client.delete(f"/api/kb/{ghost}", headers=other)
    assert res.status_code == 404, f"不存在的库应 404 而非 403，实际 {res.status_code}"

    res = client.post(f"/api/kb/{ghost}/reindex", headers=other)
    assert res.status_code == 404, "写接口应先确认资源存在再做归属判定"

    res = client.get("/api/kb", headers={"Authorization": "Bearer not-a-token"})
    assert res.status_code == 401, "非法 token 仍应 401"
