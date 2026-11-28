"""多租户与知识库权限隔离测试（加分项 6：手机号账号 + 公共/私有知识库）

覆盖：
1. can_view_kb 纯函数语义：public 全员可读 / private 仅创建者与管理员 / 403 断言
2. 注册接口：成功注册即签发 JWT（角色恒 student）；手机号/用户名重复 409；非法手机号 422
3. 登录双通道：手机号登录、用户名登录、account 字段别名、错误密码 401
4. 可见性矩阵（API）：私有库对他人 403（详情/文档/版本/索引状态），创建者与管理员 200；
   列表按可见范围过滤（他人看不到私有库）
5. 建库可见性收敛：普通用户传 public 被收敛为 private；管理员可建 public
6. 范围收敛纯函数：get_public_kb_ids / get_visible_kb_ids
7. 关键安全用例：「全部知识库」模式（kb_id=None）检索范围收敛为公共库——私有库不可被跨库召回；
   空范围（[]）直接返回空结果；普通用户私有库显式选中时可正常检索（can_view_kb 放行）

上传/建库用例通过 ORM 直建（不触发真实解析与 embedding），检索用例 monkeypatch retrieve
捕获范围参数，不做真实向量召回。运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_multi_tenant.py -v
"""
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text as sql_text

from app.core.database import SessionLocal, engine
from app.core.dependencies import (
    assert_kb_visible,
    can_view_kb,
    get_public_kb_ids,
    get_visible_kb_ids,
)
from app.core.security import create_access_token, hash_password
from app.main import app
from app.models import KnowledgeBase, User
from app.api import kb as kb_api

client = TestClient(app)
PASSWORD = "mt-pw-123456"


def _mysql_available() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(sql_text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


requires_mysql = pytest.mark.skipif(not _mysql_available(), reason="多租户用例需 MySQL")


def _hdr(user: User) -> dict:
    return {"Authorization": f"Bearer {create_access_token(user.id, {'role': user.role})}"}


def _uniq(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@pytest.fixture()
def reap():
    """按 知识库 -> 用户 的顺序清理（ORM 直建与 API 建库都先登记再断言）。"""
    created: dict = {"kb": [], "user": []}
    yield created
    db = SessionLocal()
    try:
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
def users(reap):
    """建 owner / other 两个学生、一个管理员，均为临时账号。"""
    db = SessionLocal()
    out = {}
    try:
        for key, role in (("owner", "student"), ("other", "student"), ("admin", "admin")):
            user = User(
                username=_uniq(f"mt_{key}"),
                password_hash=hash_password(PASSWORD),
                role=role,
                status="active",
            )
            db.add(user)
            db.commit()
            db.refresh(user)
            reap["user"].append(user.id)
            out[key] = user
        yield out
    finally:
        db.close()


# ---------------- 1. can_view_kb 纯函数语义 ----------------

def test_can_view_kb_pure_semantics():
    """public 全员可读；private 仅创建者与管理员；越权 assert 抛 403。"""
    owner = User(id=201, role="student", status="active")
    other = User(id=202, role="student", status="active")
    boss = User(id=203, role="admin", status="active")

    pub = KnowledgeBase(id=1, name="pub", owner_id=201, visibility="public")
    priv = KnowledgeBase(id=2, name="priv", owner_id=201, visibility="private")
    orphan_priv = KnowledgeBase(id=3, name="orphan", owner_id=None, visibility="private")

    assert can_view_kb(pub, owner) and can_view_kb(pub, other) and can_view_kb(pub, boss)
    assert can_view_kb(priv, owner) is True, "私有库创建者本人可见"
    assert can_view_kb(priv, other) is False, "私有库对他人不可见"
    assert can_view_kb(priv, boss) is True, "管理员可见一切"
    assert can_view_kb(orphan_priv, other) is False, "无主私有库对学生不可见"
    assert can_view_kb(orphan_priv, boss) is True

    with pytest.raises(Exception) as exc:
        assert_kb_visible(priv, other)
    assert exc.value.status_code == 403


# ---------------- 2. 注册接口 ----------------

@requires_mysql
def test_register_success_and_role_student(reap):
    phone = f"138{uuid.uuid4().int % 10**8:08d}"
    uname = _uniq("mt_reg")
    res = client.post(
        "/api/auth/register",
        json={"phone": phone, "username": uname, "password": PASSWORD},
    )
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["access_token"] and body["token_type"] == "bearer"
    assert body["user"]["username"] == uname
    assert body["user"]["phone"] == phone
    assert body["user"]["role"] == "student", "注册账号角色恒为 student"

    # 记录清理（注册即建用户）
    token = body["access_token"]
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    reap["user"].append(me.json()["id"])


@requires_mysql
def test_register_duplicate_phone_and_username(reap):
    phone = f"139{uuid.uuid4().int % 10**8:08d}"
    uname = _uniq("mt_dup")
    payload = {"phone": phone, "username": uname, "password": PASSWORD}
    first = client.post("/api/auth/register", json=payload)
    assert first.status_code == 201, first.text
    me = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {first.json()['access_token']}"},
    )
    reap["user"].append(me.json()["id"])

    dup_phone = client.post(
        "/api/auth/register",
        json={"phone": phone, "username": _uniq("mt_other"), "password": PASSWORD},
    )
    assert dup_phone.status_code == 409, "重复手机号应 409"

    dup_name = client.post(
        "/api/auth/register",
        json={"phone": f"137{uuid.uuid4().int % 10**8:08d}", "username": uname, "password": PASSWORD},
    )
    assert dup_name.status_code == 409, "重复用户名应 409"

    bad = client.post(
        "/api/auth/register",
        json={"phone": "12345", "username": _uniq("mt_bad"), "password": PASSWORD},
    )
    assert bad.status_code == 422, "非法手机号应 422"


# ---------------- 3. 登录双通道 ----------------

@requires_mysql
def test_login_dual_channel_phone_and_username(reap):
    """手机号注册后：手机号、用户名均可登录；account 字段别名兼容；错密码 401。"""
    phone = f"136{uuid.uuid4().int % 10**8:08d}"
    uname = _uniq("mt_login")
    reg = client.post(
        "/api/auth/register",
        json={"phone": phone, "username": uname, "password": PASSWORD},
    )
    assert reg.status_code == 201
    me = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {reg.json()['access_token']}"},
    )
    reap["user"].append(me.json()["id"])

    by_phone = client.post("/api/auth/login", json={"username": phone, "password": PASSWORD})
    assert by_phone.status_code == 200, f"手机号登录应成功：{by_phone.text}"
    assert by_phone.json()["user"]["id"] == me.json()["id"]

    by_phone_alias = client.post("/api/auth/login", json={"account": phone, "password": PASSWORD})
    assert by_phone_alias.status_code == 200, "account 字段别名应兼容"

    by_name = client.post("/api/auth/login", json={"username": uname, "password": PASSWORD})
    assert by_name.status_code == 200, f"用户名登录应成功：{by_name.text}"

    wrong = client.post("/api/auth/login", json={"username": phone, "password": "wrong-pw"})
    assert wrong.status_code == 401, "错误密码应 401"

    ghost = client.post("/api/auth/login", json={"username": _uniq("mt_ghost"), "password": PASSWORD})
    assert ghost.status_code == 401, "不存在的账号应 401"


# ---------------- 4. 可见性矩阵（API） ----------------

def _new_kb_via_api(headers, *, visibility=None):
    payload = {"name": _uniq("mt_kb"), "description": "多租户测试库"}
    if visibility is not None:
        payload["visibility"] = visibility
    res = client.post("/api/kb", json=payload, headers=headers)
    assert res.status_code == 201, res.text
    return res.json()


@requires_mysql
def test_private_kb_visibility_matrix(users, reap):
    """私有库：他人列表不可见 + 详情/文档/版本/索引状态 403；创建者与管理员 200。"""
    owner_h, other_h, admin_h = _hdr(users["owner"]), _hdr(users["other"]), _hdr(users["admin"])
    kb = _new_kb_via_api(owner_h, visibility="private")
    reap["kb"].append(kb["id"])
    assert kb["visibility"] == "private"

    # 列表可见范围：他人不含私有库，owner/admin 含
    for header, expect in ((owner_h, True), (admin_h, True), (other_h, False)):
        names = [k["name"] for k in client.get("/api/kb", headers=header).json()]
        assert (kb["name"] in names) is expect, f"列表可见性错误（expect={expect}）"

    assert client.get(f"/api/kb/{kb['id']}", headers=other_h).status_code == 403
    assert client.get(f"/api/kb/{kb['id']}", headers=owner_h).status_code == 200
    assert client.get(f"/api/kb/{kb['id']}", headers=admin_h).status_code == 200

    for path in (f"/api/kb/{kb['id']}/documents", f"/api/kb/{kb['id']}/versions", f"/api/kb/{kb['id']}/reindex/status"):
        res = client.get(path, headers=other_h)
        assert res.status_code == 403, f"私有库 {path} 对他人应 403，实际 {res.status_code}"


@requires_mysql
def test_public_kb_readable_by_all(users, reap):
    """管理员建公共库：他人可读详情/文档列表，且出现在他人列表中。"""
    admin_h, other_h = _hdr(users["admin"]), _hdr(users["other"])
    kb = _new_kb_via_api(admin_h, visibility="public")
    reap["kb"].append(kb["id"])
    assert kb["visibility"] == "public"

    names = [k["name"] for k in client.get("/api/kb", headers=other_h).json()]
    assert kb["name"] in names, "公共库应出现在他人列表中"
    assert client.get(f"/api/kb/{kb['id']}", headers=other_h).status_code == 200
    assert client.get(f"/api/kb/{kb['id']}/documents", headers=other_h).status_code == 200


# ---------------- 5. 建库可见性收敛 ----------------

@requires_mysql
def test_student_cannot_create_public_kb(users, reap):
    """普通用户传 public 被服务端收敛为 private（防误开公共库）。"""
    kb = _new_kb_via_api(_hdr(users["owner"]), visibility="public")
    reap["kb"].append(kb["id"])
    assert kb["visibility"] == "private", "普通用户建库应收敛为 private"

    names = [k["name"] for k in client.get("/api/kb", headers=_hdr(users["other"])).json()]
    assert kb["name"] not in names, "收敛后的私有库不应出现在他人列表"


# ---------------- 6. 范围收敛纯函数 ----------------

@requires_mysql
def test_public_and_visible_kb_ids(users, reap):
    owner = users["owner"]
    priv = KnowledgeBase(
        name=_uniq("mt_scope"), owner_id=owner.id, visibility="private", status="active", version=1,
    )
    db = SessionLocal()
    try:
        db.add(priv)
        db.commit()
        db.refresh(priv)
        reap["kb"].append(priv.id)

        public_ids = get_public_kb_ids(db)
        visible_ids = get_visible_kb_ids(db, owner)
        other_visible = get_visible_kb_ids(db, users["other"])
        admin_visible = get_visible_kb_ids(db, users["admin"])

        assert priv.id not in public_ids, "私有库不在公共库范围内"
        assert priv.id in visible_ids, "本人私有库在可见范围内"
        assert priv.id not in other_visible, "他人私有库不在他人可见范围"
        assert priv.id in admin_visible, "管理员可见全部库"
    finally:
        db.close()


# ---------------- 7. 关键安全用例：「全部」模式不召回私有库 ----------------

class _CaptureRetrieve:
    """替换 rag_service.retrieve / stream_service.retrieve，捕获 kb_id 范围参数。"""

    def __init__(self):
        self.captured = []

    def __call__(self, query, kb_id=None, **kwargs):
        self.captured.append(kb_id)
        from app.services.retrieval.retrieval_pipeline import RetrievalResult
        return RetrievalResult()  # 无召回 -> 走拒答分支，无需真实 LLM


@requires_mysql
def test_all_kb_mode_excludes_private_kb(users, reap, monkeypatch):
    """generate_answer(kb_id=None) 必须把范围收敛为公共库：私有库 id 不得出现在检索范围中。"""
    import app.services.rag.rag_service as rag_service

    owner = users["owner"]
    priv = KnowledgeBase(
        name=_uniq("mt_priv"), owner_id=owner.id, visibility="private", status="active", version=1,
    )
    db = SessionLocal()
    try:
        db.add(priv)
        db.commit()
        db.refresh(priv)
        reap["kb"].append(priv.id)

        cap = _CaptureRetrieve()
        monkeypatch.setattr(rag_service, "retrieve", cap)
        result = rag_service.generate_answer("私有库泄漏测试", None, db=db, llm=None)

        assert result.refused is True, "无召回应走拒答"
        assert cap.captured, "retrieve 应被调用一次"
        scope = cap.captured[0]
        assert isinstance(scope, list), "「全部」模式应以 list 范围调用检索"
        assert priv.id not in scope, "私有库不得进入「全部」检索范围（跨租户泄漏）"
    finally:
        db.close()


@requires_mysql
def test_stream_all_kb_mode_excludes_private_kb(users, reap, monkeypatch):
    """SSE 流式同语义：answer_stream(kb_id=None) 收敛为公共库范围。"""
    import app.services.rag.stream_service as stream_service

    owner = users["owner"]
    priv = KnowledgeBase(
        name=_uniq("mt_priv2"), owner_id=owner.id, visibility="private", status="active", version=1,
    )
    db = SessionLocal()
    try:
        db.add(priv)
        db.commit()
        db.refresh(priv)
        reap["kb"].append(priv.id)

        cap = _CaptureRetrieve()
        monkeypatch.setattr(stream_service, "retrieve", cap)
        events = list(
            stream_service.answer_stream("流式私有库泄漏测试", None, db=db, llm=None)
        )
        kinds = [e.get("event") for e in events]
        assert "done" in kinds, "流式应正常收尾（拒答）"
        scope = cap.captured[0]
        assert isinstance(scope, list) and priv.id not in scope, "SSE「全部」范围不得包含私有库"
    finally:
        db.close()


@requires_mysql
def test_owner_explicit_private_kb_selection_allowed(users, reap, monkeypatch):
    """创建者显式选中自己的私有库（kb_ids=[id]）可正常进入检索；范围单库传递。"""
    import app.services.rag.rag_service as rag_service

    owner = users["owner"]
    priv = KnowledgeBase(
        name=_uniq("mt_own"), owner_id=owner.id, visibility="private", status="active", version=1,
    )
    db = SessionLocal()
    try:
        db.add(priv)
        db.commit()
        db.refresh(priv)
        reap["kb"].append(priv.id)

        cap = _CaptureRetrieve()
        monkeypatch.setattr(rag_service, "retrieve", cap)
        rag_service.generate_answer("查我的私有库", [priv.id], db=db, llm=None)
        assert cap.captured[0] == [priv.id], "显式单库选中应原样传递范围"
    finally:
        db.close()


def test_empty_scope_returns_no_hits(monkeypatch):
    """空范围（无可见库，[]）直接返回空，不触底层召回。"""
    from app.services.retrieval import hybrid_search as hs

    def _boom(*a, **kw):
        raise AssertionError("空范围不应触发 Dense 召回")

    class _BoomRetriever:
        def search(self, *a, **kw):
            raise AssertionError("空范围不应触发 Dense 召回")

    monkeypatch.setattr(hs, "dense_search", _boom)
    monkeypatch.setattr(hs, "bm25_search", _boom)
    assert hs.hybrid_search("任意问题", kb_id=[], dense_retriever=_BoomRetriever()) == []
