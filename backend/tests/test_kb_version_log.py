"""知识库版本流水测试（缺陷修复：「版本管理」原先只有用于缓存失效的整数，无任何可追溯记录）

覆盖：
1. bump_version / log_creation 的语义：版本递增 + 流水落库 + prev/version 对应 + 摘要截断
2. 版本冲突时优雅降级：唯一约束拦下后重试仍失败则返回 None，不抛异常、不留下半成品
3. 建库写基线流水（v0 -> v1，action=create，operator 为建库者）
4. 删除文档同时递增版本并写 document_delete 流水（文档已删，引用留空、摘要留文件名）
5. reindex_kb_task 重建成功后写 reindex 流水（BM25 / 向量阶段均 monkeypatch，不触外部服务）
6. GET /api/kb/{id}/versions：倒序、action_text、operator_name、limit、只读开放、404
7. 删知识库级联清掉其版本流水（FK ondelete=CASCADE），不残留无主流水

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_kb_version_log.py -v -s
"""
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text as sql_text

from app.core.database import SessionLocal, engine
from app.core.security import create_access_token, hash_password
from app.main import app
from app.models import Document, KbVersionLog, KnowledgeBase, User
from app.services.ingestion import pipeline, versioning
from app.services.retrieval import index_status

client = TestClient(app)
PASSWORD = "ver-pw"


def _mysql_available() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(sql_text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


requires_mysql = pytest.mark.skipif(not _mysql_available(), reason="版本流水用例需 MySQL")


def _hdr(uid: int) -> dict:
    """按用户 id 签发 token（避开 bcrypt 登录往返，权限链路已由 test_kb_permissions 覆盖）。"""
    return {"Authorization": f"Bearer {create_access_token(uid, {'role': 'student'})}"}


@pytest.fixture()
def reap():
    """文档 -> 知识库 -> 用户 分次提交删除（流水随库级联，无需单独登记）。"""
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
def user(reap):
    db = SessionLocal()
    try:
        u = User(
            username=f"ver_{uuid.uuid4().hex[:8]}",
            password_hash=hash_password(PASSWORD),
            role="student",
            status="active",
        )
        db.add(u)
        db.commit()
        db.refresh(u)
        reap["user"].append(u.id)
        uid, uname = u.id, u.username
    finally:
        db.close()
    return uid, uname


@pytest.fixture()
def kb_for_db(reap):
    """直接建一个 version=1 的测试库（不走 API，便于单测服务函数）。"""
    db = SessionLocal()
    try:
        kb = KnowledgeBase(name=f"ver_{uuid.uuid4().hex[:10]}", description="版本流水", owner_id=None)
        db.add(kb)
        db.commit()
        db.refresh(kb)
        kid = kb.id
        reap["kb"].append(kid)  # 先登记再断言
    finally:
        db.close()
    return kid


def _logs_of(kb_id):
    db = SessionLocal()
    try:
        return (
            db.query(KbVersionLog)
            .filter(KbVersionLog.kb_id == kb_id)
            .order_by(KbVersionLog.version.asc())
            .all()
        )
    finally:
        db.close()


def _version_of(kb_id):
    db = SessionLocal()
    try:
        kb = db.get(KnowledgeBase, kb_id)
        return None if kb is None else kb.version
    finally:
        db.close()


# ---------------- 1. bump_version 语义 ----------------

@requires_mysql
def test_bump_version_increments_and_logs(kb_for_db, user):
    uid, _ = user
    kb_id = kb_for_db
    assert _version_of(kb_id) == 1

    db = SessionLocal()
    try:
        new_v = versioning.bump_version(
            db, kb_id, action="document_add", detail="新增文档「a.txt」", operator_id=uid,
        )
    finally:
        db.close()

    assert new_v == 2, "应返回递增后的版本号"
    assert _version_of(kb_id) == 2
    logs = _logs_of(kb_id)
    assert len(logs) == 1
    lg = logs[0]
    assert (lg.version, lg.prev_version, lg.action) == (2, 1, "document_add")
    assert lg.operator_id == uid and lg.detail == "新增文档「a.txt」"
    assert lg.document_id is None, "未传 document_id 时留空"


@requires_mysql
def test_bump_version_truncates_long_detail(kb_for_db):
    kb_id = kb_for_db
    db = SessionLocal()
    try:
        versioning.bump_version(db, kb_id, action="reindex", detail="长" * 900)
    finally:
        db.close()
    assert len(_logs_of(kb_id)[0].detail) == versioning.DETAIL_MAX, "摘要应截断到列宽"


# ---------------- 2. 版本冲突时优雅降级 ----------------

@requires_mysql
def test_bump_version_conflict_degrades_without_raising(kb_for_db):
    """预占 (kb_id, 2) 流水：bump 撞唯一约束 -> 重试仍冲突 -> 返回 None 且版本不推进。"""
    kb_id = kb_for_db
    db = SessionLocal()
    try:
        db.add(KbVersionLog(kb_id=kb_id, version=2, prev_version=1, action="reindex", detail="占位"))
        db.commit()
    finally:
        db.close()

    db = SessionLocal()
    try:
        assert versioning.bump_version(db, kb_id, action="document_add") is None, "冲突不应抛异常"
    finally:
        db.close()

    assert _version_of(kb_id) == 1, "回滚后版本号应维持原值，不留半成品"
    assert [lg.version for lg in _logs_of(kb_id)] == [2], "失败的写入不应产生新流水"


# ---------------- 3. 建库基线流水（API） ----------------

@requires_mysql
def test_create_kb_api_writes_baseline_log(reap, user):
    uid, _ = user
    res = client.post("/api/kb", json={"name": f"ver_base_{uuid.uuid4().hex[:8]}"}, headers=_hdr(uid))
    assert res.status_code == 201, res.text
    kid = res.json()["id"]
    reap["kb"].append(kid)

    logs = _logs_of(kid)
    assert len(logs) == 1, "建库应写一条基线流水"
    assert (logs[0].version, logs[0].prev_version, logs[0].action) == (1, 0, "create")
    assert logs[0].operator_id == uid


# ---------------- 4. 删除文档记流水 ----------------

@requires_mysql
def test_delete_document_bumps_version_and_logs(reap, user):
    uid, _ = user
    db = SessionLocal()
    try:
        kb = KnowledgeBase(name=f"ver_del_{uuid.uuid4().hex[:10]}", description="", owner_id=uid)
        db.add(kb)
        db.commit()
        db.refresh(kb)
        kid = kb.id
        reap["kb"].append(kid)
        doc = Document(
            kb_id=kid, filename="老教材.md", file_type="md", size=8,
            path=f"data/raw/{kid}/老教材.md", hash=uuid.uuid4().hex, status="completed",
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)
        did = doc.id
        reap["doc"].append(did)
        versioning.log_creation(db, kid, operator_id=uid)
    finally:
        db.close()

    res = client.delete(f"/api/documents/{did}", headers=_hdr(uid))
    assert res.status_code == 200, f"删文档应 200，实际 {res.status_code}: {res.text}"

    assert _version_of(kid) == 2
    logs = _logs_of(kid)
    assert [lg.action for lg in logs] == ["create", "document_delete"]
    d = logs[1]
    assert (d.version, d.prev_version, d.operator_id) == (2, 1, uid)
    assert "老教材.md" in d.detail, "文档已删除，摘要仍要能回答删了哪个文件"
    assert d.document_id is None, "引用的文档行已不存在"


# ---------------- 5. 重建索引记流水 ----------------

@requires_mysql
def test_reindex_task_logs_reindex_version(kb_for_db, user, monkeypatch):
    uid, _ = user
    kb_id = kb_for_db
    monkeypatch.setattr(pipeline, "build_bm25_index", lambda db, kb: 42)
    monkeypatch.setattr(pipeline, "index_kb", lambda db, kb, reindex=False: 108)
    monkeypatch.setattr(index_status, "set_kb_status", lambda *a, **kw: None)

    pipeline.reindex_kb_task(kb_id, operator_id=uid)

    assert _version_of(kb_id) == 2
    logs = _logs_of(kb_id)
    assert len(logs) == 1 and logs[0].action == "reindex"
    assert logs[0].operator_id == uid
    assert "BM25 索引 42 条" in logs[0].detail, "摘要应包含重建规模"


# ---------------- 6. versions 接口 ----------------

@requires_mysql
def test_versions_endpoint_contract(reap, user):
    uid, uname = user
    res = client.post("/api/kb", json={"name": f"ver_api_{uuid.uuid4().hex[:8]}"}, headers=_hdr(uid))
    assert res.status_code == 201, res.text
    kid = res.json()["id"]
    reap["kb"].append(kid)

    db = SessionLocal()
    try:
        versioning.bump_version(db, kid, action="document_add", detail="新增文档「b.txt」", operator_id=uid)
        versioning.bump_version(db, kid, action="reindex", detail="重建索引", operator_id=None)
    finally:
        db.close()

    body = client.get(f"/api/kb/{kid}/versions", headers=_hdr(uid))
    assert body.status_code == 200, body.text
    rows = body.json()
    assert [r["version"] for r in rows] == [3, 2, 1], "应按版本号倒序"
    assert [r["action"] for r in rows] == ["reindex", "document_add", "create"]
    assert rows[0]["action_text"] == "重建索引" and rows[1]["action_text"] == "新增文档"
    assert rows[0]["operator_name"] is None, "无操作者的流水不应编造用户名"
    assert rows[2]["operator_name"] == uname, "流水应带上操作者名称供时间线展示"
    assert rows[1]["prev_version"] == 1 and rows[1]["detail"] == "新增文档「b.txt」"

    assert len(client.get(f"/api/kb/{kid}/versions?limit=1", headers=_hdr(uid)).json()) == 1, "limit 应生效"

    ghost = client.get("/api/kb/999999999/versions", headers=_hdr(uid))
    assert ghost.status_code == 404, "库不存在应 404"

    anon = client.get(f"/api/kb/{kid}/versions")
    assert anon.status_code == 401, "版本流水同样需要登录"


# ---------------- 7. 删库级联清理流水 ----------------

@requires_mysql
def test_delete_kb_cascades_version_logs(reap, user):
    uid, _ = user
    res = client.post("/api/kb", json={"name": f"ver_casc_{uuid.uuid4().hex[:8]}"}, headers=_hdr(uid))
    kid = res.json()["id"]
    reap["kb"].append(kid)  # 先登记：万一后续 API 删除失败也不会残留测试库
    db = SessionLocal()
    try:
        versioning.bump_version(db, kid, action="document_add", detail="x", operator_id=uid)
    finally:
        db.close()
    assert len(_logs_of(kid)) == 2

    dele = client.delete(f"/api/kb/{kid}", headers=_hdr(uid))
    assert dele.status_code == 200, dele.text
    assert _logs_of(kid) == [], "删库应级联清掉版本流水"
    # 已由 API 删除，从清理登记中移除，避免 reap 再对不存在的行做无谓删除
    reap["kb"].remove(kid)
