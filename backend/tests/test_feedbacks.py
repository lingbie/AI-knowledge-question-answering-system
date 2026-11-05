"""Day 33 用户反馈 API 测试（需 MySQL）

覆盖：POST upsert（创建/更新，一条消息一条反馈）、GET 查询（有/无）、归属 403、消息 404、
用户消息 400、非法分值 422、未认证 401。

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_feedbacks.py -v
"""
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text as sql_text

from app.core.database import SessionLocal, engine
from app.core.security import create_access_token, hash_password
from app.main import app
from app.models import Conversation, Feedback, KnowledgeBase, Message, User


def _mysql_available() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(sql_text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


requires_mysql = pytest.mark.skipif(not _mysql_available(), reason="反馈 API 测试需 MySQL")

client = TestClient(app)
ADMIN = {"username": "admin", "password": "admin123"}


@pytest.fixture()
def auth_header() -> dict:
    res = client.post("/api/auth/login", json=ADMIN)
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


class _Env:
    def __init__(self, db, kb_id, assistant_msg_id, user_msg_id, student_id=None):
        self.db = db
        self.kb_id = kb_id
        self.assistant_msg_id = assistant_msg_id
        self.user_msg_id = user_msg_id
        self.student_id = student_id


def _setup_env(db) -> _Env:
    """建 KB + admin 会话 + 一 assistant 一 user 消息；学生用户按需另建。"""
    admin = db.query(User).filter(User.username == "admin").first()
    assert admin is not None, "需先运行 scripts/init_admin.py 创建 admin"
    kb = KnowledgeBase(name=f"fb33-{uuid.uuid4().hex[:8]}", description="Day33 反馈测试")
    db.add(kb)
    db.commit()
    db.refresh(kb)
    conv = Conversation(user_id=admin.id, kb_id=kb.id, title="Day33 反馈会话")
    db.add(conv)
    db.commit()
    db.refresh(conv)
    am = Message(conversation_id=conv.id, role="assistant", content="Self-Attention 通过 QKV 计算权重")
    um = Message(conversation_id=conv.id, role="user", content="什么是自注意力")
    db.add_all([am, um])
    db.commit()
    db.refresh(am)
    db.refresh(um)
    return _Env(db, kb.id, am.id, um.id)


def _teardown_env(env: _Env) -> None:
    """删学生用户 + KB；会话/消息/反馈经 DB 级 FK ON DELETE CASCADE 连带清理（只删 KB 避免双路径 SAWarning）。"""
    db = env.db
    if env.student_id is not None:
        stu = db.get(User, env.student_id)
        if stu is not None:
            db.delete(stu)
    kb = db.get(KnowledgeBase, env.kb_id)
    if kb is not None:
        db.delete(kb)
    db.commit()


@requires_mysql
def test_upsert_feedback_create(auth_header):
    db = SessionLocal()
    env = _setup_env(db)
    try:
        res = client.post(
            "/api/feedbacks",
            json={"message_id": env.assistant_msg_id, "score": 1, "comment": "很有帮助"},
            headers=auth_header,
        )
        assert res.status_code == 201, res.text
        body = res.json()
        assert body["message_id"] == env.assistant_msg_id
        assert body["score"] == 1
        assert body["comment"] == "很有帮助"
    finally:
        _teardown_env(env)
        db.close()


@requires_mysql
def test_upsert_feedback_updates_same_row(auth_header):
    """同一消息重复提交为更新而非新增。"""
    db = SessionLocal()
    env = _setup_env(db)
    try:
        client.post("/api/feedbacks", json={"message_id": env.assistant_msg_id, "score": 1}, headers=auth_header)
        res = client.post(
            "/api/feedbacks",
            json={"message_id": env.assistant_msg_id, "score": -1, "comment": "还是不对"},
            headers=auth_header,
        )
        assert res.status_code == 201, res.text
        assert res.json()["score"] == -1 and res.json()["comment"] == "还是不对"
        db.rollback()  # 结束本会话在 _setup_env 遗留的 REPEATABLE READ 事务，方能读到 API 会话已提交的行
        cnt = db.query(Feedback).filter(Feedback.message_id == env.assistant_msg_id).count()
        assert cnt == 1
    finally:
        _teardown_env(env)
        db.close()


@requires_mysql
def test_get_feedback_none_then_found(auth_header):
    db = SessionLocal()
    env = _setup_env(db)
    try:
        # 未评价 -> 200 且 data=null
        none = client.get(f"/api/feedbacks/{env.assistant_msg_id}", headers=auth_header)
        assert none.status_code == 200, none.text
        assert none.json() is None
        # 评价后 -> 返回反馈
        client.post("/api/feedbacks", json={"message_id": env.assistant_msg_id, "score": 1}, headers=auth_header)
        got = client.get(f"/api/feedbacks/{env.assistant_msg_id}", headers=auth_header)
        assert got.status_code == 200, got.text
        assert got.json()["score"] == 1
    finally:
        _teardown_env(env)
        db.close()


@requires_mysql
def test_feedback_invalid_score_422(auth_header):
    """score 只允许 1/-1，0 触发校验 422。"""
    db = SessionLocal()
    env = _setup_env(db)
    try:
        res = client.post("/api/feedbacks", json={"message_id": env.assistant_msg_id, "score": 0}, headers=auth_header)
        assert res.status_code == 422
    finally:
        _teardown_env(env)
        db.close()


@requires_mysql
def test_feedback_user_message_400(auth_header):
    """只能评价 assistant 消息，user 消息 400。"""
    db = SessionLocal()
    env = _setup_env(db)
    try:
        res = client.post("/api/feedbacks", json={"message_id": env.user_msg_id, "score": 1}, headers=auth_header)
        assert res.status_code == 400, res.text
    finally:
        _teardown_env(env)
        db.close()


@requires_mysql
def test_feedback_message_not_found_404(auth_header):
    res = client.post("/api/feedbacks", json={"message_id": 99999999, "score": 1}, headers=auth_header)
    assert res.status_code == 404
    assert client.get("/api/feedbacks/99999999", headers=auth_header).status_code == 404


@requires_mysql
def test_feedback_ownership_403(auth_header):
    """越权：学生评价 admin 的消息 -> 403；查询同样 403。"""
    db = SessionLocal()
    env = _setup_env(db)
    try:
        stu = User(username=f"stu-{uuid.uuid4().hex[:8]}", password_hash=hash_password("stu123456"),
                   role="student", status="active")
        db.add(stu)
        db.commit()
        db.refresh(stu)
        env.student_id = stu.id
        stu_token = create_access_token(stu.id, extra={"role": "student"})
        h = {"Authorization": f"Bearer {stu_token}"}
        assert client.post("/api/feedbacks", json={"message_id": env.assistant_msg_id, "score": 1},
                           headers=h).status_code == 403
        assert client.get(f"/api/feedbacks/{env.assistant_msg_id}", headers=h).status_code == 403
    finally:
        _teardown_env(env)
        db.close()


@requires_mysql
def test_feedback_requires_auth():
    assert client.post("/api/feedbacks", json={"message_id": 1, "score": 1}).status_code == 401
    assert client.get("/api/feedbacks/1").status_code == 401
