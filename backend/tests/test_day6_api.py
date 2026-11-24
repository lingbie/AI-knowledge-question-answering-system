"""Day 6 接口冒烟测试

覆盖：登录鉴权、JWT 中间件、知识库创建/列表、文档上传（类型/大小校验、hash 去重）。
依赖真实 MySQL（开发环境 docker-compose 已启动）。

运行（backend 目录下）：
    .\\venv\\Scripts\\python.exe -m pytest tests/test_day6_api.py -v
"""
import io

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

ADMIN = {"username": "admin", "password": "admin123"}


@pytest.fixture(scope="module")
def auth_header() -> dict:
    res = client.post("/api/auth/login", json=ADMIN)
    assert res.status_code == 200, res.text
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module", autouse=True)
def _cleanup_test_kbs():
    """模块结束后清理本测试创建的知识库（级联删文档/chunks）及上传目录 + BM25 pkl。"""
    yield
    from app.core.database import SessionLocal
    from app.models import KnowledgeBase
    from app.services.ingestion.storage import remove_kb_dir
    from app.services.retrieval.bm25_retriever import clear_bm25_index

    db = SessionLocal()
    try:
        kbs = (
            db.query(KnowledgeBase)
            .filter(
                KnowledgeBase.name.like("测试知识库-%")
                | KnowledgeBase.name.like("上传测试-%")
            )
            .all()
        )
        for kb in kbs:
            clear_bm25_index(kb.id)  # 删除 BM25 索引 pkl（Day 17 上传会自动生成）
            remove_kb_dir(kb.id)
            db.delete(kb)
        db.commit()
    finally:
        db.close()


@pytest.fixture(autouse=True)
def _isolate_collection(monkeypatch):
    """Day 14 后上传文档会自动建库；隔离到独立测试 collection，避免污染生产 knowledge_chunks。"""
    import uuid

    from app.core.config import settings
    from app.services.retrieval.qdrant_service import QdrantService

    name = f"test_day6_{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(settings, "QDRANT_COLLECTION", name)
    yield
    QdrantService(collection=name).delete_collection()


def test_login_success():
    res = client.post("/api/auth/login", json=ADMIN)
    assert res.status_code == 200
    body = res.json()
    assert body["token_type"] == "bearer"
    assert body["user"]["username"] == "admin"
    assert body["user"]["role"] == "admin"
    assert "password_hash" not in body["user"]


def test_login_wrong_password():
    res = client.post("/api/auth/login", json={"username": "admin", "password": "wrong"})
    assert res.status_code == 401


def test_me_requires_auth():
    assert client.get("/api/auth/me").status_code in (401, 403)


def test_me_with_token(auth_header):
    res = client.get("/api/auth/me", headers=auth_header)
    assert res.status_code == 200
    assert res.json()["username"] == "admin"


def test_kb_requires_auth():
    assert client.get("/api/kb").status_code in (401, 403)
    assert client.post("/api/kb", json={"name": "x"}).status_code in (401, 403)


def test_create_and_list_kb(auth_header):
    import uuid
    name = f"测试知识库-{uuid.uuid4().hex[:8]}"
    create = client.post("/api/kb", json={"name": name, "description": "冒烟测试"}, headers=auth_header)
    assert create.status_code == 201, create.text
    kb = create.json()
    assert kb["name"] == name
    assert kb["document_count"] == 0

    # 重复名称 -> 409（同一用户内唯一）
    dup = client.post("/api/kb", json={"name": name}, headers=auth_header)
    assert dup.status_code == 409

    listing = client.get("/api/kb", headers=auth_header)
    assert listing.status_code == 200
    assert any(k["id"] == kb["id"] for k in listing.json())


def test_kb_name_unique_per_owner(auth_header):
    """名称唯一性收窄：不同用户可建同名库（各自私有），同一用户重名 409。

    - admin 先建「测试知识库-X」，学生再建同名 -> 201（全局可重名）
    - 学生第二次建同名 -> 409（同一创建者内唯一）
    - 列表带 owner_username，admin 视角能区分同名两库
    """
    import uuid
    name = f"测试知识库-{uuid.uuid4().hex[:8]}"
    admin_id = client.post("/api/kb", json={"name": name}, headers=auth_header).json()["id"]

    # 注册一个新学生并登录（注册即签发 JWT）；手机号需 11 位纯数字
    suffix = uuid.uuid4().hex[:10]
    phone_tail = f"{uuid.uuid4().int % 10**8:08d}"  # 8 位纯数字尾号
    reg = client.post(
        "/api/auth/register",
        json={"phone": f"199{phone_tail}", "username": f"stu_{suffix}", "password": "stu-pass-123"},
    )
    assert reg.status_code in (200, 201), reg.text
    stu_token = reg.json()["access_token"]
    stu_header = {"Authorization": f"Bearer {stu_token}"}

    stu_kb = client.post("/api/kb", json={"name": name}, headers=stu_header)
    assert stu_kb.status_code == 201, stu_kb.text  # 与 admin 同名 -> 允许
    assert stu_kb.json()["owner_id"] != admin_id

    dup_stu = client.post("/api/kb", json={"name": name}, headers=stu_header)
    assert dup_stu.status_code == 409  # 学生自己重名 -> 409

    # admin 列表两库同名并存，且带创建者字段
    names = [k["name"] for k in client.get("/api/kb", headers=auth_header).json()]
    assert names.count(name) == 2
    listed = [k for k in client.get("/api/kb", headers=auth_header).json() if k["name"] == name]
    assert {k["owner_username"] for k in listed} == {"admin", f"stu_{suffix}"}
    # 清理学生建的库（前缀匹配，沿用模块级 teardown）
    client.delete(f"/api/kb/{stu_kb.json()['id']}", headers=auth_header)


def test_get_kb_detail(auth_header):
    """GET /api/kb/{id} 详情（回归：曾因旧式 Query.scalar_one() 报错 500）。"""
    import uuid
    name = f"测试知识库-{uuid.uuid4().hex[:8]}"
    kb_id = client.post("/api/kb", json={"name": name}, headers=auth_header).json()["id"]

    detail = client.get(f"/api/kb/{kb_id}", headers=auth_header)
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["id"] == kb_id
    assert body["name"] == name
    assert body["document_count"] == 0
    assert body["version"] == 1

    # 不存在 -> 404；需鉴权
    assert client.get("/api/kb/999999", headers=auth_header).status_code == 404
    assert client.get(f"/api/kb/{kb_id}").status_code in (401, 403)


def test_upload_document_flow(auth_header):
    import uuid
    name = f"上传测试-{uuid.uuid4().hex[:8]}"
    kb_id = client.post("/api/kb", json={"name": name}, headers=auth_header).json()["id"]

    content = "这是一段用于测试的中文文本内容。\nSelf-Attention 机制。".encode("utf-8")

    # 正常上传
    up = client.post(
        f"/api/kb/{kb_id}/documents",
        headers=auth_header,
        files={"file": ("note.txt", io.BytesIO(content), "text/plain")},
    )
    assert up.status_code == 201, up.text
    doc = up.json()
    assert doc["file_type"] == "txt"
    assert doc["size"] == len(content)
    assert doc["status"] == "pending"

    # 相同内容 -> hash 去重 409
    dup = client.post(
        f"/api/kb/{kb_id}/documents",
        headers=auth_header,
        files={"file": ("note2.txt", io.BytesIO(content), "text/plain")},
    )
    assert dup.status_code == 409

    # 同名同内容再传 -> 409，但绝不能删掉已入库文档的原始文件
    #（回归：落盘路径与去重删除路径相同时，曾把 data/raw/{kb_id}/note.txt 一并清掉，
    #  该文档后续无法重建索引）
    from app.core.config import settings

    same = client.post(
        f"/api/kb/{kb_id}/documents",
        headers=auth_header,
        files={"file": ("note.txt", io.BytesIO(content), "text/plain")},
    )
    assert same.status_code == 409
    stored_file = settings.upload_dir_path / str(kb_id) / "note.txt"
    assert stored_file.exists(), "同名重复上传不得删除已入库文档的原始文件"
    assert stored_file.read_bytes() == content

    # 非法类型 -> 400
    bad = client.post(
        f"/api/kb/{kb_id}/documents",
        headers=auth_header,
        files={"file": ("virus.exe", io.BytesIO(b"MZ"), "application/octet-stream")},
    )
    assert bad.status_code == 400

    # 空文件 -> 400
    empty = client.post(
        f"/api/kb/{kb_id}/documents",
        headers=auth_header,
        files={"file": ("empty.txt", io.BytesIO(b""), "text/plain")},
    )
    assert empty.status_code == 400

    # 不存在的知识库 -> 404
    miss = client.post(
        "/api/kb/999999/documents",
        headers=auth_header,
        files={"file": ("a.txt", io.BytesIO(b"hi"), "text/plain")},
    )
    assert miss.status_code == 404

    # 上传需鉴权
    anon = client.post(
        f"/api/kb/{kb_id}/documents",
        files={"file": ("a.txt", io.BytesIO(b"hi"), "text/plain")},
    )
    assert anon.status_code in (401, 403)


def test_delete_kb_flow(auth_header):
    """DELETE /api/kb/{id}：删库并一并清理文档/chunks/BM25 pkl/上传目录（误建库清理入口）。"""
    import uuid

    from app.core.config import settings
    from app.core.database import SessionLocal
    from app.models import Document, DocumentChunk
    from app.services.retrieval.bm25_retriever import _index_path

    name = f"测试知识库-{uuid.uuid4().hex[:8]}"
    kb_id = client.post("/api/kb", json={"name": name}, headers=auth_header).json()["id"]
    content = "删除知识库测试内容，涉及混合检索与重排序技术。".encode("utf-8")
    up = client.post(
        f"/api/kb/{kb_id}/documents",
        headers=auth_header,
        files={"file": ("del.txt", io.BytesIO(content), "text/plain")},
    )
    assert up.status_code == 201, up.text
    doc_id = up.json()["id"]

    # 未认证 -> 401/403
    assert client.delete(f"/api/kb/{kb_id}").status_code in (401, 403)

    d = client.delete(f"/api/kb/{kb_id}", headers=auth_header)
    assert d.status_code == 200, d.text
    body = d.json()
    assert body["id"] == kb_id and body["name"] == name
    assert body["vector_removed"] and body["bm25_removed"] and body["file_removed"]

    # 库已不存在：详情 / 再删 均 404
    assert client.get(f"/api/kb/{kb_id}", headers=auth_header).status_code == 404
    assert client.delete(f"/api/kb/{kb_id}", headers=auth_header).status_code == 404

    # 派生数据一并消失（ORM 级联）
    db = SessionLocal()
    try:
        assert db.query(Document).filter(Document.id == doc_id).first() is None
        assert db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).count() == 0
    finally:
        db.close()
    assert not _index_path(kb_id).exists()
    assert not (settings.upload_dir_path / str(kb_id)).exists()


def test_list_documents(auth_header):
    """GET /api/kb/{id}/documents 文档列表（Day 32 前端知识库管理页）。"""
    import uuid
    name = f"测试知识库-{uuid.uuid4().hex[:8]}"
    kb_id = client.post("/api/kb", json={"name": name}, headers=auth_header).json()["id"]

    # 空库 -> []
    empty = client.get(f"/api/kb/{kb_id}/documents", headers=auth_header)
    assert empty.status_code == 200, empty.text
    assert empty.json() == []

    # 上传一个文档后列表含 1 条
    content = "文档列表测试内容。".encode("utf-8")
    up = client.post(
        f"/api/kb/{kb_id}/documents",
        headers=auth_header,
        files={"file": ("list.txt", io.BytesIO(content), "text/plain")},
    )
    assert up.status_code == 201, up.text
    doc_id = up.json()["id"]

    docs = client.get(f"/api/kb/{kb_id}/documents", headers=auth_header).json()
    assert len(docs) == 1 and docs[0]["id"] == doc_id
    assert docs[0]["filename"] == "list.txt"
    assert docs[0]["status"] in ("pending", "processing", "completed", "failed")

    # 不存在的知识库 -> 404；需鉴权
    assert client.get("/api/kb/999999/documents", headers=auth_header).status_code == 404
    assert client.get(f"/api/kb/{kb_id}/documents").status_code in (401, 403)
