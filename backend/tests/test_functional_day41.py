"""Day 41 功能测试（P0 用例）

计划 Day 41 要求：登录鉴权、知识库CRUD、文档上传删除、问答流程、引用查询、反馈提交。
这六个面的 P0 用例已分别由既有文件覆盖（见下映射），本文件只补两类缺口：

A. 缺口用例（既有覆盖未触及的 API 层边界）：
   1. 登录缺字段 -> 422（此前只测了错误密码 401）
   2. 畸形 Authorization 头（Basic 前缀 / 空凭证 / 伪造 JWT）-> API 层 401/403
      （此前 test_security 只在 service 层测 decode，未穿透到路由）
   3. DELETE /api/kb/{不存在} -> 404（此前只测了 GET 404）
   4. 会话 GET/DELETE/POST messages 对不存在会话 -> 404
      （此前只测了删除后 GET 404 与创建时 kb 404）

B. P0 全流程串联用例 test_full_user_journey：
   登录 -> 建库 -> 上传 -> 入库完成 -> 建会话 -> 提问 -> 引用查询 -> 反馈提交/更新
   -> 删会话 -> 删文档 -> 删库，一条用例把六大功能面按真实用户路径串起来。
   生成环节用假 generate_answer 固定输出、向量建库环节 stub（不烧 Embedding API）；
   解析/切分/BM25/落库全部真实。检索语义正确性由 test_retrieval_e2e / test_refusal_sse 负责。

既有覆盖映射（Day 41 六面）：
   登录鉴权   test_day6_api.py（登录成功/错误密码/me）+ test_security.py（JWT 篡改/过期/密钥）
   知识库CRUD test_day6_api.py（建/列/详情/404/409/删库级联）+ test_kb_permissions.py（越权）
   文档上传   test_day6_api.py（hash去重/非法类型/空文件）+ test_documents_e2e.py（入库/删除）
   问答流程   test_conversation_cache.py + test_stream_persist.py + test_refusal_sse.py
   引用查询   test_citations.py（结构/落库/404/403/优先级/e2e）
   反馈提交   test_feedbacks.py（upsert/更新/422/400/404/403）

运行（backend 目录下，需 MySQL/Redis/BM25 数据目录）：
    .\\venv\\Scripts\\python.exe -m pytest tests/test_functional_day41.py -v
"""
import io
import time
import uuid

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import text as sql_text

from app.core.config import settings
from app.core.database import SessionLocal, engine
from app.core.redis import redis_client
from app.main import app
from app.models import KnowledgeBase
from app.services.chat import chat_service
from app.services.ingestion import pipeline
from app.services.ingestion.storage import remove_kb_dir
from app.services.rag.rag_service import AnswerResult
from app.services.retrieval import index_status
from app.services.retrieval.bm25_retriever import clear_bm25_index
from app.services.retrieval.dense_retriever import RetrievedChunk

client = TestClient(app)
ADMIN = {"username": "admin", "password": "admin123"}


# ---------------- infra 探测（与既有测试同一套约定） ----------------

def _mysql_available() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(sql_text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


def _redis_available() -> bool:
    try:
        return redis_client.ping()
    except Exception:  # noqa: BLE001
        return False


requires_mysql = pytest.mark.skipif(not _mysql_available(), reason="功能测试需 MySQL")


@pytest.fixture(scope="module")
def auth_header() -> dict:
    res = client.post("/api/auth/login", json=ADMIN)
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


# ---------------- A. 缺口用例：登录鉴权 ----------------

def test_login_missing_fields_422():
    """登录缺字段 -> 422（校验层拦截，而非 500/401 混淆）。"""
    assert client.post("/api/auth/login", json={}).status_code == 422
    assert client.post("/api/auth/login", json={"username": "admin"}).status_code == 422
    assert client.post("/api/auth/login", json={"password": "admin123"}).status_code == 422


def test_auth_malformed_authorization_rejected():
    """畸形 Authorization 头一律 401/403，不得 500 或放行。"""
    for header in (
        {"Authorization": "Basic dXNlcjpwYXNz"},          # 非 Bearer 方案
        {"Authorization": "Bearer"},                       # 无凭证
        {"Authorization": "Bearer "},                      # 空凭证
        {"Authorization": "Bearer aaa.bbb.ccc"},           # 伪造 JWT
    ):
        res = client.get("/api/auth/me", headers=header)
        assert res.status_code in (401, 403), f"{header} 应被拒绝，实际 {res.status_code}"


# ---------------- A. 缺口用例：知识库 / 会话 404 ----------------

@requires_mysql
def test_kb_delete_404(auth_header):
    """DELETE 不存在的知识库 -> 404（此前只覆盖了 GET 404）。"""
    assert client.delete("/api/kb/99999999", headers=auth_header).status_code == 404


@requires_mysql
def test_conversation_endpoints_404(auth_header):
    """对不存在会话的 GET/DELETE/提问 一律 404。"""
    base = "/api/conversations/99999999"
    assert client.get(base, headers=auth_header).status_code == 404
    assert client.delete(base, headers=auth_header).status_code == 404
    assert client.post(f"{base}/messages", json={"query": "hi"}, headers=auth_header).status_code == 404


# ---------------- B. P0 全流程：六大功能面串联 ----------------

def _fake_ans():
    chunk = RetrievedChunk(
        chunk_id=1, score=0.95, content="Self-Attention 通过 QKV 计算注意力权重。",
        kb_id=1, document_id=11, chunk_no=1, page_no=1, section_title="第一节",
        source="rerank",
    )
    return AnswerResult(
        answer="Self-Attention 通过 QKV 计算注意力权重。",
        chunks=[chunk], doc_names={11: "journey.txt"}, refused=False,
        top_score=0.95, degraded=False, retrieval_ms=12.0, llm_ms=34.0, total_tokens=55,
    )


def _cleanup_kb(kb_id: int) -> None:
    clear_bm25_index(kb_id)
    try:
        keys = redis_client.keys(f"qa:{kb_id}:*")
        if keys:
            redis_client.delete(*keys)
    except Exception:  # noqa: BLE001
        pass
    db = SessionLocal()
    try:
        kb = db.get(KnowledgeBase, kb_id)
        if kb is not None:
            remove_kb_dir(kb_id)
            db.delete(kb)
            db.commit()
        index_status.clear_kb_status(kb_id)
    finally:
        db.close()


@requires_mysql
def test_full_user_journey(auth_header, monkeypatch):
    """P0 全流程（六大功能面按真实用户路径串联）。

    登录鉴权 -> 知识库CRUD -> 文档上传入库 -> 问答流程 -> 引用查询 -> 反馈提交 -> 删除清理。
    """
    # stub 1：向量建库（免 Embedding API；BM25/解析/切分/落库保持真实）
    monkeypatch.setattr(pipeline, "index_document_chunks", lambda db, doc_id, **kw: 5)
    # stub 2：答案生成（免 LLM API；编排/落库/缓存保持真实）
    monkeypatch.setattr(chat_service, "generate_answer", lambda *a, **kw: _fake_ans())

    kb_id = doc_id = conv_id = None
    try:
        # 1) 登录鉴权：token 可用
        me = client.get("/api/auth/me", headers=auth_header)
        assert me.status_code == 200 and me.json()["username"] == "admin"

        # 2) 知识库 CRUD：创建 -> 详情
        name = f"journey-{uuid.uuid4().hex[:8]}"
        created = client.post("/api/kb", json={"name": name, "description": "Day41 全流程"},
                              headers=auth_header)
        assert created.status_code == 201, created.text
        kb_id = created.json()["id"]
        assert client.get(f"/api/kb/{kb_id}", headers=auth_header).status_code == 200

        # 3) 文档上传 -> 轮询入库完成（解析/切分/BM25 真实执行）
        content = (
            "# 自注意力机制\n\nSelf-Attention 是 Transformer 的核心组件，"
            "通过 Query、Key、Value 三组矩阵计算注意力权重。\n\n"
            "# 第二段\n\n本段用于凑足切分粒度，验证 chunk 元数据完整性。"
        ).encode("utf-8")
        up = client.post(
            f"/api/kb/{kb_id}/documents",
            headers=auth_header,
            files={"file": ("journey.txt", io.BytesIO(content), "text/plain")},
        )
        assert up.status_code == 201, up.text
        doc = up.json()
        doc_id = doc["id"]
        assert doc["status"] == "pending"

        deadline = time.time() + 15
        while time.time() < deadline:
            detail = client.get(f"/api/kb/{kb_id}/documents", headers=auth_header)
            rows = [d for d in detail.json() if d["id"] == doc_id]
            if rows and rows[0]["status"] == "completed":
                break
            time.sleep(0.5)
        assert rows and rows[0]["status"] == "completed", f"入库未完成：{rows}"

        # 4) 问答流程：建会话 -> 提问
        conv = client.post("/api/conversations", json={"kb_id": kb_id}, headers=auth_header)
        assert conv.status_code == 201, conv.text
        conv_id = conv.json()["id"]
        ask = client.post(f"/api/conversations/{conv_id}/messages",
                          json={"query": "自注意力机制是怎么计算的？"}, headers=auth_header)
        assert ask.status_code == 200, ask.text
        result = ask.json()
        assert result["refused"] is False and result["cache_hit"] is False
        assert result["answer"].startswith("Self-Attention")
        assert result["citations"], "回答应携带引用"
        msg_id = result["assistant_message_id"]

        # 5) 引用查询：会话详情含消息；独立引用接口返回同一份引用
        conv_detail = client.get(f"/api/conversations/{conv_id}", headers=auth_header)
        assert conv_detail.status_code == 200
        assert [m["role"] for m in conv_detail.json()["messages"]] == ["user", "assistant"]
        cits = client.get(f"/api/messages/{msg_id}/citations", headers=auth_header)
        assert cits.status_code == 200, cits.text
        cits_body = cits.json()
        assert cits_body["message_id"] == msg_id and cits_body["count"] > 0
        assert any(c["document_name"] == "journey.txt" for c in cits_body["citations"]), cits_body

        # 6) 反馈提交：创建 -> 查询 -> 更新（upsert 同一行）
        fb = client.post("/api/feedbacks", json={"message_id": msg_id, "score": 1,
                                                 "comment": "有帮助"}, headers=auth_header)
        assert fb.status_code == 201, fb.text
        got = client.get(f"/api/feedbacks/{msg_id}", headers=auth_header)
        assert got.status_code == 200 and got.json()["score"] == 1
        fb2 = client.post("/api/feedbacks", json={"message_id": msg_id, "score": -1,
                                                  "comment": "改个分试试"}, headers=auth_header)
        assert fb2.status_code in (200, 201)
        got2 = client.get(f"/api/feedbacks/{msg_id}", headers=auth_header)
        assert got2.json()["score"] == -1 and got2.json()["comment"] == "改个分试试"

        # 7) 清理路径：删会话 -> 删文档 -> 删库
        assert client.delete(f"/api/conversations/{conv_id}", headers=auth_header).status_code == 200
        assert client.delete(f"/api/documents/{doc_id}", headers=auth_header).status_code == 200
        assert client.get(f"/api/documents/{doc_id}", headers=auth_header).status_code == 404
        assert client.delete(f"/api/kb/{kb_id}", headers=auth_header).status_code == 200
        assert client.get(f"/api/kb/{kb_id}", headers=auth_header).status_code == 404
        kb_id = None  # 已删，finally 不再重复清理
    finally:
        if kb_id is not None:
            _cleanup_kb(kb_id)
