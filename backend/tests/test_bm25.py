"""Day 16 BM25 稀疏检索测试

分两层：
1. tokenize 分词（纯函数，无需 DB）：中文术语完整、英文保护、去停用词/标点、小写归一
2. build_bm25_index + BM25Retriever（需 MySQL）：造 chunks -> 建 BM25Okapi 索引 -> pkl 序列化 -> 检索命中

BM25 为纯本地检索（rank_bm25 + jieba），不依赖 Qdrant / API Key。
pkl 索引为运行时产物（*.pkl 已 gitignore），测试后 clear_bm25_index 清理，零污染。

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_bm25.py -v -s
"""
import uuid

import pytest
from sqlalchemy import text as sql_text

from app.core.database import SessionLocal, engine
from app.models import Document, DocumentChunk, KnowledgeBase
from app.services.ingestion.storage import remove_kb_dir
from app.services.retrieval.bm25_retriever import (
    BM25Retriever,
    _index_path,
    build_bm25_index,
    clear_bm25_index,
    tokenize,
)
from app.services.retrieval.dense_retriever import RetrievedChunk


def _mysql_available() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(sql_text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


requires_db = pytest.mark.skipif(not _mysql_available(), reason="BM25 索引构建需 MySQL")


# ---------------- 1. tokenize 分词（纯函数，无需 DB） ----------------

def test_tokenize_chinese_term_intact():
    """AI 术语词典让中文专业词尽量完整，停用词被过滤。"""
    toks = tokenize("卷积神经网络是一种深度学习模型")
    assert "深度学习" in toks
    assert ("神经网络" in toks) or ("卷积神经网络" in toks)
    assert "是" not in toks  # 停用词


def test_tokenize_english_term_protected():
    """英文术语（含连字符）整体保留，不被切散、连字符不单独成词。"""
    toks = tokenize("Self-Attention 机制用于 Transformer")
    assert "self-attention" in toks  # 小写 + 整体
    assert "transformer" in toks
    assert "-" not in toks
    assert "self" not in toks and "attention" not in toks  # 未被拆开


def test_tokenize_hyphen_and_acronym():
    """带连字符缩写与中英混排：tf-idf / bm25 整体，中文术语保留。"""
    toks = tokenize("BM25 与 TF-IDF 是稀疏检索算法")
    assert "bm25" in toks
    assert "tf-idf" in toks
    assert "稀疏检索" in toks


def test_tokenize_removes_stopwords_and_punct():
    """疑问词/系词/标点被过滤，实义术语保留。"""
    toks = tokenize("什么是注意力机制？它是模型的核心。")
    assert "注意力机制" in toks
    assert "什么" not in toks
    assert "是" not in toks
    assert "？" not in toks and "。" not in toks


def test_tokenize_lowercase_english_only():
    """纯英文按空格切分并小写归一。"""
    assert tokenize("Transformer CNN BERT") == ["transformer", "cnn", "bert"]


def test_tokenize_empty_input():
    assert tokenize("") == []
    assert tokenize("   ") == []
    assert tokenize(None) == []


# ---------------- 2. build_bm25_index + search（需 MySQL） ----------------

# 四章内容，其中"深度学习模型"在多章出现（便于验证 top_k 截断与分数降序）
CHAPTERS = [
    ("注意力机制", "Self-Attention 自注意力机制是 Transformer 深度学习模型的核心，"
                  "通过 Query Key Value 计算注意力权重，捕捉长距离依赖关系。"),
    ("卷积神经网络", "卷积神经网络 CNN 是一种深度学习模型，通过卷积核提取图像的空间层次特征，"
                    "广泛用于图像分类和目标检测等计算机视觉任务。"),
    ("稀疏检索", "BM25 是经典的稀疏检索算法，基于词频和逆文档频率对文档打分，"
                "擅长精确的关键词匹配，常用于信息检索系统的第一路召回。"),
    ("优化算法", "梯度下降是深度学习模型训练的优化算法，沿损失函数负梯度方向更新参数，"
                "Adam 优化器结合了动量与自适应学习率，收敛更稳定。"),
]


def _mk_kb_chunks(db, chapters=CHAPTERS):
    kb = KnowledgeBase(name=f"bm25-{uuid.uuid4().hex[:8]}", description="BM25 测试")
    db.add(kb)
    db.commit()
    db.refresh(kb)
    doc = Document(
        kb_id=kb.id, filename="ai.txt", file_type="txt", size=100,
        path=f"raw/{kb.id}/ai.txt", hash=uuid.uuid4().hex, status="completed",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    for i, (title, content) in enumerate(chapters):
        db.add(DocumentChunk(
            document_id=doc.id, chunk_no=i, content=content,
            page_no=1, section_title=title, chunk_hash=uuid.uuid4().hex,
        ))
    db.commit()
    return kb, doc


def _cleanup(db, kb_id):
    clear_bm25_index(kb_id)  # 删 pkl + 清缓存
    kb = db.get(KnowledgeBase, kb_id)
    if kb is not None:
        remove_kb_dir(kb_id)
        db.delete(kb)  # cascade 删 doc / chunk
        db.commit()


@requires_db
def test_build_index_creates_pkl():
    """建索引返回 chunk 数并生成 pkl 文件。"""
    db = SessionLocal()
    kb_id = None
    try:
        kb, _ = _mk_kb_chunks(db)
        kb_id = kb.id
        n = build_bm25_index(db, kb_id)
        assert n == len(CHAPTERS)
        assert _index_path(kb_id).exists()
    finally:
        if kb_id is not None:
            _cleanup(db, kb_id)
        db.close()


@requires_db
def test_search_hits_relevant_chunk():
    """BM25 关键词检索命中相关章节。"""
    db = SessionLocal()
    kb_id = None
    try:
        kb, _ = _mk_kb_chunks(db)
        kb_id = kb.id
        build_bm25_index(db, kb_id)
        hits = BM25Retriever().search("BM25 稀疏检索 关键词匹配", kb_id=kb_id)
        assert hits
        assert all(isinstance(h, RetrievedChunk) for h in hits)
        assert hits[0].source == "bm25"
        assert ("BM25" in hits[0].content) or ("稀疏检索" in hits[0].content)
    finally:
        if kb_id is not None:
            _cleanup(db, kb_id)
        db.close()


@requires_db
def test_search_score_descending_and_topk():
    """多章命中时按分数降序，且 top_k 截断生效。"""
    db = SessionLocal()
    kb_id = None
    try:
        kb, _ = _mk_kb_chunks(db)
        kb_id = kb.id
        build_bm25_index(db, kb_id)
        r = BM25Retriever()
        # "深度学习模型" 命中第 1/2/4 章（3 章），top_k=2 应截断为 2
        hits = r.search("深度学习模型", kb_id=kb_id, top_k=2)
        assert len(hits) == 2
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True)
        assert all(s > 0 for s in scores)
    finally:
        if kb_id is not None:
            _cleanup(db, kb_id)
        db.close()


@requires_db
def test_search_result_fields():
    """检索结果元数据完整（供 RRF 融合与引用溯源）。"""
    db = SessionLocal()
    kb_id = None
    try:
        kb, doc = _mk_kb_chunks(db)
        kb_id = kb.id
        build_bm25_index(db, kb_id)
        hits = BM25Retriever().search("卷积神经网络 图像分类", kb_id=kb_id)
        assert hits
        h = hits[0]
        assert h.chunk_id and h.content
        assert h.kb_id == kb_id
        assert h.document_id == doc.id
        assert h.section_title is not None
        assert h.source == "bm25"
    finally:
        if kb_id is not None:
            _cleanup(db, kb_id)
        db.close()


@requires_db
def test_search_edge_cases_return_empty():
    """无索引 / 空 query / kb_id 为空 均安全返回 []。"""
    db = SessionLocal()
    kb_id = None
    try:
        kb, _ = _mk_kb_chunks(db)
        kb_id = kb.id
        r = BM25Retriever()
        assert r.search("任意查询", kb_id=999999) == []  # 不存在的 kb 索引
        build_bm25_index(db, kb_id)
        assert r.search("", kb_id=kb_id) == []           # 空 query
        assert r.search("注意力机制", kb_id=None) == []    # kb_id 为空
    finally:
        if kb_id is not None:
            _cleanup(db, kb_id)
        db.close()


@requires_db
def test_rebuild_idempotent():
    """重建索引：chunk 数一致、覆盖旧 pkl，检索仍命中。"""
    db = SessionLocal()
    kb_id = None
    try:
        kb, _ = _mk_kb_chunks(db)
        kb_id = kb.id
        assert build_bm25_index(db, kb_id) == len(CHAPTERS)
        assert build_bm25_index(db, kb_id) == len(CHAPTERS)  # 重建覆盖
        hits = BM25Retriever().search("梯度下降 优化器", kb_id=kb_id)
        assert hits and ("梯度下降" in hits[0].content or "优化" in hits[0].content)
    finally:
        if kb_id is not None:
            _cleanup(db, kb_id)
        db.close()
