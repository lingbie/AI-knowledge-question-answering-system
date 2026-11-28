"""BM25 稀疏检索（Day 16 索引构建 + Day 17 检索）

分词：jieba（加载 AI 术语自定义词典）+ 去停用词 + 英文术语整体保护 + 小写归一。
索引：读某知识库全部 chunk -> 分词 -> BM25Okapi -> 序列化到 data/processed/bm25_index_{kb_id}.pkl。
检索：加载 pkl -> query 分词 -> BM25 打分 -> Top-K（默认 BM25_TOP_K=20），输出 RetrievedChunk（source="bm25"）。

BM25 索引按知识库（kb_id）粒度构建，与 Dense（Qdrant，全局 collection + kb_id 过滤）互补，
供 Day 18 RRF 融合、Day 19 混合检索复用。pkl 为运行时产物（*.pkl 已 gitignore）。
"""
from __future__ import annotations

import logging
import pickle
import re
import time
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session

from app.core.config import PROJECT_ROOT, settings
from app.models import Document, DocumentChunk
from app.services.retrieval.dense_retriever import RetrievedChunk
from app.utils.files import unlink_with_retry

logger = logging.getLogger(__name__)

# ---------- 资源路径 ----------
_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
_AI_TERMS_PATH = _PROCESSED_DIR / "ai_terms.txt"
_STOPWORDS_PATH = _PROCESSED_DIR / "stopwords.txt"

# ---------- 分词正则 ----------
# 英文/数字术语串（含连字符、下划线、点）；带捕获组，re.split 时保留分隔出的术语整体
_EN_SPAN = re.compile(r"([a-z0-9][a-z0-9\-_.]*)")
# 整串是否为英文/数字术语：self-attention / tf-idf / cnn
_EN_TERM = re.compile(r"^[a-z0-9][a-z0-9\-_.]*$")
# 纯标点 / 符号 / 下划线，丢弃
_PUNCT = re.compile(r"^[\W_]+$", re.UNICODE)
# 纯中文
_CJK = re.compile(r"^[\u4e00-\u9fff]+$")

# jieba 加载词典会向全局日志打印 "Loading model..."，降噪
jieba.setLogLevel(logging.WARNING)

_stopwords: set[str] | None = None
_dict_loaded = False
# kb_id -> (pkl 文件 mtime, payload)，避免每次检索重复读盘/反序列化
_index_cache: dict[int, tuple[float, dict]] = {}


def _load_stopwords() -> set[str]:
    """加载停用词表（跳过 # 注释与空行，统一小写）。"""
    global _stopwords
    if _stopwords is None:
        words: set[str] = set()
        if _STOPWORDS_PATH.exists():
            for line in _STOPWORDS_PATH.read_text(encoding="utf-8").splitlines():
                w = line.strip()
                if w and not w.startswith("#"):
                    words.add(w.lower())
        else:
            logger.warning("停用词表不存在：%s", _STOPWORDS_PATH)
        _stopwords = words
    return _stopwords


def _ensure_dict() -> None:
    """加载 AI 术语自定义词典（进程内仅一次）。"""
    global _dict_loaded
    if not _dict_loaded:
        if _AI_TERMS_PATH.exists():
            jieba.load_userdict(str(_AI_TERMS_PATH))
            logger.info("已加载 AI 术语词典：%s", _AI_TERMS_PATH.name)
        else:
            logger.warning("AI 术语词典不存在：%s", _AI_TERMS_PATH)
        _dict_loaded = True


def tokenize(text: str) -> list[str]:
    """分词（英文保护）：正则先整体提取英文/数字术语，中文段再交 jieba 切分。

    - 英文术语（含连字符/点，如 self-attention、tf-idf、bge-large-zh）整体保留，不被 jieba 切散
    - 中文按 jieba + AI 术语词典切分，去停用词与标点，保留 >=2 字词
    - query 与文档采用同一分词，保证 token 级可比
    """
    _ensure_dict()
    text = (text or "").lower()
    if not text.strip():
        return []
    stopwords = _load_stopwords()
    tokens: list[str] = []
    # re.split 带捕获组：结果交替为 [中文/符号段, 英文术语, 中文/符号段, ...]
    for seg in _EN_SPAN.split(text):
        seg = seg.strip()
        if not seg:
            continue
        if _EN_TERM.match(seg):        # 英文/数字术语整体保留
            if seg not in stopwords:
                tokens.append(seg)
            continue
        for tok in jieba.lcut(seg):    # 中文段交 jieba 切分
            tok = tok.strip()
            if not tok or tok in stopwords or _PUNCT.match(tok):
                continue
            if _CJK.match(tok) and len(tok) >= 2:
                tokens.append(tok)
            elif len(tok) >= 2:
                tokens.append(tok)
    return tokens


def _index_path(kb_id: int) -> Path:
    return _PROCESSED_DIR / f"bm25_index_{kb_id}.pkl"


def clear_bm25_index(kb_id: int) -> None:
    """删除某知识库的 BM25 索引文件与内存缓存（KB/文档删除时调用）。"""
    _index_cache.pop(kb_id, None)
    try:
        # Windows 下刚写入的 pkl 可能被 AV/索引器瞬时占用，短重试后再放弃
        unlink_with_retry(_index_path(kb_id))
    except OSError as e:  # noqa: PERF203
        logger.warning("删除 BM25 索引失败 kb_id=%s: %s", kb_id, e)


def build_bm25_index(db: Session, kb_id: int) -> int:
    """读知识库全部 child chunk -> 分词 -> 构建 BM25Okapi -> 序列化 pkl，返回索引的 chunk 数。

    - 父子双层（P0-1）：仅 chunk_type=child 参与 BM25（Child 短文本词项匹配更精准，
      Parent 由 RAG 的 Parent 扩展层补充上下文；存量单层 chunk 迁移后均为 child）
    - 无 chunk / 分词后全空：清除旧索引并返回 0（不留脏索引）
    - chunk 顺序与 meta、BM25 打分下标严格一致，检索时按下标回映射元数据
    """
    chunks = (
        db.query(DocumentChunk)
        .join(Document, DocumentChunk.document_id == Document.id)
        .filter(
            Document.kb_id == kb_id,
            DocumentChunk.chunk_type == "child",
        )
        .order_by(DocumentChunk.document_id, DocumentChunk.chunk_no)
        .all()
    )
    if not chunks:
        logger.warning("知识库无 chunk，跳过 BM25 索引 kb_id=%s", kb_id)
        clear_bm25_index(kb_id)
        return 0

    corpus = [tokenize(c.content) for c in chunks]
    if not any(corpus):
        logger.warning("知识库 chunk 分词后全为空，跳过 BM25 索引 kb_id=%s", kb_id)
        clear_bm25_index(kb_id)
        return 0

    bm25 = BM25Okapi(corpus)
    meta = [
        {
            "chunk_id": c.id,
            "document_id": c.document_id,
            "chunk_no": c.chunk_no,
            "page_no": c.page_no,
            "section_title": c.section_title,
            "content": c.content,
        }
        for c in chunks
    ]
    payload = {
        "kb_id": kb_id,
        "chunk_count": len(chunks),
        "meta": meta,
        "bm25": bm25,
        "built_at": int(time.time()),
    }
    path = _index_path(kb_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(payload, f)
    _index_cache.pop(kb_id, None)  # 失效旧缓存，下次检索按新 mtime 重载
    logger.info("BM25 索引构建完成 kb_id=%s chunks=%d -> %s", kb_id, len(chunks), path.name)
    return len(chunks)


def _load_index(kb_id: int) -> dict | None:
    """加载 BM25 索引（带 mtime 缓存）；不存在或损坏返回 None。"""
    path = _index_path(kb_id)
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    cached = _index_cache.get(kb_id)
    if cached and cached[0] == mtime:
        return cached[1]
    try:
        with path.open("rb") as f:
            payload = pickle.load(f)
        _index_cache[kb_id] = (mtime, payload)
        return payload
    except Exception as e:  # noqa: BLE001
        logger.warning("加载 BM25 索引失败 kb_id=%s: %s", kb_id, e)
        _index_cache.pop(kb_id, None)
        return None


class BM25Retriever:
    """BM25 稀疏检索器：加载知识库 pkl 索引 -> query 分词 -> 打分 -> Top-K。"""

    def search(
        self,
        query: str,
        kb_id: int | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """返回按 BM25 分降序的 Top-K 命中（分数 <=0 的截断）。

        - kb_id 为空、query 为空、索引不存在、query 分词后为空，均安全返回 []
        """
        top_k = top_k or settings.BM25_TOP_K
        query = (query or "").strip()
        if not query or kb_id is None:
            return []
        payload = _load_index(kb_id)
        if payload is None:
            logger.warning("BM25 检索跳过：索引不存在 kb_id=%s", kb_id)
            return []
        tokens = tokenize(query)
        if not tokens:
            return []

        scores = payload["bm25"].get_scores(tokens)
        meta = payload["meta"]
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results: list[RetrievedChunk] = []
        for i in order[:top_k]:
            s = float(scores[i])
            if s <= 0:
                break
            m = meta[i]
            results.append(
                RetrievedChunk(
                    chunk_id=m["chunk_id"],
                    score=s,
                    content=m["content"],
                    kb_id=kb_id,
                    document_id=m["document_id"],
                    chunk_no=m["chunk_no"],
                    page_no=m["page_no"],
                    section_title=m["section_title"],
                    source="bm25",
                )
            )
        logger.debug(
            "BM25 检索 query=%r kb_id=%s top_k=%d 命中=%d", query, kb_id, top_k, len(results)
        )
        return results


_default_bm25 = BM25Retriever()


def bm25_search(
    query: str, kb_id: int | None = None, top_k: int | None = None
) -> list[RetrievedChunk]:
    """模块级便捷函数（复用默认 BM25Retriever 实例）。"""
    return _default_bm25.search(query, kb_id=kb_id, top_k=top_k)
