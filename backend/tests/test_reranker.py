"""Day 21 Reranker 重排序测试

分两类：
1. 单元测试（mock httpx，无需 Key/网络）：payload 格式、URL、index 映射、top_n 收敛、
   空正文跳过、空输入、HTTP 异常、非法 JSON、鉴权校验
2. 连通性测试（需有效 SILICONFLOW_API_KEY，否则 skip）：真实调硅基流动 /v1/rerank，
   验证相关性排序、Top-N 截断、端到端延迟、RetrievedChunk 精排

运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_reranker.py -v
"""
import httpx
import pytest

from app.core.config import settings
from app.services.rerank.reranker_service import RerankerError, RerankerService
from app.services.retrieval.dense_retriever import RetrievedChunk


def _has_key() -> bool:
    k = settings.SILICONFLOW_API_KEY
    return bool(k) and not k.startswith("sk-xxxx")


requires_api = pytest.mark.skipif(not _has_key(), reason="需有效 SILICONFLOW_API_KEY")


def _chunk(i: int, content: str, **kw) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=i, score=0.0, content=content, source="rrf", **kw)


# ---------------- mock 基础设施（绕过鉴权与网络） ----------------

class _FakeResp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        if self._payload is None:
            raise ValueError("no json body")
        return self._payload


class _FakeClient:
    """记录每次请求的 (url, body)，返回预设响应。"""

    def __init__(self, payload, status=200):
        self.payload = payload
        self.status = status
        self.calls: list = []

    def post(self, url, json=None):
        self.calls.append((url, json))
        return _FakeResp(self.payload, self.status)


def _service_with_fake(payload, status=200, **kw):
    svc = RerankerService(api_key="sk-test", **kw)
    fake = _FakeClient(payload, status)
    svc._client = fake  # 注入 fake client，client property 直接返回它
    return svc, fake


# ---------------- 1. 单元测试（mock，无需 Key） ----------------

def test_payload_format_and_url():
    """请求打到 /v1/rerank，payload 含 model/query/documents/top_n/return_documents。"""
    payload = {"results": [{"index": 0, "relevance_score": 0.9}]}
    svc, fake = _service_with_fake(payload, model="BAAI/bge-reranker-v2-m3", top_n=5)
    docs = [f"候选文档 {i}" for i in range(6)]   # 6 个候选 > top_n=5，不触发收敛
    svc.rerank_scores("什么是CNN", docs, top_n=5)
    url, body = fake.calls[-1]
    assert url.endswith("/v1/rerank")
    assert body["model"] == "BAAI/bge-reranker-v2-m3"
    assert body["query"] == "什么是CNN"
    assert body["documents"] == docs
    assert body["top_n"] == 5          # 候选数(6) >= top_n(5)，不收敛
    assert body["return_documents"] is False


def test_index_mapping_and_descending():
    """API 的 index 映射为 (下标, 分数)，结果按分数降序。"""
    payload = {"results": [
        {"index": 2, "relevance_score": 0.95},
        {"index": 0, "relevance_score": 0.30},
    ]}
    svc, _ = _service_with_fake(payload)
    scored = svc.rerank_scores("q", ["a", "b", "c"], top_n=3)
    assert scored == [(2, 0.95), (0, 0.30)]


def test_top_n_capped_by_candidate_count():
    """top_n 超过候选数时收敛为候选数（API 约束 top_n <= len(documents)）。"""
    payload = {"results": [
        {"index": 0, "relevance_score": 0.9}, {"index": 1, "relevance_score": 0.5},
    ]}
    svc, fake = _service_with_fake(payload, top_n=5)
    svc.rerank_scores("q", ["a", "b"], top_n=5)
    assert fake.calls[-1][1]["top_n"] == 2


def test_rerank_chunks_updates_score_and_source():
    """高层 rerank：返回 chunk 的 score=relevance_score、source=rerank，按分降序。"""
    payload = {"results": [
        {"index": 1, "relevance_score": 0.88},
        {"index": 0, "relevance_score": 0.12},
    ]}
    svc, _ = _service_with_fake(payload)
    cands = [_chunk(10, "文本A"), _chunk(20, "文本B")]
    out = svc.rerank("q", cands, top_n=5)
    assert [c.chunk_id for c in out] == [20, 10]   # index1 -> chunk20 排前
    assert out[0].score == 0.88 and out[0].source == "rerank"
    assert out[1].score == 0.12 and out[1].source == "rerank"
    # 原候选的元数据保留（document_id 等）
    assert out[0].chunk_id == 20


def test_rerank_skips_empty_content():
    """content 为空的候选被跳过，index 基于「过滤后」的 documents 下标映射。"""
    payload = {"results": [{"index": 0, "relevance_score": 0.7}]}
    svc, fake = _service_with_fake(payload)
    cands = [_chunk(1, ""), _chunk(2, "有效正文")]   # chunk1 空正文被过滤
    out = svc.rerank("q", cands, top_n=5)
    assert fake.calls[-1][1]["documents"] == ["有效正文"]   # 只发有效正文
    assert [c.chunk_id for c in out] == [2]                # index0 -> chunk2


def test_rerank_preserves_metadata():
    """精排后保留原 chunk 的引用溯源元数据（document_id/page_no/section_title）。"""
    payload = {"results": [{"index": 0, "relevance_score": 0.66}]}
    svc, _ = _service_with_fake(payload)
    cands = [_chunk(5, "深度学习正文", document_id=50, page_no=3, section_title="第二章")]
    out = svc.rerank("q", cands, top_n=5)
    assert out[0].document_id == 50
    assert out[0].page_no == 3
    assert out[0].section_title == "第二章"


def test_empty_query_or_docs_returns_empty_without_request():
    """空 query / 空文档 / 全空正文：不发请求，返回 []。"""
    svc, fake = _service_with_fake({"results": []})
    assert svc.rerank_scores("", ["a"]) == []
    assert svc.rerank_scores("q", []) == []
    assert svc.rerank_scores("q", ["", "  "]) == []
    assert svc.rerank("", [_chunk(1, "x")]) == []
    assert svc.rerank("q", []) == []
    assert svc.rerank("q", [_chunk(1, ""), _chunk(2, "  ")]) == []
    assert fake.calls == []   # 从未发起 HTTP 请求


def test_http_error_raises_reranker_error():
    """API 返回 4xx/5xx（raise_for_status 抛 HTTPError）时转 RerankerError。"""
    svc, _ = _service_with_fake(None, status=500)
    with pytest.raises(RerankerError):
        svc.rerank_scores("q", ["a", "b"])


def test_invalid_json_raises_reranker_error():
    """响应体非法 JSON 时转 RerankerError。"""
    svc, _ = _service_with_fake(None, status=200)   # payload=None -> json() 抛 ValueError
    with pytest.raises(RerankerError):
        svc.rerank_scores("q", ["a"])


def test_missing_api_key_raises():
    """未配置有效 Key（占位符）时访问 client 抛 RerankerError。"""
    svc = RerankerService(api_key="sk-xxxx-placeholder")
    with pytest.raises(RerankerError):
        _ = svc.client


def test_default_params_from_settings():
    """默认 model / top_n / base_url 取自 settings。"""
    svc = RerankerService(api_key="sk-test")
    assert svc.model == settings.RERANKER_MODEL
    assert svc.top_n == settings.RERANK_TOP_N
    assert svc.base_url == settings.LLM_BASE_URL.rstrip("/")


# ---------------- 2. 连通性测试（需真实 Key） ----------------

@requires_api
def test_real_rerank_orders_by_relevance():
    """真实 API：与 query 相关的文档 relevance_score 更高、排在更前。"""
    svc = RerankerService()
    query = "什么是卷积神经网络 CNN"
    docs = [
        "今天天气晴朗，适合出去散步。",                        # 无关
        "卷积神经网络 CNN 通过卷积核逐层提取图像的空间层次特征。",  # 强相关
        "BM25 是一种基于词频与逆文档频率的稀疏检索算法。",       # 无关
    ]
    scored = svc.rerank_scores(query, docs, top_n=3)
    assert scored, "API 应返回非空结果"
    top_index, top_score = scored[0]
    assert top_index == 1, f"最相关文档(index1)应排第一，实际 {scored}"
    assert top_score > scored[-1][1], "首名分数应高于末名"
    assert svc.last_latency_ms > 0


@requires_api
def test_real_rerank_top_n_and_latency():
    """真实 API：15 对候选（RRF Top-M 规模），top_n=5 返回 5 条，记录端到端延迟。"""
    svc = RerankerService()
    docs = [f"这是第 {i} 段关于人工智能与机器学习的测试文本，用于评估重排序延迟。"
            for i in range(15)]
    scored = svc.rerank_scores("人工智能与机器学习", docs, top_n=5)
    assert len(scored) == 5
    assert all(0.0 <= s <= 1.0 for _, s in scored)
    assert svc.last_latency_ms > 0
    print(f"\n[rerank 15对候选 top_n=5 端到端延迟] {svc.last_latency_ms:.1f}ms")


@requires_api
def test_real_rerank_chunks():
    """真实 API：对 RetrievedChunk 精排，返回 Top-N，score/source 更新，最相关排首。"""
    svc = RerankerService()
    cands = [
        _chunk(1, "循环神经网络 RNN 处理序列数据，LSTM 用门控缓解梯度消失。"),
        _chunk(2, "卷积神经网络 CNN 擅长图像空间特征提取，用于分类与检测。"),
        _chunk(3, "Transformer 的自注意力机制能捕捉长距离依赖关系。"),
    ]
    out = svc.rerank("CNN 用于什么任务", cands, top_n=2)
    assert len(out) == 2
    assert out[0].chunk_id == 2, "与 CNN 最相关的 chunk2 应排第一"
    assert all(c.source == "rerank" for c in out)
    assert out[0].score >= out[1].score
