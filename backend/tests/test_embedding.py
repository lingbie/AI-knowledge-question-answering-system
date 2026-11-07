"""Day 11 Embedding 集成测试

真实调用硅基流动 API（需 backend/.env 配置有效 SILICONFLOW_API_KEY）。
未配置或仍为占位符时整体跳过，避免离线环境失败。

运行（backend 目录下）：
    .\\venv\\Scripts\\python.exe -m pytest tests/test_embedding.py -v -s
"""
import json
import math
import time

import pytest

from app.core.config import PROJECT_ROOT, settings
from app.services.retrieval.embedding import (
    MAX_BATCH_SIZE,
    MAX_INPUT_TOKENS,
    EmbeddingService,
    clip_to_token_limit,
    estimate_api_tokens,
)


def _key_configured() -> bool:
    k = settings.SILICONFLOW_API_KEY
    return bool(k) and not k.startswith("sk-xxxx")


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


pytestmark = pytest.mark.skipif(
    not _key_configured(), reason="未配置有效 SILICONFLOW_API_KEY"
)


@pytest.fixture(scope="module")
def svc() -> EmbeddingService:
    return EmbeddingService()


def test_embed_single_dimension(svc):
    """单条文本 -> 1024 维 float 向量。"""
    vec = svc.encode_one("人工智能是研究如何让机器模拟人类智能的学科")
    assert isinstance(vec, list)
    assert settings.EMBEDDING_DIM == 1024
    assert len(vec) == 1024
    assert all(isinstance(x, float) for x in vec)


def test_embed_batch(svc):
    """批量 10 条 -> 10 个 1024 维向量。"""
    texts = [f"这是第 {i} 条用于测试的中文文本，主题是人工智能与检索。" for i in range(10)]
    vecs = svc.encode(texts)
    assert len(vecs) == 10
    assert all(len(v) == 1024 for v in vecs)


def test_embed_empty(svc):
    """空列表 -> 空列表（不触发 API 调用）。"""
    assert svc.encode([]) == []


def test_overlong_input_succeeds_after_clip(svc):
    """回归：单条远超 512 token 的文本（OCR 代码/公式混排典型产物）必须能拿到向量。

    修复前：硅基流动对超限输入返回 HTTP 400，一坏 chunk 打断整库建库（Qdrant 零向量）。
    修复后：发送前裁切到 MAX_INPUT_TOKENS 以内，正常返回 1024 维向量。
    """
    long_cjk = "过拟合是指模型在训练集上表现良好但在新数据上表现变差。" * 60  # ~1500 字
    mixed = ("梯度下降 update " * 120) + "conv2=tf.nn.relu(conv2) yi=∑（x-w)" * 40
    for text in (long_cjk, mixed):
        assert estimate_api_tokens(text) > MAX_INPUT_TOKENS  # 确保真的超限
        vecs = svc.encode([text])
        assert len(vecs) == 1 and len(vecs[0]) == settings.EMBEDDING_DIM


def test_clip_keeps_short_text_untouched():
    """未超限文本原样返回（包含空串/None 转正后的空串）。"""
    for text in ("", "混合检索结合 BM25", "a" * 100):
        assert clip_to_token_limit(text) == text


def test_clip_result_within_token_limit():
    """裁切结果估算必在上限内：纯中文、OCR 中英/代码混排两类都要盖住。"""
    cases = [
        "知" * 1200,
        ("中文说明 " * 20) + ("conv2=tf.nn.relu(" * 200),
        "机器学习" * 300 + " " + "loss function gradient " * 120,
    ]
    for text in cases:
        clipped = clip_to_token_limit(text)
        assert estimate_api_tokens(clipped) <= MAX_INPUT_TOKENS, text[:20]
        assert len(clipped) < len(text)  # 确实发生了截断


def test_estimate_is_conservative_for_non_cjk():
    """非中文字符的估算比切分用的「每 4 字 1 token」更严（否则 OCR 乱排会越过上限）。"""
    latin = "x" * 1000
    assert estimate_api_tokens(latin) > len(latin) // 4


def test_embed_order_preserved(svc):
    """批量返回顺序与输入一致：同文本批量向量与单条向量高度重合。"""
    a = "苹果是一种常见的水果"
    b = "机器学习是人工智能的一个重要分支"
    pair = svc.encode([a, b])
    solo_a = svc.encode_one(a)
    solo_b = svc.encode_one(b)
    assert _cos(pair[0], solo_a) > 0.999
    assert _cos(pair[1], solo_b) > 0.999
    # 交叉相似度应显著低于自身
    assert _cos(pair[0], solo_b) < _cos(pair[0], solo_a)


def test_embed_over_max_batch_auto_split(svc):
    """超过 32 条自动分批（37 -> 32 + 5），结果数量与维度正确。"""
    n = MAX_BATCH_SIZE + 5
    texts = [f"第 {i} 条文本，涉及深度学习与信息检索技术。" for i in range(n)]
    vecs = svc.encode(texts)
    assert len(vecs) == n
    assert all(len(v) == 1024 for v in vecs)


def test_semantic_similarity(svc):
    """语义相近文本的余弦相似度应高于不相关文本（验证 embedding 有效性）。"""
    q = "什么是注意力机制"
    related = "Attention 机制让模型聚焦于输入序列中重要的部分"
    unrelated = "今天天气晴朗，非常适合外出散步"
    vq, vr, vu = svc.encode([q, related, unrelated])
    assert _cos(vq, vr) > _cos(vq, vu)


def test_latency_baseline(svc):
    """记录单条 vs batch 的 API 调用延迟基线，写入 data/processed/ 供论文引用。"""
    single_text = "混合检索结合 BM25 与稠密向量检索的优势"
    batch_texts = [f"第 {i} 条：知识问答系统的检索与重排序技术。" for i in range(16)]

    # 预热一次，排除首次 TLS/连接建立开销对基线的干扰
    svc.encode_one("预热连接")

    t0 = time.perf_counter()
    svc.encode_one(single_text)
    single_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    svc.encode(batch_texts)
    batch_ms = (time.perf_counter() - t0) * 1000

    baseline = {
        "model": settings.EMBEDDING_MODEL,
        "dim": settings.EMBEDDING_DIM,
        "single_text_ms": round(single_ms, 1),
        "batch_size": len(batch_texts),
        "batch_total_ms": round(batch_ms, 1),
        "batch_ms_per_text": round(batch_ms / len(batch_texts), 1),
    }
    out_dir = PROJECT_ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "embedding_latency_baseline.json").write_text(
        json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n[Embedding 延迟基线]", baseline)
    assert single_ms > 0 and batch_ms > 0
