"""拒答逻辑（Day 29）：两层拒答防线

第一层 硬拒答（不调用 LLM，省生成开销 + 避免无依据幻觉）：
- 检索无证据（chunks 为空）
- Reranker 精排成功（degraded=False）且首条 top_score < REFUSAL_TOP_SCORE_THRESHOLD

第二层 软拒答（生成后后处理检测，阈值无关的可靠兜底）：
- LLM 输出命中拒答标志（REFUSAL_TEXT / "无法回答" / "找不到相关" 等）则标记 refused=True
- Prompt 层已在 Day 27 约束模型证据不足时输出统一拒答话术

⚠ 阈值设计（Day 23 实测坑）：bge-reranker 的 relevance_score 对字面重叠敏感，语义改写类
正确检索（不含 gold 字面）即使排到 rank 1，top_score 也可能低至 0.011；固定 0.3 会全部误拒。
故 REFUSAL_TOP_SCORE_THRESHOLD 取保守低值（仅在近乎零相关时硬拒），确切阈值待评价集
"无答案类" query 的分数分布（Day 37-38）调优；且 degraded=True 时 top_score 是 RRF 分
（量纲不同、普遍偏小），绝不套用该阈值。
"""
from __future__ import annotations

from app.services.retrieval.retrieval_pipeline import RetrievalResult

# 证据不足时的统一拒答话术：Prompt 约束模型输出此句；单一来源，rag_service / stream_service 从此导入
REFUSAL_TEXT = "根据现有资料无法回答该问题。"

# 拒答标志检测词表：仅收录较强的拒答短语，避免「没有」「无法」等常见词单独出现时误判正常答案
REFUSAL_MARKERS: tuple[str, ...] = (
    REFUSAL_TEXT,
    "根据现有资料",
    "现有资料无法",
    "现有资料中",
    "资料无法",
    "资料不足",
    "资料中没有",
    "资料中未",
    "无法回答",
    "无法作答",
    "无法找到",
    "找不到相关",
    "没有找到相关",
    "未能找到",
    "抱歉，",
    "抱歉!",
    "抱歉：",
)


def is_refusal_answer(answer: str | None) -> bool:
    """第二层软拒答：检测模型输出是否为拒答（空输出也视为拒答）。"""
    text = (answer or "").strip()
    if not text:
        return True
    return any(m in text for m in REFUSAL_MARKERS)


def should_hard_refuse(retrieval: RetrievalResult, threshold: float) -> bool:
    """第一层硬拒答：无证据，或精排成功（degraded=False）但 top_score 低于阈值。

    degraded=True 时 top_score 为 RRF 分（量纲不同），不套用 relevance_score 阈值。
    """
    if not retrieval.chunks:
        return True
    if not retrieval.degraded:
        top = retrieval.top_score
        if top is not None and top < threshold:
            return True
    return False
