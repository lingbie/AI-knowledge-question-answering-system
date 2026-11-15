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

import re

from app.services.retrieval.retrieval_pipeline import RetrievalResult

# 证据不足时的统一拒答话术：Prompt 约束模型输出此句；单一来源，rag_service / stream_service 从此导入
REFUSAL_TEXT = "根据现有资料无法回答该问题。"

# 强标志：Prompt 约束的统一拒答话术。模型真拒答时整句输出，正常答案极少原样包含整句，
# 故在答案任意位置出现均判拒答
REFUSAL_STRONG_MARKERS: tuple[str, ...] = (REFUSAL_TEXT,)

# 弱标志：常见拒答措辞。正常答案正文也会出现「根据现有资料」「资料中未……请以教材为准」
# 等引用/免责措辞，全文子串匹配会误判（Day 43 性能测试实测：qa-014 B+树结点分裂、
# qa-009 过拟合均为 grounded 正常答案却被置 refused=True）——故弱标志仅在答案
# 第一句内匹配（Prompt 约束"直接回复"拒答话术，真拒答必以话术开头），且仅对短答案
# （不超过 REFUSAL_MAX_LEN_FOR_WEAK）生效：真拒答 = 整条答案就是拒答话术，必然较短；
# 长答案正文首句可能出现「当训练资料不足时模型会过拟合」等合法表述，不判拒答。
# 「根据现有资料」「现有资料中」这类引导语不再收录：单独出现多为引用资料的起手式而非拒答。
REFUSAL_WEAK_MARKERS: tuple[str, ...] = (
    "抱歉",
    "无法回答",
    "无法作答",
    "无法找到",
    "找不到相关",
    "没有找到相关",
    "未能找到",
    "资料不足",
    "资料中没有",
    "资料中未",
)
# 弱标志检测适用的答案长度上限：超过此长度的输出视为正常作答（只做强标志检测）
REFUSAL_MAX_LEN_FOR_WEAK = 120
# 首句切分（按中英文句末标点 / 换行）
_FIRST_SENTENCE_SPLIT = re.compile(r"[。！？!?\n]")


def is_refusal_answer(answer: str | None) -> bool:
    """第二层软拒答：检测模型输出是否为拒答（空输出也视为拒答）。

    分级检测：
    - 空答案 -> 拒答
    - 强标志（完整拒答话术）在答案任意位置出现 -> 拒答
    - 弱标志（拒答措辞）：仅当答案较短（<= REFUSAL_MAX_LEN_FOR_WEAK）且出现在
      第一句内才判拒答；出现在长答案或中后段的引用/免责措辞不判拒答（Day 43 误报回归）
    """
    text = (answer or "").strip()
    if not text:
        return True
    if any(m in text for m in REFUSAL_STRONG_MARKERS):
        return True
    if len(text) > REFUSAL_MAX_LEN_FOR_WEAK:
        return False
    first_sentence = _FIRST_SENTENCE_SPLIT.split(text, 1)[0]
    return any(m in first_sentence for m in REFUSAL_WEAK_MARKERS)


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
