"""Query 改写（加分项 3）：检索前用硅基流动 LLM 将口语化问题改写为精确检索查询

- 收益：口语化/语义改写类 query 与语料词面差距大，BM25（词项匹配）与 Dense（语义匹配）
  召回都会受损；改写后术语更贴近语料表述，两路召回质量提升
- 成本：单次约 100 tokens、延迟约 0.3-0.5s；论文对比实验（改写前后 Recall@5/MRR）
  通过 settings.QUERY_REWRITE_ENABLED 或 retrieve(rewrite=...) 开关切换
- 可靠性设计（与检索链路降级哲学一致）：改写是增强非必需——任何异常（网络/超时/空输出/
  输出跑偏）一律回退原始 query，检索链路绝不中断
- 与拒答的关系：改写只改词面不改语义，只会让 top_score 更贴语料（升高），0.25 硬拒答
  阈值标定于原始 query 分数分布，不会因改写产生误放行（被改写 query 的拒答只会更严格）
"""
from __future__ import annotations

import logging
import re
import time

from app.core.config import settings
from app.services.llm.siliconflow_service import LLMError, LLMService

logger = logging.getLogger(__name__)

# 改写 Prompt：只改词面不改语义，输出单行查询（Day 27 Prompt 风格：明确约束 + 输出格式）
_REWRITE_SYSTEM = (
    "你是检索查询改写器。将用户的口语化问题改写为一条适合知识库检索的精确查询。要求：\n"
    "1. 保留问题原意与全部关键概念，将口语表述改写为规范术语表述\n"
    "2. 保留原文中的英文术语（如 Self-Attention、Transformer、RRF），不翻译不改动\n"
    "3. 去除口语填充词与礼貌用语；不得添加原文没有的限定条件或新概念\n"
    "4. 只输出改写后的查询文本本身：一行、无引号、无解释、无前后缀"
)

# 改写输出质量护栏：超过此长度视为模型跑偏（解释/列表/复读），回退原始 query
_MAX_REWRITE_LEN = 120
# 原始 query 超过此长度视为已是精确长查询（改写收益低、截断风险高），跳过改写
_MAX_INPUT_LEN = 200
# 输出仅保留首行，去除包裹引号与常见前后缀污染
_CLEAN_RE = re.compile(r"""^["'“”『』「」\s]+|["'“”『』「」\s]+$""")
_PREFIX_RE = re.compile(r"^(改写[后为]?[:：]|查询[:：]|检索[:：])\s*")

_llm: LLMService | None = None


def _get_llm() -> LLMService:
    """惰性单例（测试可注入 mock，生产首次调用才建 OpenAI 客户端）。"""
    global _llm
    if _llm is None:
        _llm = LLMService()
    return _llm


def rewrite_query(
    query: str,
    *,
    llm: LLMService | None = None,
    enabled: bool | None = None,
) -> tuple[str, float]:
    """改写检索查询，返回 (生效查询, 改写延迟 ms)。

    - 未启用 / 空 query / 超长 query：原样返回（延迟 0）
    - LLM 调用失败或输出无效（空 / 超长 / 前后缀污染清洗后为空）：回退原始 query
    - llm 参数可注入 mock（测试隔离）；enabled 参数覆盖配置开关（对比实验用）
    """
    original = (query or "").strip()
    use = settings.QUERY_REWRITE_ENABLED if enabled is None else enabled
    if not use or not original or len(original) > _MAX_INPUT_LEN:
        return original, 0.0

    svc = llm or _get_llm()
    t0 = time.perf_counter()
    try:
        resp = svc.chat(
            original,
            system=_REWRITE_SYSTEM,
            temperature=settings.QUERY_REWRITE_TEMPERATURE,
            max_tokens=settings.QUERY_REWRITE_MAX_TOKENS,
        )
    except LLMError:
        logger.warning("Query 改写失败，回退原始 query: %r", original, exc_info=True)
        return original, (time.perf_counter() - t0) * 1000
    latency_ms = (time.perf_counter() - t0) * 1000

    # 清洗：取首行（防多行解释）-> 去首尾引号/空白 -> 去常见"改写："类前缀
    lines = (resp.content or "").strip().splitlines()
    rewritten = lines[0].strip() if lines else ""
    rewritten = _CLEAN_RE.sub("", _PREFIX_RE.sub("", rewritten)).strip()
    if not rewritten or len(rewritten) > _MAX_REWRITE_LEN:
        logger.warning("Query 改写输出无效（空或超长 %d 字），回退原始 query: %r",
                       len(rewritten), original)
        return original, latency_ms

    if rewritten == original:
        logger.info("Query 已是精确表述，改写无变化: %r", original)
        return original, latency_ms
    logger.info("Query 改写完成 latency=%.0fms %r -> %r", latency_ms, original, rewritten)
    return rewritten, latency_ms


# 多轮追问改写 Prompt：把带指代的追问还原成独立查询（语义补全），而不是回答它
_CONTEXT_REWRITE_SYSTEM = (
    "你是检索查询改写器。请结合【对话历史】，把用户的最新追问改写为一条可以独立检索的查询。要求：\n"
    "1. 把「它 / 这个 / 上述方法 / 该算法」等指代替换为历史中明确的对象，补全省略的主语\n"
    "2. 保留最新问题的全部关键概念；只输出查询，不要回答问题，不要添加历史之外的新概念\n"
    "3. 只输出改写后的查询文本本身：一行、无引号、无解释、无前后缀"
)

# 参与改写的历史条数与其单条截断长度（追问一般只需上一轮问答）
_CONTEXT_TURNS = 4
_CONTEXT_MSG_CHARS = 300


def contextualize_query(
    query: str,
    history: list[dict],
    *,
    llm: LLMService | None = None,
) -> tuple[str, float]:
    """多轮追问改写：结合历史把「它的复杂度是多少」补全为可独立检索的查询。

    返回 (检索查询, 改写延迟 ms)：
    - 无历史 / 空 query / 超长 query：原样返回（延迟 0），首轮问答零额外开销
    - 只改写**检索**用的 query；生成仍用用户原话 + 历史（见 rag_service.build_rag_messages）
    - 异常或输出无效（空 / 超长 / 清洗后为空）一律回退原始 query，链路不中断
    """
    original = (query or "").strip()
    if not history or not original or len(original) > _MAX_INPUT_LEN:
        return original, 0.0

    lines = []
    for m in history[-_CONTEXT_TURNS:]:
        role = "用户" if m.get("role") == "user" else "助手"
        lines.append(f"{role}：{(m.get('content') or '')[: _CONTEXT_MSG_CHARS]}")
    prompt = (
        "【对话历史】\n" + "\n".join(lines) +
        f"\n\n【最新问题】\n{original}\n\n请输出可独立检索的查询。"
    )

    svc = llm or _get_llm()
    t0 = time.perf_counter()
    try:
        resp = svc.chat(
            prompt,
            system=_CONTEXT_REWRITE_SYSTEM,
            temperature=settings.QUERY_REWRITE_TEMPERATURE,
            max_tokens=settings.QUERY_REWRITE_MAX_TOKENS,
        )
    except LLMError:
        logger.warning("追问改写失败，回退原始 query: %r", original, exc_info=True)
        return original, (time.perf_counter() - t0) * 1000
    latency_ms = (time.perf_counter() - t0) * 1000

    lines_out = (resp.content or "").strip().splitlines()
    rewritten = lines_out[0].strip() if lines_out else ""
    rewritten = _CLEAN_RE.sub("", _PREFIX_RE.sub("", rewritten)).strip()
    if not rewritten or len(rewritten) > _MAX_REWRITE_LEN:
        logger.warning("追问改写输出无效（空或超长 %d 字），回退原始 query: %r",
                       len(rewritten), original)
        return original, latency_ms
    logger.info("追问改写完成 latency=%.0fms %r -> %r", latency_ms, original, rewritten)
    return rewritten, latency_ms
