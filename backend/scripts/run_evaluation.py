"""Day 38 正式效果对比实验：50 条评价集 × 四方案递进（A/B/C/D）

四方案（与 Day 19-23 的 10 query 对照实验口径一致，逐级递进、增益可单独归因）：
  A 仅 BM25（稀疏召回基线）           -> bm25_search(top_k=20)
  B 仅 Dense 向量检索（语义召回基线）  -> dense_search(top_k=20)
  C = A + B 的 RRF 融合（混合检索）    -> hybrid_search()（内含并行双路 + rrf_fuse Top-M=15）
  D = C + Reranker 重排序（最终方案）  -> retrieval_pipeline.retrieve()（Top-N=10 便于 MRR@10）

指标：Recall@5（top5 内命中任一 gold 的比例）、GoldRecall@5（gold 命中比例的均值，跨 Chunk 类更公允）、
MRR@10（首个 gold 排名倒数的均值）、各方案延迟（A/B/C 计时，D 用 RetrievalResult 分阶段延迟）。
无答案类：对每个知识库分别跑 A/B/C/D，记录各方案 top1 分数分布（D 的 relevance_score 分布用于
Day 39 标定 REFUSAL_TOP_SCORE_THRESHOLD；A/B/C 量纲各异仅作参考），并输出阈值建议。

输出：data/eval/eval_results_day38.json（逐条明细 + 聚合指标 + 无答案分数分布 + 阈值建议），
控制台打印 Markdown 对比表格，供论文第 7 章与 Day 39 实验分析引用。

需 MySQL + Qdrant 运行中、backend/.env 配置有效 SILICONFLOW_API_KEY（D 方案调 Reranker API）。
运行（cwd=backend）：.\\venv\\Scripts\\python.exe scripts/run_evaluation.py
可选：--limit N --schemes ABCD --no-answer-kb 1110（无答案类只跑单个 KB，省 API）
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.core.config import PROJECT_ROOT, settings  # noqa: E402
from app.services.rerank.reranker_service import RerankerService  # noqa: E402
from app.services.retrieval.bm25_retriever import bm25_search  # noqa: E402
from app.services.retrieval.dense_retriever import dense_search  # noqa: E402
from app.services.retrieval.hybrid_search import hybrid_search  # noqa: E402
from app.services.retrieval.retrieval_pipeline import retrieve  # noqa: E402
from app.services.retrieval.query_rewriter import rewrite_query  # noqa: E402

DATASET_PATH = PROJECT_ROOT / "data" / "eval" / "eval_dataset.json"
DEFAULT_OUT = PROJECT_ROOT / "data" / "eval" / "eval_results_day38.json"

SCHEME_NAMES = {
    "A": "仅BM25",
    "B": "仅Dense",
    "C": "RRF融合",
    "D": "RRF+Reranker",
}
MRR_K = 10  # MRR 截断深度
RERANK_TOP_N = 10  # D 方案取 Top-10，便于与 A/B/C 同深度比较 MRR@10


# ---------------- 检索执行 ----------------

def run_scheme(scheme: str, query: str, kb_id: int | None) -> dict:
    """执行单方案检索，返回 {ids, scores, latency_ms, extra}。"""
    if scheme == "A":
        t0 = time.perf_counter()
        hits = bm25_search(query, kb_id=kb_id, top_k=20)
        ms = (time.perf_counter() - t0) * 1000
        return {"ids": [h.chunk_id for h in hits], "scores": [h.score for h in hits],
                "latency_ms": ms, "extra": {}}
    if scheme == "B":
        t0 = time.perf_counter()
        hits = dense_search(query, kb_id=kb_id, top_k=20)
        ms = (time.perf_counter() - t0) * 1000
        return {"ids": [h.chunk_id for h in hits], "scores": [h.score for h in hits],
                "latency_ms": ms, "extra": {}}
    if scheme == "C":
        t0 = time.perf_counter()
        hits = hybrid_search(query, kb_id=kb_id)
        ms = (time.perf_counter() - t0) * 1000
        return {"ids": [h.chunk_id for h in hits], "scores": [h.score for h in hits],
                "latency_ms": ms, "extra": {}}
    if scheme == "D":
        result = retrieve(query, kb_id=kb_id, top_n=RERANK_TOP_N)
        return {
            "ids": [h.chunk_id for h in result.chunks],
            "scores": [h.score for h in result.chunks],
            "latency_ms": result.total_ms,
            "extra": {
                "hybrid_ms": result.hybrid_ms,
                "rerank_ms": result.rerank_ms,
                "degraded": result.degraded,
                "rrf_top_score": result.rrf_hits[0].score if result.rrf_hits else None,
            },
        }
    raise ValueError(f"未知方案: {scheme}")


# ---------------- 指标计算 ----------------

def gold_ranks(ids: list[int], gold: list[int]) -> list[int]:
    """gold chunk 在返回列表中的名次（1-based，未命中则不含）。"""
    pos = {cid: i + 1 for i, cid in enumerate(ids)}
    return sorted(pos[g] for g in gold if g in pos)


def hit_at_5(ranks: list[int]) -> bool:
    return any(r <= 5 for r in ranks)


def mrr_at_10(ranks: list[int]) -> float:
    return 1.0 / ranks[0] if ranks and ranks[0] <= MRR_K else 0.0


# ---------------- parent 级口径（双层结构专用） ----------------
# child 粒度下多个 gold child 常同属一个 parent（RAG 层扩展后上下文等价），
# child 级 MRR 会惩罚并不存在的排序差异；parent 级口径把命中与 gold 都映射到
# parent 去重后再计算，更贴近真实答案体验。
_CHILD_PARENT: dict[int, int] = {}


def load_child_parent_map() -> None:
    """一次性加载 child -> parent 映射（仅双层 child；存量单层 chunk 不在表中，按自身计）。"""
    global _CHILD_PARENT
    from app.core.database import SessionLocal
    from app.models import DocumentChunk

    db = SessionLocal()
    try:
        rows = (
            db.query(DocumentChunk.id, DocumentChunk.parent_chunk_id)
            .filter(
                DocumentChunk.chunk_type == "child",
                DocumentChunk.parent_chunk_id.isnot(None),
            )
            .all()
        )
        _CHILD_PARENT = dict(rows)
    finally:
        db.close()
    print(f"parent 级口径：child->parent 映射 {len(_CHILD_PARENT)} 条")


def to_parent_ids(ids: list[int]) -> list[int]:
    """chunk id 序列映射到 parent id 序列并去重（保持首现顺序；无映射的按自身计）。"""
    seen: set[int] = set()
    out: list[int] = []
    for cid in ids:
        p = _CHILD_PARENT.get(cid, cid)
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


# ---------------- 评测主体 ----------------

def evaluate_answerable(item: dict, schemes: list[str]) -> dict:
    """有答案条目：四方案各跑一遍，算指标。"""
    gold = item["gold_chunk_ids"]
    gold_parents = set(to_parent_ids(gold))
    out: dict = {}
    for s in schemes:
        r = run_scheme(s, item["query"], item["kb_id"])
        ranks = gold_ranks(r["ids"], gold)
        ranks_p = gold_ranks(to_parent_ids(r["ids"]), sorted(gold_parents))
        out[s] = {
            "ranks": ranks,
            "hit@5": hit_at_5(ranks),
            "gold_recall@5": sum(1 for rk in ranks if rk <= 5) / len(gold),
            "mrr@10": mrr_at_10(ranks),
            "ranks_parent": ranks_p,
            "hit@5_parent": hit_at_5(ranks_p),
            "mrr@10_parent": mrr_at_10(ranks_p),
            "latency_ms": round(r["latency_ms"], 1),
            "top1_score": r["scores"][0] if r["scores"] else None,
            **r["extra"],
        }
    return out


def evaluate_no_answer(item: dict, schemes: list[str], kb_ids: list[int]) -> dict:
    """无答案条目：对每个 KB 跑一遍，记录各方案 top1 分数分布（用于拒答阈值标定）。"""
    per_kb: dict = {}
    for kb in kb_ids:
        per_kb[str(kb)] = {}
        for s in schemes:
            r = run_scheme(s, item["query"], kb)
            per_kb[str(kb)][s] = {
                "top1_score": r["scores"][0] if r["scores"] else None,
                "top1_chunk_id": r["ids"][0] if r["ids"] else None,
                "latency_ms": round(r["latency_ms"], 1),
                **r["extra"],
            }
    return {"per_kb": per_kb}


def aggregate(rows: list[dict], schemes: list[str]) -> dict:
    """聚合有答案条目的指标与延迟。"""
    agg: dict = {}
    for s in schemes:
        hit = [r["schemes"][s]["hit@5"] for r in rows]
        grec = [r["schemes"][s]["gold_recall@5"] for r in rows]
        mrr = [r["schemes"][s]["mrr@10"] for r in rows]
        mrr_p = [r["schemes"][s]["mrr@10_parent"] for r in rows]
        hit_p = [r["schemes"][s]["hit@5_parent"] for r in rows]
        lat = [r["schemes"][s]["latency_ms"] for r in rows]
        agg[s] = {
            "scheme_name": SCHEME_NAMES[s],
            "n": len(rows),
            "hit@5": round(sum(hit) / len(hit), 4) if hit else 0.0,
            "gold_recall@5": round(sum(grec) / len(grec), 4) if grec else 0.0,
            "mrr@10": round(sum(mrr) / len(mrr), 4) if mrr else 0.0,
            "hit@5_parent": round(sum(hit_p) / len(hit_p), 4) if hit_p else 0.0,
            "mrr@10_parent": round(sum(mrr_p) / len(mrr_p), 4) if mrr_p else 0.0,
            "latency_ms_avg": round(statistics.mean(lat), 1) if lat else 0.0,
            "latency_ms_p95": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 1) if lat else 0.0,
        }
    return agg


def aggregate_by_category(rows: list[dict], schemes: list[str]) -> dict:
    """分类别聚合（论文第 7 章分析用：哪类 query 哪个方案强）。"""
    cats = sorted({r["category"] for r in rows})
    by_cat: dict = {}
    for c in cats:
        sub = [r for r in rows if r["category"] == c]
        by_cat[c] = {
            "n": len(sub),
            **{
                s: {
                    "hit@5": round(sum(x["schemes"][s]["hit@5"] for x in sub) / len(sub), 4),
                    "mrr@10": round(sum(x["schemes"][s]["mrr@10"] for x in sub) / len(sub), 4),
                }
                for s in schemes
            },
        }
    return by_cat


def threshold_advice(answerable_rows: list[dict], no_answer_rows: list[dict]) -> dict | None:
    """拒答阈值建议：D 方案 top1_score（relevance_score 0~1）上，取
    无答案类最大分与有答案类最小分的中点（仅当二者可分时给出）。"""
    ans = [r["schemes"]["D"]["top1_score"] for r in answerable_rows
           if r.get("schemes", {}).get("D", {}).get("top1_score") is not None]
    na = [kb["D"]["top1_score"] for r in no_answer_rows
          for kb in r["per_kb"].values() if kb.get("D", {}).get("top1_score") is not None]
    if not ans or not na:
        return None
    ans_min, na_max = min(ans), max(na)
    advice: dict = {
        "metric": "scheme D top1 relevance_score",
        "answerable_min": round(ans_min, 4),
        "answerable_max": round(max(ans), 4),
        "no_answer_min": round(min(na), 4),
        "no_answer_max": round(na_max, 4),
        "separable": ans_min > na_max,
    }
    if advice["separable"]:
        advice["suggested_threshold"] = round((ans_min + na_max) / 2, 4)
    return advice


def print_summary(agg: dict, by_cat: dict, advice: dict | None) -> None:
    """控制台打印 Markdown 对比表（可直接粘进论文草稿）。"""
    print("\n## 四方案对比（Recall@5 / MRR@10，含 parent 级口径）\n")
    print("| 方案 | Hit@5 | GoldRecall@5 | MRR@10 | Hit@5(parent) | MRR@10(parent) | 平均延迟(ms) | P95延迟(ms) |")
    print("|---|---|---|---|---|---|---|---|")
    for s, a in agg.items():
        print(f"| {s} {a['scheme_name']} | {a['hit@5']:.2%} | {a['gold_recall@5']:.2%} "
              f"| {a['mrr@10']:.4f} | {a['hit@5_parent']:.2%} | {a['mrr@10_parent']:.4f} "
              f"| {a['latency_ms_avg']} | {a['latency_ms_p95']} |")
    print("\n## 分类别 Hit@5\n")
    cats = list(by_cat.keys())
    header = "| 类别 | n | " + " | ".join(f"{s} {SCHEME_NAMES[s]}" for s in agg) + " |"
    print(header)
    print("|---" * (len(agg) + 2) + "|")
    for c in cats:
        row = by_cat[c]
        cells = " | ".join(f"{row[s]['hit@5']:.0%}" for s in agg)
        print(f"| {c} | {row['n']} | {cells} |")
    if advice:
        print("\n## 拒答阈值建议（D 方案 top1 relevance_score）\n")
        for k, v in advice.items():
            print(f"- {k}: {v}")


def main() -> None:
    ap = argparse.ArgumentParser(description="50 条评价集四方案效果对比")
    ap.add_argument("--dataset", type=Path, default=DATASET_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--schemes", type=str, default="ABCD", help="要跑的方案，如 AB 或 ABCD")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 条（冒烟用）")
    ap.add_argument("--no-answer-kb", type=int, default=None,
                    help="无答案类只在该 KB 上跑（省 API；默认对全部 KB 跑）")
    ap.add_argument("--skip-no-answer", action="store_true", help="跳过无答案类")
    ap.add_argument("--skip-answerable", action="store_true", help="跳过有答案类（只标定拒答阈值用）")
    ap.add_argument("--rewrite", action="store_true",
                    help="启用 Query 改写（加分项 3）：每条 query 先经 LLM 改写再评测，"
                         "与不带本参数的基线结果对比即为改写前后效果")
    args = ap.parse_args()
    schemes = list(args.schemes.upper())

    with open(args.dataset, encoding="utf-8") as f:
        data = json.load(f)
    items = data["items"]
    answerable = [] if args.skip_answerable else [it for it in items if it["category"] != "无答案"]
    no_answer = [] if args.skip_no_answer else [it for it in items if it["category"] == "无答案"]
    if args.limit:
        answerable = answerable[: args.limit]
        no_answer = no_answer[: args.limit]

    all_kbs: list[int] = []
    if no_answer:
        from app.models import KnowledgeBase
        from app.core.database import SessionLocal
        db = SessionLocal()
        try:
            all_kbs = [kb.id for kb in db.query(KnowledgeBase.id).order_by(KnowledgeBase.id)]
        finally:
            db.close()
        if args.no_answer_kb:
            all_kbs = [args.no_answer_kb]

    print(f"评价集 {len(items)} 条（有答案 {len(answerable)} / 无答案 {len(no_answer)}），"
          f"方案 {schemes}，无答案 KB 范围 {all_kbs or '跳过'}，"
          f"Query 改写={'开' if args.rewrite else '关'}，"
          f"Rerank候选parent去重={'开' if settings.RERANK_PARENT_DEDUP else '关'}")
    load_child_parent_map()

    answerable_rows: list[dict] = []
    for i, it in enumerate(answerable, 1):
        # Query 改写（加分项 3）：与方案无关，每条只改写一次，四个方案共用改写后 query
        q_effective, rewrite_ms = rewrite_query(it["query"], enabled=args.rewrite)
        res = evaluate_answerable({**it, "query": q_effective}, schemes)
        answerable_rows.append({"id": it["id"], "category": it["category"],
                                "kb_id": it["kb_id"], "query": it["query"],
                                "rewritten_query": q_effective if args.rewrite else None,
                                "rewrite_ms": round(rewrite_ms, 1) if args.rewrite else None,
                                "gold_chunk_ids": it["gold_chunk_ids"], "schemes": res})
        flags = " ".join(
            f"{s}={'√' if res[s]['hit@5'] else '×'}@{res[s]['ranks'][:1] or '-'}" for s in schemes
        )
        print(f"[{i:2d}/{len(answerable)}] {it['id']} {it['category']} {flags}")

    no_answer_rows: list[dict] = []
    for i, it in enumerate(no_answer, 1):
        q_effective, _ = rewrite_query(it["query"], enabled=args.rewrite)
        res = evaluate_no_answer({**it, "query": q_effective}, schemes, all_kbs)
        no_answer_rows.append({"id": it["id"], "category": it["category"],
                               "query": it["query"],
                               "rewritten_query": q_effective if args.rewrite else None,
                               "per_kb": res["per_kb"]})
        d_scores = [kb["D"]["top1_score"] for kb in res["per_kb"].values()]
        print(f"[{i:2d}/{len(no_answer)}] {it['id']} 无答案×{len(all_kbs)}KB "
              f"D top1 最高分 {max((s for s in d_scores if s is not None), default=None)}")

    agg = aggregate(answerable_rows, schemes)
    by_cat = aggregate_by_category(answerable_rows, schemes)
    advice = threshold_advice(answerable_rows, no_answer_rows)
    print_summary(agg, by_cat, advice)

    payload = {
        "meta": {
            "dataset_version": data["meta"]["version"],
            "ran_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "schemes": {s: SCHEME_NAMES[s] for s in schemes},
            "metrics": "Recall@5=hit any gold in top5; GoldRecall@5=fraction of gold in top5; "
                       "MRR@10=mean reciprocal rank of first gold within top10; "
                       "*_parent=gold/命中块映射回 parent 去重后的同口径指标（双层结构下更贴近答案体验）",
            "mrr_k": MRR_K,
            "rerank_top_n": RERANK_TOP_N,
            "rerank_parent_dedup": bool(settings.RERANK_PARENT_DEDUP),
            "no_answer_kb_scope": all_kbs,
            "query_rewrite": bool(args.rewrite),
        },
        "aggregate": agg,
        "by_category": by_cat,
        "threshold_advice": advice,
        "answerable_items": answerable_rows,
        "no_answer_items": no_answer_rows,
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已落盘: {args.out}")


if __name__ == "__main__":
    main()
