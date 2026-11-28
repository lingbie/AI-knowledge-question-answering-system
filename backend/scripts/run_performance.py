"""Day 43 性能测试：20 个 query 端到端延迟 + 各阶段耗时 + 5 并发测试

测试内容（与计划 Day 43 一致，方法口径与 run_evaluation.py 对齐）：
  1. 串行端到端：从评价集 4 个有答案类别（精确术语/语义改写/组合检索/跨Chunk）分层抽样
     每类 5 条共 20 条，走完整 RAG 链路 generate_answer（Query改写 -> BM25∥Dense -> RRF ->
     parent去重 -> Reranker -> LLM 生成），逐条记录 e2e 延迟与各阶段耗时
     （rewrite_ms / hybrid_ms / rerank_ms / retrieval_ms / llm_ms / tokens / refused）
  2. 5 并发：ThreadPoolExecutor(max_workers=5)，取串行阶段未拒答的 5 条 query，
     并发执行 R 轮（默认 3 轮 = 15 次请求），记录并发下 e2e / retrieval / llm 延迟、
     每轮墙钟时间与吞吐（req/s），与串行基线对比
  3. 验收判定：端到端 P95 < 10s（计划 W9 验收标准）

实现说明：
- 与 run_evaluation.py 相同的进程内方式执行（不依赖 HTTP 服务与 JWT），需 MySQL + Qdrant
  运行中、backend/.env 配置有效 SILICONFLOW_API_KEY
- 用捕获式 shim 包裹 rag_service.retrieve，拿到 RetrievalResult 的分阶段延迟，
  真实链路逻辑零改动；并发段只记录 AnswerResult 自带的 retrieval_ms / llm_ms（避免跨线程共享态）
- 先跑 1 条预热 query（不计入统计），消除 jieba 加载 / BM25 索引首次读盘 / 连接建立的影响

输出：data/eval/perf_results_day43.json（逐条明细 + 聚合统计 + 并发对比 + 验收判定），
控制台打印 Markdown 表格，供论文第 7 章性能测试小节引用。
运行（cwd=backend）：.\\venv\\Scripts\\python.exe scripts/run_performance.py
可选：--per-category N --rounds R --skip-concurrency --skip-serial
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.core.config import PROJECT_ROOT, settings  # noqa: E402
import app.services.rag.rag_service as rag_service  # noqa: E402
from app.core.database import SessionLocal  # noqa: E402
from app.services.rag.rag_service import generate_answer  # noqa: E402

DATASET_PATH = PROJECT_ROOT / "data" / "eval" / "eval_dataset.json"
DEFAULT_OUT = PROJECT_ROOT / "data" / "eval" / "perf_results_day43.json"

ANSWERABLE_CATEGORIES = ["精确术语", "语义改写", "组合检索", "跨Chunk"]
E2E_THRESHOLD_MS = 10_000  # 计划 W9 验收：端到端延迟 < 10 秒


# ---------------- 检索阶段延迟捕获 ----------------

_last_retrieval: rag_service.RetrievalResult | None = None
_orig_retrieve = rag_service.retrieve


def _capturing_retrieve(query, kb_id, **kwargs):
    """包裹 retrieve：透传真实链路，同时捕获最近一次 RetrievalResult 供取分阶段延迟。"""
    global _last_retrieval
    result = _orig_retrieve(query, kb_id, **kwargs)
    _last_retrieval = result
    return result


rag_service.retrieve = _capturing_retrieve


# ---------------- 统计工具 ----------------

def latency_stats(values_ms: list[float]) -> dict:
    """一组延迟的聚合统计：mean / median / p95 / min / max。"""
    if not values_ms:
        return {"n": 0}
    vs = sorted(values_ms)
    return {
        "n": len(vs),
        "mean": round(statistics.mean(vs), 1),
        "median": round(statistics.median(vs), 1),
        "p95": round(vs[min(len(vs) - 1, int(0.95 * (len(vs) - 1) + 0.999))], 1),
        "min": round(vs[0], 1),
        "max": round(vs[-1], 1),
    }


def sample_items(per_category: int) -> list[dict]:
    """分层抽样：4 个有答案类别各取前 N 条（保持评价集原顺序），共 4N 条。"""
    with open(DATASET_PATH, encoding="utf-8") as f:
        items = json.load(f)["items"]
    sampled: list[dict] = []
    for cat in ANSWERABLE_CATEGORIES:
        sampled.extend(it for it in items if it["category"] == cat)
    sampled = [it for it in sampled if it["category"] in ANSWERABLE_CATEGORIES]
    by_cat: dict[str, list[dict]] = {}
    for it in sampled:
        by_cat.setdefault(it["category"], []).append(it)
    out: list[dict] = []
    for cat in ANSWERABLE_CATEGORIES:
        out.extend(by_cat.get(cat, [])[:per_category])
    return out


# ---------------- 串行端到端 ----------------

def run_serial(items: list[dict]) -> list[dict]:
    """逐条走完整 RAG 链路，记录 e2e 与各阶段耗时。"""
    rows: list[dict] = []
    for i, it in enumerate(items, 1):
        db = SessionLocal()
        try:
            t0 = time.perf_counter()
            ans = generate_answer(it["query"], it["kb_id"], db=db)
            e2e_ms = (time.perf_counter() - t0) * 1000
        finally:
            db.close()
        ret = _last_retrieval
        row = {
            "id": it["id"],
            "category": it["category"],
            "kb_id": it["kb_id"],
            "query": it["query"],
            "e2e_ms": round(e2e_ms, 1),
            "rewrite_ms": round(ret.rewrite_ms, 1) if ret else None,
            "hybrid_ms": round(ret.hybrid_ms, 1) if ret else None,
            "rerank_ms": round(ret.rerank_ms, 1) if ret else None,
            "retrieval_ms": round(ans.retrieval_ms, 1),
            "llm_ms": round(ans.llm_ms, 1),
            "refused": ans.refused,
            "degraded": ans.degraded,
            "top_score": round(ans.top_score, 4) if ans.top_score is not None else None,
            "prompt_tokens": ans.prompt_tokens,
            "completion_tokens": ans.completion_tokens,
            "total_tokens": ans.total_tokens,
            "answer_preview": (ans.answer or "")[:80],
        }
        rows.append(row)
        print(
            f"[{i:2d}/{len(items)}] {it['id']} {it['category']} "
            f"e2e={row['e2e_ms']:.0f}ms (改写{row['rewrite_ms']} 混检{row['hybrid_ms']} "
            f"精排{row['rerank_ms']} 生成{row['llm_ms']}) "
            f"refused={row['refused']} tokens={row['total_tokens']}"
        )
    return rows


# ---------------- 5 并发测试 ----------------

def run_concurrency(queries: list[dict], workers: int, rounds: int) -> dict:
    """workers 并发执行 rounds 轮，返回逐条明细 + 每轮吞吐 + 聚合。"""
    rows: list[dict] = []
    per_round: list[dict] = []
    for r in range(1, rounds + 1):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(_run_one, q): q for q in queries
            }
            for fut, q in futures.items():
                row = fut.result()
                row["round"] = r
                rows.append(row)
                print(
                    f"  [round {r}] {q['id']} e2e={row['e2e_ms']:.0f}ms "
                    f"(检索{row['retrieval_ms']} 生成{row['llm_ms']})"
                )
        wall_ms = (time.perf_counter() - t0) * 1000
        per_round.append({
            "round": r,
            "wall_ms": round(wall_ms, 1),
            "requests": len(queries),
            "throughput_qps": round(len(queries) / (wall_ms / 1000), 3),
        })
        print(f"  round {r}: 墙钟 {wall_ms:.0f}ms，吞吐 {per_round[-1]['throughput_qps']} req/s")

    return {
        "workers": workers,
        "rounds": rounds,
        "requests_total": len(rows),
        "items": rows,
        "per_round": per_round,
        "aggregate": {
            "e2e": latency_stats([x["e2e_ms"] for x in rows]),
            "retrieval": latency_stats([x["retrieval_ms"] for x in rows]),
            "llm": latency_stats([x["llm_ms"] for x in rows]),
            "wall_ms_mean": round(statistics.mean(x["wall_ms"] for x in per_round), 1),
            "throughput_qps_mean": round(
                statistics.mean(x["throughput_qps"] for x in per_round), 3
            ),
        },
    }


def _run_one(item: dict) -> dict:
    """并发 worker：走完整 RAG 链路（含 LLM 生成），返回延迟明细。"""
    db = SessionLocal()
    try:
        t0 = time.perf_counter()
        ans = generate_answer(item["query"], item["kb_id"], db=db)
        e2e_ms = (time.perf_counter() - t0) * 1000
    finally:
        db.close()
    return {
        "id": item["id"],
        "category": item["category"],
        "kb_id": item["kb_id"],
        "query": item["query"],
        "e2e_ms": round(e2e_ms, 1),
        "retrieval_ms": round(ans.retrieval_ms, 1),
        "llm_ms": round(ans.llm_ms, 1),
        "refused": ans.refused,
        "degraded": ans.degraded,
        "total_tokens": ans.total_tokens,
    }


# ---------------- 汇总输出 ----------------

def print_summary(serial_rows: list[dict], conc: dict | None) -> None:
    ok_rows = [r for r in serial_rows if not r["refused"]]
    e2e_all = latency_stats([r["e2e_ms"] for r in serial_rows])
    e2e_ok = latency_stats([r["e2e_ms"] for r in ok_rows])

    if serial_rows:
        print("\n## 端到端延迟（串行，完整 RAG 链路）\n")
        print("| 指标 | 全部 | 正常作答（未拒答） |")
        print("|---|---|---|")
        print(f"| E2E 延迟(ms) | mean={e2e_all['mean']} median={e2e_all['median']} "
              f"p95={e2e_all['p95']} max={e2e_all['max']} "
              f"| mean={e2e_ok['mean']} median={e2e_ok['median']} "
              f"p95={e2e_ok['p95']} max={e2e_ok['max']} |")
        print("\n## 各阶段耗时（串行，未拒答 query）\n")
        print("| 阶段 | mean(ms) | median(ms) | p95(ms) | 占 E2E 比例(mean) |")
        print("|---|---|---|---|---|")
        denom = e2e_ok["mean"] or 1
        for key, label in [
            ("rewrite_ms", "Query 改写(LLM)"),
            ("hybrid_ms", "混合检索 BM25∥Dense+RRF"),
            ("rerank_ms", "Reranker 精排"),
            ("retrieval_ms", "检索合计"),
            ("llm_ms", "LLM 答案生成"),
        ]:
            st = latency_stats([r[key] for r in ok_rows if r.get(key) is not None])
            if st.get("n"):
                print(f"| {label} | {st['mean']} | {st['median']} | {st['p95']} "
                      f"| {st['mean'] / denom:.1%} |")

    if conc:
        ca = conc["aggregate"]
        base5 = [r["e2e_ms"] for r in ok_rows
                 if r["id"] in {q["id"] for q in conc.get("_sample_hint", [])}]
        print(f"\n## {conc['workers']} 并发测试（{conc['workers']} workers × "
              f"{conc['rounds']} 轮 = {conc['requests_total']} 次请求）\n")
        print("| 指标 | 并发 | 串行基线（同 5 条） |")
        print("|---|---|---|")
        c_e2e = ca["e2e"]
        s_mean = round(statistics.mean(base5), 1) if base5 else "-"
        print(f"| E2E mean(ms) | {c_e2e['mean']} | {s_mean} |")
        print(f"| E2E p95(ms) | {c_e2e['p95']} | - |")
        print(f"| E2E max(ms) | {c_e2e['max']} | - |")
        print(f"| 吞吐(req/s) | {ca['throughput_qps_mean']} | - |")

    p95_check = e2e_all["p95"] if e2e_all.get("n") else None
    passed = p95_check is not None and p95_check < E2E_THRESHOLD_MS
    print(f"\n## 验收判定（W9：端到端延迟 < 10s）\n")
    if p95_check is None:
        print("- 未执行串行测试，无法判定")
    else:
        print(f"- E2E P95 = {p95_check}ms，阈值 {E2E_THRESHOLD_MS}ms -> "
              f"{'通过' if passed else '未通过'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Day 43 性能测试")
    ap.add_argument("--per-category", type=int, default=5,
                    help="每个有答案类别抽样的 query 数（默认 5，4 类共 20 条）")
    ap.add_argument("--rounds", type=int, default=3, help="并发测试轮数（默认 3）")
    ap.add_argument("--workers", type=int, default=5, help="并发 worker 数（默认 5）")
    ap.add_argument("--skip-serial", action="store_true", help="跳过串行测试")
    ap.add_argument("--skip-concurrency", action="store_true", help="跳过并发测试")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    items = sample_items(args.per_category)
    print(f"评价集分层抽样 {len(items)} 条（{len(ANSWERABLE_CATEGORIES)} 类 × "
          f"{args.per_category}），Query 改写={settings.QUERY_REWRITE_ENABLED}，"
          f"Rerank parent 去重={settings.RERANK_PARENT_DEDUP}，"
          f"拒答阈值={settings.REFUSAL_TOP_SCORE_THRESHOLD}")

    # 预热 1 条（不计入统计）：jieba 词典 / BM25 索引读盘 / HTTP 连接建立
    print("预热中（1 条，不计入统计）...")
    db = SessionLocal()
    try:
        generate_answer(items[0]["query"], items[0]["kb_id"], db=db)
    finally:
        db.close()

    serial_rows: list[dict] = []
    if not args.skip_serial:
        print("\n=== 串行端到端测试 ===")
        serial_rows = run_serial(items)

    conc: dict | None = None
    if not args.skip_concurrency:
        print(f"\n=== 5 并发测试（{args.workers} workers × {args.rounds} 轮） ===")
        # 取串行阶段未拒答的前 5 条作为并发样本（并发段走完整链路才有对比意义）
        non_refused = [r for r in serial_rows if not r["refused"]] if serial_rows else []
        sample = [{"id": r["id"], "category": r["category"], "kb_id": r["kb_id"],
                   "query": r["query"]} for r in non_refused[:5]]
        if not sample:
            sample = [{"id": it["id"], "category": it["category"],
                       "kb_id": it["kb_id"], "query": it["query"]}
                      for it in items[:5]]
        conc = run_concurrency(sample, args.workers, args.rounds)
        conc["_sample_hint"] = sample  # 仅供控制台对比基线用，落盘前移除

    print_summary(serial_rows, conc)

    if conc is not None:
        conc.pop("_sample_hint", None)
    payload = {
        "meta": {
            "ran_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "purpose": "Day 43 性能测试：20 query 端到端延迟 + 各阶段耗时 + 5 并发",
            "dataset_version": json.loads(DATASET_PATH.read_text(encoding="utf-8"))
            ["meta"]["version"],
            "sampling": f"4 个有答案类别 × {args.per_category} 条（评价集原顺序前 N 条）",
            "config": {
                "query_rewrite_enabled": bool(settings.QUERY_REWRITE_ENABLED),
                "rerank_parent_dedup": bool(settings.RERANK_PARENT_DEDUP),
                "refusal_top_score_threshold": settings.REFUSAL_TOP_SCORE_THRESHOLD,
                "bm25_top_k": settings.BM25_TOP_K,
                "dense_top_k": settings.DENSE_TOP_K,
                "rrf_top_m": settings.RRF_TOP_M,
                "rerank_top_n": settings.RERANK_TOP_N,
                "llm_model": settings.LLM_MODEL,
            },
            "e2e_threshold_ms": E2E_THRESHOLD_MS,
        },
        "serial": {
            "aggregate": {
                "e2e_all": latency_stats([r["e2e_ms"] for r in serial_rows]),
                "e2e_answered": latency_stats(
                    [r["e2e_ms"] for r in serial_rows if not r["refused"]]),
                "rewrite": latency_stats(
                    [r["rewrite_ms"] for r in serial_rows
                     if not r["refused"] and r.get("rewrite_ms") is not None]),
                "hybrid": latency_stats(
                    [r["hybrid_ms"] for r in serial_rows
                     if not r["refused"] and r.get("hybrid_ms") is not None]),
                "rerank": latency_stats(
                    [r["rerank_ms"] for r in serial_rows
                     if not r["refused"] and r.get("rerank_ms") is not None]),
                "retrieval": latency_stats(
                    [r["retrieval_ms"] for r in serial_rows if not r["refused"]]),
                "llm": latency_stats(
                    [r["llm_ms"] for r in serial_rows if not r["refused"]]),
                "total_tokens": sum(r["total_tokens"] for r in serial_rows),
                "refused_count": sum(1 for r in serial_rows if r["refused"]),
            },
            "items": serial_rows,
        },
        "concurrency": conc,
        "acceptance": {
            "metric": "serial e2e p95",
            "value_ms": latency_stats([r["e2e_ms"] for r in serial_rows]).get("p95"),
            "threshold_ms": E2E_THRESHOLD_MS,
            "passed": bool(serial_rows)
            and latency_stats([r["e2e_ms"] for r in serial_rows]).get("p95", 1e9)
            < E2E_THRESHOLD_MS,
        },
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已落盘: {args.out}")


if __name__ == "__main__":
    main()
