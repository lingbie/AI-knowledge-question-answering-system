"""流式问答 TTFT（Time-To-First-Token）实测脚本

走真实 HTTP SSE 链路（POST /api/chat/stream），逐事件打点，分解首 token 前各阶段耗时：
  t0(发请求) -> meta -> status(retrieving) -> status(retrieved) -> status(generating)
  -> token(首个) -> citations -> done

口径：
- TTFT = 首个 token 事件到达时刻 - 请求发出时刻（用户感知首字延迟）
- 检索段 = status(retrieved) - status(retrieving)（应与 done.retrieval_ms 一致）
- 证据组装段 = status(generating) - status(retrieved)（parent 扩展/文档名/引用构造）
- LLM 首包段 = 首个 token - status(generating)
- E2E = done - t0

运行前先清空 Redis 中 qa:* QA 缓存，保证测的是真实链路而非缓存命中。
预热 1 条（不计入统计），消除 jieba / BM25 pkl 首载 / 连接建立影响。

输出：data/eval/ttft_results.json（--label 区分基线/优化后，逐条明细 + 聚合统计），
控制台打印 Markdown 表格。
运行（cwd=backend）：.\\venv\\Scripts\\python.exe scripts/measure_ttft.py --label baseline
可选：--n 5（评价集每类抽样条数） --base-url http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.core.config import PROJECT_ROOT  # noqa: E402

DATASET_PATH = PROJECT_ROOT / "data" / "eval" / "eval_dataset.json"
DEFAULT_OUT = PROJECT_ROOT / "data" / "eval" / "ttft_results.json"
ANSWERABLE_CATEGORIES = ["精确术语", "语义改写", "组合检索", "跨Chunk"]


def clear_qa_cache() -> int:
    """清空 qa:* QA 缓存（Redis SCAN + DEL），返回删除条数；失败仅告警不阻断。"""
    try:
        from app.core.redis import redis_client

        keys = list(redis_client.scan_iter("qa:*"))
        if keys:
            redis_client.delete(*keys)
        return len(keys)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 清空 QA 缓存失败（继续，可能测到缓存命中）：{e}")
        return 0


def sample_queries(n: int) -> list[dict]:
    """分层抽样：4 个有答案类别各取前 n 条。"""
    with open(DATASET_PATH, encoding="utf-8") as f:
        items = json.load(f)["items"]
    by_cat: dict[str, list[dict]] = {}
    for it in items:
        if it["category"] in ANSWERABLE_CATEGORIES:
            by_cat.setdefault(it["category"], []).append(it)
    out: list[dict] = []
    for cat in ANSWERABLE_CATEGORIES:
        out.extend(by_cat.get(cat, [])[:n])
    return out


def measure_one(client: httpx.Client, headers: dict, query: str, kb_id) -> dict:
    """对单条 query 走 SSE 流式问答并打点，返回事件时间线 dict。"""
    timeline: dict = {"query": query, "kb_id": kb_id, "events": []}
    payload = {"query": query}
    if kb_id is not None:
        payload["kb_id"] = kb_id

    t0 = time.perf_counter()
    first_token_at = None
    with client.stream(
        "POST", "/api/chat/stream", json=payload, headers=headers, timeout=120.0
    ) as resp:
        if resp.status_code != 200:
            timeline["error"] = f"HTTP {resp.status_code}"
            return timeline
        current_event = None
        for line in resp.iter_lines():
            now_ms = (time.perf_counter() - t0) * 1000
            if line.startswith("event:"):
                current_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and current_event:
                raw = line.split(":", 1)[1].strip()
                try:
                    data = json.loads(raw)
                except ValueError:
                    data = {}
                timeline["events"].append(
                    {"event": current_event, "t_ms": round(now_ms, 1), "data": data}
                )
                if current_event == "token" and first_token_at is None:
                    first_token_at = now_ms
                    timeline["first_token_data"] = data
                current_event = None

    timeline["ttft_ms"] = round(first_token_at, 1) if first_token_at is not None else None
    # 从事件序列提取阶段耗时（status 事件按 data.stage 区分阶段）
    by_event: dict = {}
    for e in timeline["events"]:
        by_event.setdefault(e["event"], []).append(e)
    done = (by_event.get("done") or [{}])[-1].get("data", {})
    timeline["retrieval_ms"] = done.get("retrieval_ms")
    timeline["llm_ms"] = done.get("llm_ms")
    timeline["refused"] = done.get("refused")
    timeline["e2e_ms"] = (by_event.get("done") or [{}])[-1].get("t_ms")

    def _stage(name: str) -> float | None:
        """status 事件按 data.stage 取首个该阶段的时间戳。"""
        for e in by_event.get("status", []):
            if e["data"].get("stage") == name:
                return e["t_ms"]
        return None

    timeline["retrieving_ms"] = _stage("retrieving")
    timeline["retrieved_ms"] = _stage("retrieved")
    timeline["generating_ms"] = _stage("generating")
    timeline["meta_ms"] = (by_event.get("meta") or [{}])[-1].get("t_ms")
    timeline["citations_ms"] = (by_event.get("citations") or [{}])[-1].get("t_ms")
    # 分段耗时
    if timeline["retrieved_ms"] and timeline["retrieving_ms"]:
        timeline["seg_retrieval"] = round(timeline["retrieved_ms"] - timeline["retrieving_ms"], 1)
    if timeline["generating_ms"] and timeline["retrieved_ms"]:
        timeline["seg_assemble"] = round(timeline["generating_ms"] - timeline["retrieved_ms"], 1)
    if first_token_at and timeline["generating_ms"]:
        timeline["seg_llm_ttft"] = round(first_token_at - timeline["generating_ms"], 1)
    if timeline["meta_ms"]:
        timeline["seg_http"] = round(timeline["meta_ms"], 1)
    return timeline


def agg(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    vs = sorted(values)
    return {
        "n": len(vs),
        "mean": round(statistics.mean(vs), 1),
        "median": round(statistics.median(vs), 1),
        "p95": round(vs[min(len(vs) - 1, int(0.95 * (len(vs) - 1) + 0.999))], 1),
        "min": round(vs[0], 1),
        "max": round(vs[-1], 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="流式问答 TTFT 实测")
    ap.add_argument("--n", type=int, default=2, help="每类别抽样条数（默认 2，共 8 条）")
    ap.add_argument("--label", default="run", help="结果标签（baseline / optimized）")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    with httpx.Client(base_url=base) as client:
        r = client.post("/api/auth/login", json={"username": "admin", "password": "admin123"})
        r.raise_for_status()
        token = r.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        items = sample_queries(args.n)
        removed = clear_qa_cache()
        print(f"已清空 QA 缓存 {removed} 条；抽样 {len(items)} 条 query")

        # 预热 1 条（不计入统计）
        warm = measure_one(client, headers, items[0]["query"], items[0]["kb_id"])
        if warm.get("ttft_ms"):
            print(f"预热完成 ttft={warm['ttft_ms']}ms（不计入）")
        clear_qa_cache()

        rows = []
        for i, it in enumerate(items, 1):
            row = measure_one(client, headers, it["query"], it["kb_id"])
            row["id"] = it["id"]
            row["category"] = it["category"]
            rows.append(row)
            seg = row.get("ttft_ms")
            print(
                f"[{i}/{len(items)}] {it['category']} ttft={seg}ms "
                f"http={row.get('seg_http')} 检索={row.get('seg_retrieval')} "
                f"组装={row.get('seg_assemble')} llm首包={row.get('seg_llm_ttft')} "
                f"e2e={row.get('e2e_ms')}ms"
            )

    ttfts = [r["ttft_ms"] for r in rows if r.get("ttft_ms")]
    segs = {
        "http_to_meta": agg([r["seg_http"] for r in rows if r.get("seg_http") is not None]),
        "retrieval": agg([r["seg_retrieval"] for r in rows if r.get("seg_retrieval")]),
        "assemble": agg([r["seg_assemble"] for r in rows if r.get("seg_assemble")]),
        "llm_first_token": agg([r["seg_llm_ttft"] for r in rows if r.get("seg_llm_ttft")]),
    }
    result = {
        "label": args.label,
        "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_url": base,
        "rows": rows,
        "aggregate": {"ttft": agg(ttfts), "e2e": agg([r["e2e_ms"] for r in rows if r.get("e2e_ms")]), "segments": segs},
    }
    out_path = DEFAULT_OUT.with_name(f"ttft_results_{args.label}.json")
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n## TTFT 聚合（label=%s）" % args.label)
    print("| 指标 | mean | median | p95 | min | max |")
    print("|---|---|---|---|---|---|")
    for name, st in [("TTFT(首token)", agg(ttfts)), ("E2E", result["aggregate"]["e2e"])] + list(segs.items()):
        if st.get("n"):
            print(
                f"| {name} | {st['mean']} | {st['median']} | {st['p95']} | {st['min']} | {st['max']} |"
            )
    print(f"\n结果已落盘：{out_path}")


if __name__ == "__main__":
    main()
