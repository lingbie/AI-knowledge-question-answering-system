"""答案层评价（论文核心表）：50 条评价集跑完整 RAG 链路 -> 人工判定 -> 聚合指标

检索指标（run_evaluation.py 的 Recall@5 / MRR@10）只说明"找没找到证据"，不说明"答案对不对"。
本脚本补上答案层口径，分两步：

  1. --generate（默认）：逐条跑完整链路（检索 + 拒答判定 + RAG 生成 + 引用），
     把系统答案、引用、是否拒答与 gold_answer 并排导出为 CSV 判定模板（answer_score /
     citation_score / note 三列留空，人工填写）。
  2. --score：读回填好的 CSV，聚合答案正确率、引用准确率、正确拒答率与误拒率，
     输出 data/eval/answer_eval_*.json 并在控制台打印 Markdown 表（可直接粘进论文）。

判定口径（人工填两列）：
  - answer_score：1=正确（与 gold_answer 语义一致）/ 0.5=部分正确（遗漏或多余但不矛盾）/ 0=错误
  - citation_score：1=引用支撑答案（文档与页码正确）/ 0=引用错位、缺失支撑或无引用
  - 无答案类不填 answer_score，改判 refused（系统是否拒答），脚本据此算正确拒答率

运行（cwd=backend）：
  .\\venv\\Scripts\\python.exe scripts/run_answer_eval.py --generate            # 导出判定模板
  .\\venv\\Scripts\\python.exe scripts/run_answer_eval.py --score               # 汇总已填模板
  .\\venv\\Scripts\\python.exe scripts/run_answer_eval.py --generate --model Qwen/Qwen2.5-72B-Instruct
需 MySQL + Qdrant + Redis 运行中，backend/.env 配置有效 SILICONFLOW_API_KEY。
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.core.config import PROJECT_ROOT, settings  # noqa: E402
from app.core.database import SessionLocal  # noqa: E402
from app.services.llm.siliconflow_service import LLMService  # noqa: E402
from app.services.rag.citation_service import build_citations  # noqa: E402
from app.services.rag.rag_service import generate_answer  # noqa: E402

DATASET_PATH = PROJECT_ROOT / "data" / "eval" / "eval_dataset.json"
EVAL_DIR = PROJECT_ROOT / "data" / "eval"

# CSV 列：前 11 列为脚本产出（只读），后 3 列由人工填写
OUTPUT_COLUMNS = [
    "id", "category", "difficulty", "kb_id", "query", "gold_answer",
    "system_answer", "refused", "citation_list", "top_score", "latency_s",
    "answer_score", "citation_score", "note",
]
MANUAL_COLUMNS = ("answer_score", "citation_score", "note")


def _model_slug(model: str) -> str:
    """模型名转文件名安全片段：deepseek-ai/DeepSeek-V3 -> DeepSeek-V3。"""
    slug = model.split("/")[-1]
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in slug) or "model"


def _citation_text(citations: list[dict]) -> str:
    """引用压缩成一行（文档名-页码#chunk_id），便于在 CSV 里人工核对。"""
    parts = []
    for c in citations:
        name = c.get("document_name") or f"文档{c.get('document_id')}"
        page = c.get("page_no")
        parts.append(f"{name}-p{page}#{c.get('chunk_id')}" if page else f"{name}#{c.get('chunk_id')}")
    return " | ".join(parts)


# ---------------- 步骤一：生成判定模板 ----------------

def generate_template(args: argparse.Namespace) -> Path:
    """逐条跑完整 RAG 链路，导出 CSV 判定模板与原始结果 JSON。"""
    with open(args.dataset, encoding="utf-8") as f:
        data = json.load(f)
    items = data["items"]
    if args.limit:
        items = items[: args.limit]

    llm = LLMService(model=args.model) if args.model else None
    model_name = llm.model if llm else settings.LLM_MODEL
    print(f"评价集 {len(items)} 条，模型 {model_name}，"
          f"拒答阈值 {settings.REFUSAL_TOP_SCORE_THRESHOLD}，"
          f"Query 改写={'开' if settings.QUERY_REWRITE_ENABLED else '关'}")

    rows: list[dict] = []
    raw: list[dict] = []
    db = SessionLocal()
    try:
        for i, it in enumerate(items, 1):
            t0 = time.perf_counter()
            try:
                ans = generate_answer(it["query"], it.get("kb_id"), db=db, llm=llm)
                citations = build_citations(ans.chunks, ans.doc_names)
                row = {
                    "id": it["id"], "category": it["category"],
                    "difficulty": it.get("difficulty", ""), "kb_id": it.get("kb_id"),
                    "query": it["query"], "gold_answer": it["gold_answer"],
                    "system_answer": ans.answer.replace("\n", " "),
                    "refused": "1" if ans.refused else "0",
                    "citation_list": _citation_text(citations),
                    "top_score": "" if ans.top_score is None else round(ans.top_score, 4),
                    "latency_s": round(time.perf_counter() - t0, 2),
                    "answer_score": "", "citation_score": "", "note": "",
                }
                raw.append({
                    "id": it["id"], "category": it["category"], "kb_id": it.get("kb_id"),
                    "query": it["query"], "answer": ans.answer, "refused": ans.refused,
                    "citations": citations, "top_score": ans.top_score,
                    "degraded": ans.degraded, "retrieval_ms": round(ans.retrieval_ms, 1),
                    "llm_ms": round(ans.llm_ms, 1), "total_tokens": ans.total_tokens,
                    "error": None,
                })
                flag = "拒答" if ans.refused else f"{len(citations)}引用"
                print(f"[{i:2d}/{len(items)}] {it['id']} {it['category']} {flag} "
                      f"{row['latency_s']}s")
            except Exception as exc:  # noqa: BLE001 - 单条失败不中断整轮评测
                row = {
                    "id": it["id"], "category": it["category"],
                    "difficulty": it.get("difficulty", ""), "kb_id": it.get("kb_id"),
                    "query": it["query"], "gold_answer": it["gold_answer"],
                    "system_answer": f"（生成失败：{exc}）", "refused": "",
                    "citation_list": "", "top_score": "", "latency_s": "",
                    "answer_score": "", "citation_score": "", "note": "",
                }
                raw.append({"id": it["id"], "category": it["category"],
                            "query": it["query"], "error": str(exc)})
                print(f"[{i:2d}/{len(items)}] {it['id']} 失败：{exc}")
            rows.append(row)
    finally:
        db.close()

    csv_path = args.csv or (EVAL_DIR / f"answer_eval_{_model_slug(model_name)}.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig：Excel 直接双击打开不乱码；QUOTE_ALL 保护答案里的逗号与换行
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)

    raw_path = EVAL_DIR / f"answer_eval_{_model_slug(model_name)}_raw.json"
    raw_path.write_text(json.dumps({
        "meta": {
            "dataset_version": data["meta"]["version"],
            "ran_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model_name,
            "refusal_threshold": settings.REFUSAL_TOP_SCORE_THRESHOLD,
            "query_rewrite": bool(settings.QUERY_REWRITE_ENABLED),
            "n": len(items),
        },
        "items": raw,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n判定模板: {csv_path}")
    print(f"原始结果: {raw_path}")
    print("请填写 answer_score（1/0.5/0）与 citation_score（1/0）后运行 --score 汇总。")
    return csv_path


# ---------------- 步骤二：读回判定并聚合 ----------------

def _num(v: str) -> float | None:
    """解析人工分数：空/非法值返回 None（跳过不计入分母）。"""
    v = (v or "").strip()
    if not v:
        return None
    try:
        x = float(v)
    except ValueError:
        return None
    return x if x in (0.0, 0.5, 1.0) else None


def score(csv_path: Path, out: Path | None = None) -> dict:
    """读回已填分的 CSV，聚合答案层指标并按类别分组。"""
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"CSV 为空：{csv_path}")

    answerable = [r for r in rows if r["category"] != "无答案"]
    no_answer = [r for r in rows if r["category"] == "无答案"]

    ans_scores = [(r, _num(r.get("answer_score", ""))) for r in answerable]
    ans_scored = [(r, s) for r, s in ans_scores if s is not None]
    cit_scores = [(r, _num(r.get("citation_score", ""))) for r in answerable if r["refused"] != "1"]
    cit_scored = [(r, s) for r, s in cit_scores if s is not None]
    refused_answerable = sum(1 for r in answerable if r["refused"] == "1")
    refused_no_answer = sum(1 for r in no_answer if r["refused"] == "1")

    def _rate(num: int, den: int) -> float | None:
        return round(num / den, 4) if den else None

    metrics = {
        "n_items": len(rows),
        "n_answerable": len(answerable),
        "n_no_answer": len(no_answer),
        "answer_scored": len(ans_scored),
        "answer_accuracy": _rate(sum(s for _, s in ans_scored), len(ans_scored)),
        "citation_scored": len(cit_scored),
        "citation_accuracy": _rate(sum(s for _, s in cit_scored), len(cit_scored)),
        "false_refusal_rate": _rate(refused_answerable, len(answerable)),
        "correct_refusal_rate": _rate(refused_no_answer, len(no_answer)),
    }
    # 平均响应时间：多条模型的对比表里一并给出（CSV 由 generate 阶段写入 latency_s）
    lat = sorted(float(r["latency_s"]) for r in rows if (r.get("latency_s") or "").strip())
    if lat:
        metrics["avg_latency_s"] = round(statistics.mean(lat), 2)
        metrics["p50_latency_s"] = round(statistics.median(lat), 2)
        metrics["p95_latency_s"] = round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 2)

    # 端到端正确率：有答案类按答案得分、无答案类按"是否正确拒答"合并（分母为全部条目）
    e2e = [s for _, s in ans_scored] + [1.0 if r["refused"] == "1" else 0.0 for r in no_answer]
    metrics["end2end_accuracy"] = round(sum(e2e) / len(e2e), 4) if e2e else None

    by_cat: dict[str, dict] = {}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        if cat == "无答案":
            n_ref = sum(1 for r in sub if r["refused"] == "1")
            by_cat[cat] = {"n": len(sub), "answer_accuracy": None,
                           "citation_accuracy": None,
                           "refusal_rate": _rate(n_ref, len(sub))}
            continue
        a_s = [_num(r.get("answer_score", "")) for r in sub]
        a_s = [s for s in a_s if s is not None]
        c_s = [_num(r.get("citation_score", "")) for r in sub if r["refused"] != "1"]
        c_s = [s for s in c_s if s is not None]
        by_cat[cat] = {
            "n": len(sub),
            "answer_accuracy": _rate(sum(a_s), len(a_s)),
            "citation_accuracy": _rate(sum(c_s), len(c_s)),
            "refusal_rate": _rate(sum(1 for r in sub if r["refused"] == "1"), len(sub)),
        }

    payload = {
        "meta": {
            "csv": str(csv_path),
            "model": csv_path.stem.removeprefix("answer_eval_"),
            "scored_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "criteria": "answer_score 1/0.5/0；citation_score 1/0；无答案类只判拒答",
        },
        "metrics": metrics,
        "by_category": by_cat,
    }

    print(f"\n## 答案层评价（{csv_path.name}，已判定 {metrics['answer_scored']}/"
          f"{metrics['n_answerable']} 条有答案）\n")
    print("| 指标 | 值 |")
    print("|---|---|")
    print(f"| 答案正确率（有答案类） | {_pct(metrics['answer_accuracy'])} |")
    print(f"| 引用准确率（有答案且未拒答） | {_pct(metrics['citation_accuracy'])} |")
    print(f"| 误拒率（有答案类被判拒答） | {_pct(metrics['false_refusal_rate'])} |")
    print(f"| 正确拒答率（无答案类） | {_pct(metrics['correct_refusal_rate'])} |")
    print(f"| 端到端正确率（含拒答） | {_pct(metrics['end2end_accuracy'])} |")
    if metrics["avg_latency_s"] is not None:
        print(f"| 平均响应时间 | {metrics['avg_latency_s']:.2f} s |")
        print(f"| 中位 / P95 响应时间 | {metrics['p50_latency_s']:.2f} / "
              f"{metrics['p95_latency_s']:.2f} s |")
    print("\n## 分类别\n")
    print("| 类别 | n | 答案正确率 | 引用准确率 | 拒答率 |")
    print("|---|---|---|---|---|")
    for cat, v in by_cat.items():
        print(f"| {cat} | {v['n']} | {_pct(v['answer_accuracy'])} "
              f"| {_pct(v['citation_accuracy'])} | {_pct(v['refusal_rate'])} |")

    if out is None:
        out = EVAL_DIR / f"{csv_path.stem}_score.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n汇总已落盘: {out}")
    if metrics["answer_scored"] < metrics["n_answerable"]:
        print(f"注意：仍有 {metrics['n_answerable'] - metrics['answer_scored']} 条有答案样本未填 answer_score。")
    return payload


def _pct(v: float | None) -> str:
    return "—" if v is None else f"{v:.1%}"


def compare(paths: list[Path] | None = None) -> None:
    """多模型对比：读取各模型 answer_eval_<model>_score.json，打印同评价集对比表。"""
    paths = paths or sorted(EVAL_DIR.glob("answer_eval_*_score.json"))
    if not paths:
        raise SystemExit("未找到 *_score.json：请先各模型 --generate 并填分后 --score")
    print("\n## 多模型对比（同一评价集）\n")
    print("| 模型 | 样本 | 答案正确率 | 引用准确率 | 误拒率 | 正确拒答率 | 端到端正确率 | 平均延迟 |")
    print("|---|---|---|---|---|---|---|---|")
    for p in paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        m, meta = d["metrics"], d["meta"]
        lat = m.get("avg_latency_s")
        lat_text = f"{lat:.2f} s" if lat is not None else "—"
        print(f"| {meta.get('model') or p.stem} | {m['n_items']} "
              f"| {_pct(m.get('answer_accuracy'))} | {_pct(m.get('citation_accuracy'))} "
              f"| {_pct(m.get('false_refusal_rate'))} | {_pct(m.get('correct_refusal_rate'))} "
              f"| {_pct(m.get('end2end_accuracy'))} | {lat_text} |")


def main() -> None:
    ap = argparse.ArgumentParser(description="答案层评价：生成判定模板 / 汇总答案层指标")
    ap.add_argument("--generate", action="store_true", help="跑完整 RAG 链路并导出人工判定 CSV")
    ap.add_argument("--score", action="store_true", help="读回已填分的 CSV 并汇总指标")
    ap.add_argument("--compare", action="store_true",
                    help="汇总 data/eval 下所有 answer_eval_*_score.json，输出多模型对比表")
    ap.add_argument("--dataset", type=Path, default=DATASET_PATH)
    ap.add_argument("--csv", type=Path, default=None, help="判定模板路径（默认按模型名生成）")
    ap.add_argument("--out", type=Path, default=None, help="汇总 JSON 路径")
    ap.add_argument("--model", type=str, default=None,
                    help="覆盖 LLM_MODEL（多模型对比用，如 Qwen/Qwen2.5-72B-Instruct）")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 条（冒烟用）")
    args = ap.parse_args()

    if args.compare:
        compare()
    elif args.score:
        target = args.csv or (EVAL_DIR / f"answer_eval_{_model_slug(args.model or settings.LLM_MODEL)}.csv")
        score(target, args.out)
    else:
        generate_template(args)


if __name__ == "__main__":
    main()
