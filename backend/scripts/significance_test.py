"""检索方案显著性检验脚本（P0 评价口径修正配套）

对四方案检索实验结果（run_evaluation.py 的输出，如 eval_results_two_layer_dedup.json）
做配对显著性检验，回答「方案间差异是真实增益还是抽样波动」：

口径：
- 分析单元 = 评价集中每条有答案 query 的逐项指标（配对设计）
- MRR@10：每条 query 的倒数秩 RR@10 = 1/min(gold 首个排名, 上限 10)，未命中记 0
- Hit@k：该 query 的 gold 是否出现在 Top-k（二值配对 outcome）
- Wilcoxon 符号秩检验：MRR 差值（剔除 0 差值后按 |d| 排秩，正态近似 + 并列校正）
- Paired Bootstrap（默认 10000 次，固定种子可复现）：ΔMRR 均值的 95% CI 与双侧 p
- McNemar 精确检验（二项分布）：Hit@10 的配对二值差异（b=仅D命中 / c=仅对方命中）

结论判读约定（写入论文时）：
- p < 0.05 且 95% CI 不含 0 → 显著
- 0.05 ≤ p < 0.10 → 边缘显著（方向一致但受样本量限制）
- CI 含 0 → 不显著，只能描述方向不能声称增益

纯标准库实现（json/math/random/argparse），不引入 scipy 依赖。
输出：data/eval/significance_test_results.json（逐检验明细）+ 控制台 Markdown 表格。
运行（cwd=backend）：.\\venv\\Scripts\\python.exe scripts/significance_test.py
可选：--input ../data/eval/eval_results_two_layer_dedup.json --baselines B,C
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(_BACKEND))

from app.core.config import PROJECT_ROOT  # noqa: E402

DEFAULT_INPUT = PROJECT_ROOT / "data" / "eval" / "eval_results_two_layer_dedup.json"
DEFAULT_OUT = PROJECT_ROOT / "data" / "eval" / "significance_test_results.json"

MAIN = "D"  # 待检验方案（完整方案）
K_LIST = (1, 5, 10)


# ---------------- 指标提取 ----------------

def rr_at_k(ranks: list[int], k: int = 10) -> float:
    """单条 query 的倒数秩：gold 首个排名在 Top-k 内取 1/排名，否则 0。"""
    inside = [r for r in ranks if r <= k]
    return 1.0 / min(inside) if inside else 0.0


def hit_at_k(ranks: list[int], k: int) -> int:
    return 1 if any(r <= k for r in ranks) else 0


# ---------------- 检验实现（纯标准库） ----------------

def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def wilcoxon_signed_rank(xs: list[float], ys: list[float]) -> dict:
    """Wilcoxon 符号秩检验，正态近似 + 并列校正。返回 (n非零, W, z, p)。"""
    d = [x - y for x, y in zip(xs, ys) if x != y]
    n = len(d)
    if n == 0:
        return {"n_nonzero": 0, "w": 0.0, "z": 0.0, "p_value": 1.0}
    absd = sorted((abs(v), i) for i, v in enumerate(d))
    ranks = [0.0] * n
    tie_sizes: dict[int, int] = {}
    i = 0
    while i < n:
        j = i
        while j < n and absd[j][0] == absd[i][0]:
            j += 1
        r = (i + 1 + j) / 2  # 平均秩
        for t in range(i, j):
            ranks[absd[t][1]] = r
        if j - i > 1:
            tie_sizes[j - i] = tie_sizes.get(j - i, 0) + 1
        i = j
    w = sum(ranks[idx] for idx in range(n) if d[idx] > 0)
    mu = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - sum(t**3 - t for t in tie_sizes.values()) / 24
    if var <= 0:
        return {"n_nonzero": n, "w": w, "z": 0.0, "p_value": 1.0}
    z = (w - mu) / math.sqrt(var)
    return {"n_nonzero": n, "w": w, "z": z, "p_value": min(2 * (1 - _norm_cdf(abs(z))), 1.0)}


def mcnemar_exact(b: int, c: int) -> float:
    """McNemar 精确检验：b=仅方案命中数, c=仅基线命中数，双侧 p。"""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / (2**n)
    return min(2 * tail, 1.0)


def paired_bootstrap(xs: list[float], ys: list[float], iters: int = 10000, seed: int = 42) -> dict:
    """配对 bootstrap：Δ均值 的 95% 百分位 CI 与双侧 p。"""
    rng = random.Random(seed)
    n = len(xs)
    diffs = [x - y for x, y in zip(xs, ys)]
    boots = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        boots.append(mean(xs[i] for i in idx) - mean(ys[i] for i in idx))
    boots.sort()
    p_le = sum(1 for b in boots if b <= 0) / iters
    p_ge = sum(1 for b in boots if b >= 0) / iters
    return {
        "iterations": iters,
        "seed": seed,
        "delta_mean": mean(diffs),
        "ci95_low": boots[int(0.025 * iters)],
        "ci95_high": boots[int(0.975 * iters)],
        "p_value": min(2 * min(p_le, p_ge), 1.0),
    }


# ---------------- 主流程 ----------------

def sensitivity_table(items: list[dict]) -> dict:
    """@1/@5/@10 敏感性：各方案 Hit@k / GoldRecall@k / MRR@10（child 与 parent 双口径）。"""
    table: dict[str, dict] = {}
    for scheme in sorted({s for it in items for s in it["schemes"]}):
        entry: dict[str, dict] = {}
        for key, tag in (("ranks", ""), ("ranks_parent", "_parent")):
            for k in K_LIST:
                hits = [hit_at_k(it["schemes"][scheme][key], k) for it in items]
                recalls = [
                    len([r for r in it["schemes"][scheme][key] if r <= k]) / len(it["gold_chunk_ids"])
                    for it in items
                ]
                entry[f"hit{k}{tag}"] = mean(hits)
                entry[f"gold_recall{k}{tag}"] = mean(recalls)
            entry[f"mrr10{tag}"] = mean(rr_at_k(it["schemes"][scheme][key]) for it in items)
        table[scheme] = entry
    return table


def compare_pair(items: list[dict], main: str, other: str, bootstrap_iters: int, seed: int) -> dict:
    """一个配对（main vs other）的全部检验：child 与 parent 双口径。"""
    out: dict[str, dict] = {}
    for key, tag in (("ranks", "child"), ("ranks_parent", "parent")):
        rr_m = [rr_at_k(it["schemes"][main][key]) for it in items]
        rr_o = [rr_at_k(it["schemes"][other][key]) for it in items]
        wins = sum(1 for x, y in zip(rr_m, rr_o) if x > y)
        losses = sum(1 for x, y in zip(rr_m, rr_o) if x < y)
        ties = len(rr_m) - wins - losses

        # Hit@10 的 McNemar 配对计数
        h_m = [hit_at_k(it["schemes"][main][key], 10) for it in items]
        h_o = [hit_at_k(it["schemes"][other][key], 10) for it in items]
        b = sum(1 for x, y in zip(h_m, h_o) if x and not y)
        c = sum(1 for x, y in zip(h_m, h_o) if not x and y)

        out[tag] = {
            "metric": "MRR@10 / Hit@10",
            "delta_mrr10": mean(rr_m) - mean(rr_o),
            "win_tie_loss": [wins, ties, losses],
            "wilcoxon": wilcoxon_signed_rank(rr_m, rr_o),
            "bootstrap": paired_bootstrap(rr_m, rr_o, bootstrap_iters, seed),
            "mcnemar_hit10": {
                "main_only_hit": b,
                "other_only_hit": c,
                "p_value": mcnemar_exact(b, c),
            },
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="检索方案配对显著性检验")
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="run_evaluation 输出的结果 JSON")
    ap.add_argument("--baselines", default="B,C", help="与主方案（D）对比的基线，逗号分隔")
    ap.add_argument("--main", default=MAIN, help="待检验的完整方案标识")
    ap.add_argument("--bootstrap-iters", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    items = data["answerable_items"]
    n = len(items)
    baselines = [b.strip().upper() for b in args.baselines.split(",") if b.strip()]

    result = {
        "input": str(args.input),
        "ran_at": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_answerable_queries": n,
        "main_scheme": args.main,
        "baselines": baselines,
        "methods": "Wilcoxon signed-rank (normal approx, tie-corrected) / paired bootstrap / McNemar exact",
        "sensitivity": sensitivity_table(items),
        "comparisons": {
            other: compare_pair(items, args.main, other, args.bootstrap_iters, args.seed)
            for other in baselines
        },
    }

    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # 控制台 Markdown 摘要
    print(f"\n## 显著性检验（主方案 {args.main}，n={n} 条有答案 query，bootstrap {args.bootstrap_iters} 次）\n")
    for other, comp in result["comparisons"].items():
        for tag in ("child", "parent"):
            t = comp[tag]
            bw = t["bootstrap"]
            print(f"### {args.main} vs {other}（{tag} 口径）")
            print(f"- ΔMRR@10 = {t['delta_mrr10']:+.4f}，胜负平 = {t['win_tie_loss']}")
            print(f"- Wilcoxon p = {t['wilcoxon']['p_value']:.4f}（n_nonzero={t['wilcoxon']['n_nonzero']}）")
            print(f"- Bootstrap 95% CI = [{bw['ci95_low']:+.4f}, {bw['ci95_high']:+.4f}]，p = {bw['p_value']:.4f}")
            m = t["mcnemar_hit10"]
            print(f"- McNemar Hit@10：{args.main} 独有 {m['main_only_hit']} / 对方独有 {m['other_only_hit']}，p = {m['p_value']:.4f}")
            print()
    print("敏感性表：")
    hdr = ["方案"] + [f"Hit@{k}" for k in K_LIST] + [f"GoldRecall@{k}" for k in K_LIST] + ["MRR@10"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for scheme, e in result["sensitivity"].items():
        row = [scheme]
        row += [f"{e[f'hit{k}']:.1%}" for k in K_LIST]
        row += [f"{e[f'gold_recall{k}']:.1%}" for k in K_LIST]
        row += [f"{e['mrr10']:.4f}"]
        print("| " + " | ".join(row) + " |")
    print(f"\n结果已写入 {args.out}")


if __name__ == "__main__":
    main()
