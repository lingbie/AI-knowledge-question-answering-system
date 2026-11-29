# -*- coding: utf-8 -*-
"""双人标注一致性检验（Cohen's Kappa）。

用法：
    .\\backend\\venv\\Scripts\\python.exe backend/scripts/calc_kappa.py \
        --human data/eval/answer_eval_DeepSeek-V3_human.csv \
        --ai data/eval/answer_eval_DeepSeek-V3_ai.csv

对 answer_score（1/0.5/0）与 citation_score（1/0）两个维度分别计算：
  - 原始一致率（observed agreement）
  - Cohen's Kappa（未加权）
  - 线性加权 Kappa（answer_score 为序数变量时补充报告）
  - 分歧条目清单（仲裁用）
无答案类（answer_score 两份均为空）不参与计算。
"""
import argparse
import csv
import itertools
import json
from pathlib import Path


def load_scores(path: Path) -> dict:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return {r["id"]: r for r in rows}


def _confusion(rater1, rater2, categories):
    idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    mat = [[0] * k for _ in range(k)]
    for a, b in zip(rater1, rater2):
        mat[idx[a]][idx[b]] += 1
    return mat


def kappa_unweighted(rater1, rater2, categories):
    """未加权 Cohen's Kappa。"""
    n = len(rater1)
    k = len(categories)
    mat = _confusion(rater1, rater2, categories)
    po = sum(mat[i][i] for i in range(k)) / n
    pe = 0.0
    for i in range(k):
        pe += (sum(mat[i]) / n) * (sum(mat[j][i] for j in range(k)) / n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def weighted_kappa(rater1, rater2, categories, weight_fn):
    """加权 Cohen's Kappa（weight_fn(i, j, k) -> 权重，对角线为 0）。"""
    n = len(rater1)
    k = len(categories)
    mat = _confusion(rater1, rater2, categories)
    num_obs = num_exp = 0.0
    for i, j in itertools.product(range(k), repeat=2):
        w = weight_fn(i, j, k)
        num_obs += w * mat[i][j] / n
        num_exp += w * (sum(mat[i]) / n) * (sum(mat[j][i] for j in range(k)) / n)
    return 1 - num_obs / num_exp if num_exp > 0 else float("nan")


def linear_w(i, j, k):
    return abs(i - j) / (k - 1) if k > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", required=True)
    ap.add_argument("--ai", required=True)
    ap.add_argument("--out", default="data/eval/kappa_results.json")
    args = ap.parse_args()

    human = load_scores(Path(args.human))
    ai = load_scores(Path(args.ai))
    common = sorted(set(human) & set(ai))

    results = {"n_common": len(common)}
    for dim in ("answer_score", "citation_score"):
        pairs = []
        for rid in common:
            h, a = human[rid][dim].strip(), ai[rid][dim].strip()
            if h == "" and a == "":   # 无答案类双方均空，跳过
                continue
            pairs.append((rid, h or "(空)", a or "(空)"))
        cats = sorted({p[1] for p in pairs} | {p[2] for p in pairs})
        h_ratings = [p[1] for p in pairs]
        a_ratings = [p[2] for p in pairs]
        agree = sum(1 for p in pairs if p[1] == p[2])
        res = {
            "n": len(pairs),
            "categories": cats,
            "agreement_rate": round(agree / len(pairs), 4),
            "kappa": round(kappa_unweighted(h_ratings, a_ratings, cats), 4),
            "disagreements": [
                {"id": rid, "human": h, "ai": a}
                for rid, h, a in pairs if h != a
            ],
        }
        # answer_score 为序数变量，补线性加权 Kappa
        if dim == "answer_score":
            res["kappa_linear_weighted"] = round(
                weighted_kappa(h_ratings, a_ratings, cats, linear_w), 4)
        results[dim] = res

    out = Path(args.out)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"共同样本 {len(common)} 条")
    for dim in ("answer_score", "citation_score"):
        r = results[dim]
        print(f"\n## {dim}（n={r['n']}, 类别 {r['categories']}）")
        extra = f"，线性加权 κ={r.get('kappa_linear_weighted')}" if "kappa_linear_weighted" in r else ""
        print(f"  原始一致率 : {r['agreement_rate']:.2%}")
        print(f"  Cohen's κ  : {r['kappa']}{extra}")
        print(f"  分歧条目   : {len(r['disagreements'])} 条")
        for d in r["disagreements"]:
            print(f"    - {d['id']}: human={d['human']}, ai={d['ai']}")
    print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    main()
