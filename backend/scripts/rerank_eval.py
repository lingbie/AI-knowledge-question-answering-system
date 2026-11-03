"""Day 23 Reranker 效果验证：RRF vs RRF+Reranker 对比 + Top-M/Top-N 调参

在真实建库的 AI 课程知识库（10 章，同 Day 19 hybrid_eval 语料与评价集）上，用同 10 个
测试 query 对比"RRF 融合"与"RRF+Reranker 精排"的命中数、排名变化、MRR 与延迟，验证
Cross-Encoder 重排序对排序质量（MRR）的提升；并扫描 Top-M（Reranker 输入候选数）与
Top-N（最终证据数）参数，量化"效果-延迟"权衡，为生产配置（Top-M=15, Top-N=5）提供依据。

- RRF 排名：retrieve 的 rrf_hits（RRF Top-M）取前 5 内 gold 主词的首个排名
- Reranker 排名：retrieve 的 chunks（精排 Top-N）内 gold 主词的首个排名
- 命中判定 / MRR / 延迟口径同 Day 19，结果落盘 data/eval/rerank_eval_day23.{json,md}

需 MySQL + Qdrant + Redis + 有效 API Key；独立 collection + 实验 KB，运行后清理，零污染。

运行（cwd=backend）：.\\venv\\Scripts\\python.exe scripts/rerank_eval.py
"""
from __future__ import annotations

import io
import json
import sys
import time
import uuid
from pathlib import Path

# 允许直接 `python scripts/rerank_eval.py` 运行：把 backend/ 加入 sys.path
_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from fastapi.testclient import TestClient  # noqa: E402

from app.core.config import PROJECT_ROOT, settings  # noqa: E402
from app.core.database import SessionLocal  # noqa: E402
from app.core.redis import redis_client  # noqa: E402
from app.main import app  # noqa: E402
from app.models import KnowledgeBase  # noqa: E402
from app.services.ingestion.storage import remove_kb_dir  # noqa: E402
from app.services.retrieval.bm25_retriever import clear_bm25_index  # noqa: E402
from app.services.retrieval.dense_retriever import DenseRetriever  # noqa: E402
from app.services.retrieval.qdrant_service import QdrantService  # noqa: E402
from app.services.retrieval.retrieval_pipeline import retrieve  # noqa: E402

ADMIN = {"username": "admin", "password": "admin123"}
TOP_K = 5              # 对比口径：Hit@5 / Top-5 排名
TOP_M_DEFAULT = 15     # 生产 RRF Top-M（Reranker 输入候选数）
TOP_N_DEFAULT = 5      # 生产 Reranker Top-N（最终证据数）
TOP_M_GRID = [5, 10, 15, 20]   # 调参：Reranker 输入候选数
TOP_N_GRID = [1, 3, 5, 10]     # 调参：最终证据数

# 十章 AI 课程语料（同 Day 19 hybrid_eval，保证对比实验同源）
CORPUS = (
    "第一章 Transformer 与注意力机制\n\n"
    "Self-Attention 自注意力机制是 Transformer 架构的核心组件。它通过 Query、Key、Value 三组向量"
    "计算注意力权重，经 Softmax 归一化后对 Value 加权求和，从而捕捉长距离依赖关系。多头注意力在多个"
    "子空间中并行计算自注意力，增强模型表达能力。\n\n"
    "第二章 卷积神经网络\n\n"
    "卷积神经网络 CNN 通过卷积核在局部感受野内逐层提取图像的空间层次特征，池化层用于降低特征维度并"
    "增强平移不变性。CNN 在图像分类、目标检测与图像分割等计算机视觉任务中表现优异。\n\n"
    "第三章 循环神经网络与 LSTM\n\n"
    "循环神经网络 RNN 通过隐藏状态在时间步之间传递信息来处理序列数据。但普通 RNN 在长序列上容易出现"
    "梯度消失，难以有效建模远距离的时序依赖关系。LSTM 长短期记忆网络用遗忘门、输入门与输出门等门控"
    "机制缓解这一问题，更好地捕捉长期依赖。\n\n"
    "第四章 稀疏检索与 BM25\n\n"
    "BM25 是经典的稀疏检索算法，基于词频 TF 与逆文档频率 IDF 对文档进行相关性打分，擅长精确的关键词"
    "匹配，是信息检索系统中常用的第一路召回。其不足在于难以处理同义词与深层语义相似。\n\n"
    "第五章 稠密向量检索\n\n"
    "稠密向量检索使用 Embedding 模型把文本编码为高维稠密向量，通过余弦相似度度量语义相似性，能够跨越"
    "词面差异召回语义相关的内容，是现代语义检索的主力方案。\n\n"
    "第六章 混合检索与 RRF 融合\n\n"
    "混合检索并行执行 BM25 稀疏检索与稠密向量检索，用 RRF 倒数排名融合两路结果，按 chunk 去重后取"
    "Top-M。RRF 只依赖排名而不依赖原始分数，规避了量纲不可比问题，兼具关键词精度与语义泛化能力。\n\n"
    "第七章 重排序 Cross-Encoder\n\n"
    "重排序阶段采用 Cross-Encoder 交叉编码器，把 query 与每个候选文档拼接后一起输入模型，直接输出两者"
    "的相关性得分。相比双塔结构，交叉编码能建模 query 与文档的细粒度交互，精排更准，但计算成本更高。\n\n"
    "第八章 优化算法\n\n"
    "梯度下降通过沿损失函数负梯度方向迭代更新参数来最小化目标函数。随机梯度下降 SGD 每次用小批量样本"
    "估计梯度，Adam 等自适应优化器结合了动量与逐参数自适应学习率，收敛更稳定。\n\n"
    "第九章 正则化与过拟合\n\n"
    "过拟合指模型在训练集上表现很好但在新数据上泛化差，本质是过度拟合了训练样本中的噪声与偶然细节。"
    "常用正则化手段缓解，如 Dropout 随机丢弃神经元、L2 权重衰减约束参数规模、以及早停策略，从而提升"
    "模型的泛化能力。\n\n"
    "第十章 检索增强生成 RAG\n\n"
    "RAG 检索增强生成先从知识库检索相关证据，再将其注入提示词交给大模型生成答案。它能引入外部知识、"
    "显著减少模型幻觉，并通过引用溯源给出答案出处，提升可信度。"
)

# 10 个测试 query（同 Day 19）：精确术语类 / 语义改写类（不含 gold 字面）/ 组合检索类
EVAL_SET = [
    {"id": 1, "category": "精确术语类", "query": "Self-Attention 自注意力机制如何计算注意力权重",
     "gold_primary": "自注意力", "gold_section": "第一章"},
    {"id": 2, "category": "精确术语类", "query": "BM25 算法中逆文档频率 IDF 的作用",
     "gold_primary": "逆文档频率", "gold_section": "第四章"},
    {"id": 3, "category": "语义改写类", "query": "神经网络训练时怎么防止它死记硬背训练数据",
     "gold_primary": "过拟合", "gold_section": "第九章"},
    {"id": 4, "category": "语义改写类", "query": "为什么普通的序列模型记不住很早以前的信息",
     "gold_primary": "梯度消失", "gold_section": "第三章"},
    {"id": 5, "category": "组合检索类", "query": "混合检索如何用 RRF 融合 BM25 和向量两路召回",
     "gold_primary": "RRF", "gold_section": "第六章"},
    {"id": 6, "category": "精确术语类", "query": "Adam 优化器的动量和自适应学习率",
     "gold_primary": "Adam", "gold_section": "第八章"},
    {"id": 7, "category": "语义改写类", "query": "召回一批文档后想用更精细的模型再打分排序",
     "gold_primary": "Cross-Encoder", "gold_section": "第七章"},
    {"id": 8, "category": "组合检索类", "query": "RAG 检索增强生成如何减少大模型幻觉并给出引用",
     "gold_primary": "检索增强", "gold_section": "第十章"},
    {"id": 9, "category": "精确术语类", "query": "卷积神经网络中池化层的作用",
     "gold_primary": "池化", "gold_section": "第二章"},
    {"id": 10, "category": "语义改写类", "query": "怎么让计算机判断两句话表达的意思是否接近",
     "gold_primary": "余弦相似度", "gold_section": "第五章"},
]


def _hit_rank(hits, primary: str) -> int | None:
    """返回列表内首个正文含 gold 主词的排名（1-based），无命中返回 None。"""
    for i, h in enumerate(hits, start=1):
        if primary in (h.content or ""):
            return i
    return None


def _hit_count(ranks: list) -> int:
    return sum(1 for r in ranks if r is not None)


def _mrr(ranks: list) -> float:
    n = len(ranks)
    return round(sum((1.0 / r if r else 0.0) for r in ranks) / n, 4) if n else 0.0


def _run_retrieve(query: str, gold: str, kb_id: int, retriever, top_m: int, top_n: int) -> dict:
    """跑一次完整链路（retrieve），返回 RRF/Reranker 的 rank 与分段延迟。"""
    res = retrieve(query, kb_id=kb_id, dense_retriever=retriever, top_m=top_m, top_n=top_n)
    return {
        "rrf_rank": _hit_rank(res.rrf_hits[:TOP_K], gold),   # RRF Top-5 内排名
        "rerank_rank": _hit_rank(res.chunks, gold),           # Reranker Top-N 内排名
        "hybrid_ms": res.hybrid_ms, "rerank_ms": res.rerank_ms, "total_ms": res.total_ms,
        "degraded": res.degraded, "top_score": res.top_score,
    }


def _fmt_delta(rrf_rank, rerank_rank) -> str:
    """rank 变化的可读标记：+N 改善 / -N 退步 / = 持平 / ★ 新命中 / — 均未命中。"""
    if rrf_rank and rerank_rank:
        d = rrf_rank - rerank_rank
        return f"+{d}" if d > 0 else (str(d) if d < 0 else "=")
    if rerank_rank and not rrf_rank:
        return "★新命中"
    if rrf_rank and not rerank_rank:
        return "✗丢失"
    return "—"


def _write_markdown(report: dict, path: Path) -> None:
    """把对比报告整理成论文可用的 Markdown（主对比 + 逐 query rank 变化 + 调参两表）。"""
    mc, v = report["main_comparison"], report["verdict"]
    lines = [
        "# Reranker 重排序效果验证报告（RRF vs RRF+Reranker）",
        "",
        f"- 语料：{report['corpus']['chapters']} 章 AI 课程，切分为 {report['corpus']['chunks']} 个 chunk",
        f"- 评价集：{report['eval_size']} 条 query（精确术语 / 语义改写 / 组合检索），对比口径 Top-{report['top_k']}",
        f"- Reranker：{report['reranker_model']}；生产配置 Top-M={report['top_m_default']}、Top-N={report['top_n_default']}",
        "",
        "## 一、重排前后效果与延迟对比（Top-M=15, Top-N=5）",
        "",
        "| 方法 | Hit@5 | MRR | 平均延迟(ms) |",
        "| --- | --- | --- | --- |",
        f"| RRF 融合（重排前） | {mc['rrf']['hit@5']}/{mc['rrf']['total']} | {mc['rrf']['mrr']} "
        f"| 召回+融合 {mc['rrf']['avg_hybrid_ms']} |",
        f"| RRF+Reranker（重排后） | {mc['rerank']['hit@5']}/{mc['rerank']['total']} | {mc['rerank']['mrr']} "
        f"| 端到端 {mc['rerank']['avg_total_ms']}（含精排 {mc['rerank']['avg_rerank_ms']}） |",
        "",
        f"> 结论：MRR {mc['rrf']['mrr']} → {mc['rerank']['mrr']}"
        f"（{'**提升/持平**' if v['mrr_improved'] else '**下降**'}），"
        f"{v['improved_queries']} 条 query 排名改善；Reranker 精排平均开销 {v['rerank_latency_overhead_ms']}ms。",
        "",
        "## 二、逐 query 排名变化（rank，— 为未命中；Δ 正数=重排提前）",
        "",
        "| ID | 类别 | Query | Gold 主词 | RRF | Reranker | Δ | top_score |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for pq in report["per_query"]:
        rr = str(pq["rrf_rank"]) if pq["rrf_hit"] else "—"
        rk = str(pq["rerank_rank"]) if pq["rerank_hit"] else "—"
        ts = f"{pq['top_score']:.4f}" if pq["top_score"] is not None else "—"
        lines.append(
            f"| {pq['id']} | {pq['category']} | {pq['query']} | {pq['gold_primary']} | "
            f"{rr} | {rk} | {pq['delta']} | {ts} |"
        )
    lines += [
        "",
        "## 三、Top-M 调参（Reranker 输入候选数，Top-N=5 固定）",
        "",
        "| Top-M | Hit@5 | MRR | 平均精排延迟(ms) |",
        "| --- | --- | --- | --- |",
    ]
    for row in report["top_m_scan"]:
        lines.append(f"| {row['top_m']} | {row['hit@5']}/{report['eval_size']} | {row['mrr']} | {row['avg_rerank_ms']} |")
    lines += [
        "",
        "> Top-M 越大，Reranker 可选候选越多（召回 gold 概率↑）但精排延迟↑；过小则可能漏召 gold。",
        "",
        "## 四、Top-N 调参（最终证据数，Top-M=15 固定）",
        "",
        "| Top-N | Hit@N | MRR |",
        "| --- | --- | --- |",
    ]
    for row in report["top_n_scan"]:
        lines.append(f"| {row['top_n']} | {row['hit']}/{report['eval_size']} | {row['mrr']} |")
    lines += [
        "",
        "> Top-N 越大证据越全（Hit↑）但注入 Prompt 的噪声与 Token↑；需权衡召回率与答案聚焦度。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    exp_collection = f"exp_rr_{uuid.uuid4().hex[:8]}"
    settings.QDRANT_COLLECTION = exp_collection  # 建库与检索都用独立 collection

    client = TestClient(app)
    kb_id = None
    degraded_count = 0
    try:
        tok = client.post("/api/auth/login", json=ADMIN).json()["access_token"]
        auth = {"Authorization": f"Bearer {tok}"}
        kb_id = client.post(
            "/api/kb", json={"name": f"exp-rr-{uuid.uuid4().hex[:8]}"}, headers=auth
        ).json()["id"]

        t0 = time.perf_counter()
        up = client.post(
            f"/api/kb/{kb_id}/documents",
            headers=auth,
            files={"file": ("ai_course.txt", io.BytesIO(CORPUS.encode("utf-8")), "text/plain")},
        )
        index_ms = (time.perf_counter() - t0) * 1000
        assert up.status_code == 201, up.text
        doc_id = up.json()["id"]
        chunk_count = client.get(f"/api/documents/{doc_id}", headers=auth).json()["chunk_count"]
        print(f"[建库] {chunk_count} chunks，耗时 {index_ms:.0f}ms，collection={exp_collection}")

        retriever = DenseRetriever(qdrant=QdrantService(collection=exp_collection))

        # ===== 1. 主对比：RRF vs RRF+Reranker（Top-M=15, Top-N=5）=====
        per_query = []
        rrf_ranks, rerank_ranks = [], []
        hybrid_lats, rerank_lats, total_lats = [], [], []
        improved = 0
        for q in EVAL_SET:
            r = _run_retrieve(q["query"], q["gold_primary"], kb_id, retriever, TOP_M_DEFAULT, TOP_N_DEFAULT)
            if r["degraded"]:
                degraded_count += 1
            rrf_ranks.append(r["rrf_rank"])
            rerank_ranks.append(r["rerank_rank"])
            hybrid_lats.append(r["hybrid_ms"])
            rerank_lats.append(r["rerank_ms"])
            total_lats.append(r["total_ms"])
            delta = _fmt_delta(r["rrf_rank"], r["rerank_rank"])
            if delta.startswith("+") or delta == "★新命中":
                improved += 1
            per_query.append({
                "id": q["id"], "category": q["category"], "query": q["query"],
                "gold_primary": q["gold_primary"], "gold_section": q["gold_section"],
                "rrf_rank": r["rrf_rank"], "rerank_rank": r["rerank_rank"], "delta": delta,
                "rrf_hit": r["rrf_rank"] is not None, "rerank_hit": r["rerank_rank"] is not None,
                "top_score": round(r["top_score"], 4) if r["top_score"] is not None else None,
                "rerank_ms": round(r["rerank_ms"], 1), "degraded": r["degraded"],
            })

        n = len(EVAL_SET)
        main_cmp = {
            "rrf": {"hit@5": _hit_count(rrf_ranks), "total": n, "mrr": _mrr(rrf_ranks),
                    "avg_hybrid_ms": round(sum(hybrid_lats) / n, 1)},
            "rerank": {"hit@5": _hit_count(rerank_ranks), "total": n, "mrr": _mrr(rerank_ranks),
                       "avg_hybrid_ms": round(sum(hybrid_lats) / n, 1),
                       "avg_rerank_ms": round(sum(rerank_lats) / n, 1),
                       "avg_total_ms": round(sum(total_lats) / n, 1)},
            "improved_queries": improved,
        }

        # ===== 2. 调参 Top-M（Reranker 输入候选数，Top-N=5 固定）=====
        top_m_scan = []
        for tm in TOP_M_GRID:
            ranks, rlats = [], []
            for q in EVAL_SET:
                r = _run_retrieve(q["query"], q["gold_primary"], kb_id, retriever, tm, TOP_N_DEFAULT)
                ranks.append(r["rerank_rank"])
                rlats.append(r["rerank_ms"])
            top_m_scan.append({"top_m": tm, "top_n": TOP_N_DEFAULT,
                               "hit@5": _hit_count(ranks), "mrr": _mrr(ranks),
                               "avg_rerank_ms": round(sum(rlats) / len(rlats), 1)})
            print(f"[调参 Top-M={tm:>2}] Hit@5={_hit_count(ranks)}/{n} MRR={_mrr(ranks)} "
                  f"精排延迟={round(sum(rlats)/len(rlats),1)}ms")

        # ===== 3. 调参 Top-N（最终证据数，Top-M=15 固定）=====
        top_n_scan = []
        for tn in TOP_N_GRID:
            ranks = []
            for q in EVAL_SET:
                r = _run_retrieve(q["query"], q["gold_primary"], kb_id, retriever, TOP_M_DEFAULT, tn)
                ranks.append(r["rerank_rank"])
            top_n_scan.append({"top_m": TOP_M_DEFAULT, "top_n": tn,
                               "hit": _hit_count(ranks), "mrr": _mrr(ranks)})
            print(f"[调参 Top-N={tn:>2}] Hit@N={_hit_count(ranks)}/{n} MRR={_mrr(ranks)}")

        verdict = {
            "rrf_mrr": main_cmp["rrf"]["mrr"], "rerank_mrr": main_cmp["rerank"]["mrr"],
            "mrr_improved": bool(main_cmp["rerank"]["mrr"] >= main_cmp["rrf"]["mrr"]),
            "improved_queries": improved,
            "rerank_latency_overhead_ms": main_cmp["rerank"]["avg_rerank_ms"],
            "degraded_count": degraded_count,
        }

        report = {
            "experiment": "Day23 Reranker 效果验证 (RRF vs RRF+Reranker) + Top-M/Top-N 调参",
            "corpus": {"chapters": 10, "chunks": chunk_count},
            "eval_size": n, "top_k": TOP_K,
            "top_m_default": TOP_M_DEFAULT, "top_n_default": TOP_N_DEFAULT,
            "top_m_grid": TOP_M_GRID, "top_n_grid": TOP_N_GRID,
            "reranker_model": settings.RERANKER_MODEL, "embedding_model": settings.EMBEDDING_MODEL,
            "main_comparison": main_cmp, "top_m_scan": top_m_scan,
            "top_n_scan": top_n_scan, "verdict": verdict, "per_query": per_query,
        }
        out_dir = PROJECT_ROOT / "data" / "eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "rerank_eval_day23.json"
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path = out_dir / "rerank_eval_day23.md"
        _write_markdown(report, md_path)

        # 打印主对比
        print("\n===== 逐 query 排名变化（rank，- 为未命中）=====")
        print(f"{'ID':>2} {'类别':<6} {'gold':<14} {'RRF':>4} {'Rerank':>7} {'Δ':>7} {'score':>7}")
        for pq in per_query:
            rr = str(pq["rrf_rank"]) if pq["rrf_hit"] else "-"
            rk = str(pq["rerank_rank"]) if pq["rerank_hit"] else "-"
            ts = f"{pq['top_score']:.3f}" if pq["top_score"] is not None else "-"
            print(f"{pq['id']:>2} {pq['category']:<6} {pq['gold_primary']:<14} "
                  f"{rr:>4} {rk:>7} {pq['delta']:>7} {ts:>7}")
        print("\n===== 主对比汇总（Top-M=15, Top-N=5）=====")
        print(f"{'方法':<20} {'Hit@5':>8} {'MRR':>8} {'延迟(ms)':>16}")
        print(f"{'RRF 融合（重排前）':<20} {str(main_cmp['rrf']['hit@5'])+'/'+str(n):>8} "
              f"{main_cmp['rrf']['mrr']:>8} {'召回+融合 '+str(main_cmp['rrf']['avg_hybrid_ms']):>16}")
        print(f"{'RRF+Reranker（重排后）':<20} {str(main_cmp['rerank']['hit@5'])+'/'+str(n):>8} "
              f"{main_cmp['rerank']['mrr']:>8} {'端到端 '+str(main_cmp['rerank']['avg_total_ms']):>16}")
        print(f"\n[结论] MRR {verdict['rrf_mrr']} → {verdict['rerank_mrr']}"
              f"（{'提升/持平' if verdict['mrr_improved'] else '下降'}），"
              f"{verdict['improved_queries']} 条 query 排名改善，精排开销 {verdict['rerank_latency_overhead_ms']}ms")
        if degraded_count:
            print(f"[警告] {degraded_count} 次 Reranker 降级（API 波动），对应数据为 RRF 回退值")
        print(f"[落盘] {out_path.relative_to(PROJECT_ROOT)}")
        print(f"[落盘] {md_path.relative_to(PROJECT_ROOT)}")
    finally:
        # 清理：BM25 pkl + 实验 KB + 上传目录 + 独立 collection
        if kb_id is not None:
            clear_bm25_index(kb_id)
            db = SessionLocal()
            try:
                kb = db.get(KnowledgeBase, kb_id)
                if kb is not None:
                    remove_kb_dir(kb_id)
                    db.delete(kb)
                    db.commit()
            finally:
                db.close()
        QdrantService(collection=exp_collection).delete_collection()
        try:  # 清理 Redis 索引状态孤儿 key（index:doc:* / index:kb:*），零污染
            _keys = redis_client.keys("index:*")
            if _keys:
                redis_client.delete(*_keys)
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
