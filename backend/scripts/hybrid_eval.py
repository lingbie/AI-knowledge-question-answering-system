"""Day 19 混合检索对比实验：BM25 vs Dense vs Hybrid(RRF)

在真实建库的 AI 课程知识库（10 章）上，用 10 个测试 query（对齐评价集规范的
精确术语类 / 语义改写类 / 组合检索类）分别跑 BM25 / Dense / 混合(RRF) 的 Top-5 检索，
统计 Hit@5、MRR 与各阶段延迟（BM25 召回 / Dense 召回 / RRF 融合 / Hybrid 端到端），
验证"RRF 融合命中数 >= 单路最好"（Day 20 验收），结果落盘 data/eval/hybrid_eval_day19.json
及整理后的 Markdown 对比表格 hybrid_eval_day19.md，供论文第 4 章引用。

命中判定：某路 Top-5 内存在 chunk 的正文包含该 query 的 gold 主词（章节最独特词）。
MRR：首个命中结果排名的倒数（1/rank）在全部 query 上的均值。

需 MySQL + Qdrant + Redis + 有效 API Key；用独立 collection + 实验 KB，运行后清理，零污染。

运行（cwd=backend）：.\\venv\\Scripts\\python.exe scripts/hybrid_eval.py
"""
from __future__ import annotations

import io
import json
import sys
import time
import uuid
from pathlib import Path

# 允许直接 `python scripts/hybrid_eval.py` 运行：把 backend/ 加入 sys.path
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
from app.services.retrieval.bm25_retriever import bm25_search, clear_bm25_index  # noqa: E402
from app.services.retrieval.dense_retriever import DenseRetriever  # noqa: E402
from app.services.retrieval.hybrid_search import hybrid_search  # noqa: E402
from app.services.retrieval.qdrant_service import QdrantService  # noqa: E402
from app.services.retrieval.rrf_fusion import rrf_fuse  # noqa: E402

ADMIN = {"username": "admin", "password": "admin123"}
TOP_K = 5

# 十章 AI 课程语料：每章兼具精确术语（BM25 强项）与可语义改写的表述（Dense 强项）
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

# 10 个测试 query：精确术语类(BM25 强) / 语义改写类(Dense 强，不含 gold 字面) / 组合检索类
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
    """返回 Top-K 内首个正文含 gold 主词的排名（1-based），无命中返回 None。"""
    for i, h in enumerate(hits, start=1):
        if primary in (h.content or ""):
            return i
    return None


def _timed(fn, *args, **kwargs):
    """执行 fn 并返回 (结果, 耗时ms)。"""
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, (time.perf_counter() - t0) * 1000


def _summarize(ranks: list, latencies: list) -> dict:
    """汇总单路指标：Hit@5、MRR、平均延迟。"""
    n = len(ranks)
    hits = sum(1 for r in ranks if r is not None)
    mrr = sum((1.0 / r if r else 0.0) for r in ranks) / n if n else 0.0
    return {
        "hit@5": hits,
        "total": n,
        "mrr": round(mrr, 4),
        "avg_latency_ms": round(sum(latencies) / n, 1) if n else 0.0,
    }


def _write_markdown(report: dict, path: Path) -> None:
    """把对比报告整理成论文可用的 Markdown（汇总表 + 各阶段延迟表 + 逐 query 明细）。"""
    s, v, st = report["summary"], report["verdict"], report["stage_latency_ms"]
    lines = [
        "# 混合检索对比实验报告（BM25 vs Dense vs Hybrid-RRF）",
        "",
        f"- 语料：{report['corpus']['chapters']} 章 AI 课程，切分为 {report['corpus']['chunks']} 个 chunk",
        f"- 评价集：{report['eval_size']} 条 query（精确术语类 / 语义改写类 / 组合检索类），Top-{report['top_k']}",
        f"- Embedding：{report['embedding_model']}；RRF k={report['rrf_k']}",
        "",
        "## 一、检索质量与延迟汇总",
        "",
        "| 方法 | Hit@5 | MRR | 平均延迟(ms) |",
        "| --- | --- | --- | --- |",
    ]
    for m, label in (("bm25", "BM25 稀疏"), ("dense", "Dense 稠密"), ("hybrid", "Hybrid-RRF 融合")):
        x = s[m]
        lines.append(f"| {label} | {x['hit@5']}/{x['total']} | {x['mrr']} | {x['avg_latency_ms']} |")
    lines += [
        "",
        f"> 验收：RRF 融合 Hit@5={v['rrf_hit@5']} ≥ 单路最好={v['best_single_hit@5']} → "
        f"{'**通过**' if v['rrf_ge_best_single'] else '**未通过**'}",
        "",
        "## 二、各阶段延迟分解（平均，ms）",
        "",
        "| 阶段 | 平均延迟(ms) | 说明 |",
        "| --- | --- | --- |",
        f"| BM25 召回 | {st['bm25_recall']} | 本地 rank_bm25 打分，纯 CPU |",
        f"| Dense 召回 | {st['dense_recall']} | Embedding 编码 + Qdrant 向量检索（网络 IO） |",
        f"| RRF 融合 | {st['rrf_fusion']} | 纯内存排名融合，开销可忽略 |",
        f"| Hybrid 端到端 | {st['hybrid_end_to_end']} | BM25∥Dense 并行召回 + RRF 融合 |",
        "",
        "## 三、逐 query 命中明细（rank，— 为未命中）",
        "",
        "| ID | 类别 | Query | Gold 主词 | BM25 | Dense | Hybrid |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for pq in report["per_query"]:
        cell = lambda r: str(r["rank"]) if r["hit"] else "—"  # noqa: E731
        lines.append(
            f"| {pq['id']} | {pq['category']} | {pq['query']} | {pq['gold_primary']} | "
            f"{cell(pq['bm25'])} | {cell(pq['dense'])} | {cell(pq['hybrid'])} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    exp_collection = f"exp_hyb_{uuid.uuid4().hex[:8]}"
    settings.QDRANT_COLLECTION = exp_collection  # 建库与检索都用独立 collection

    client = TestClient(app)
    kb_id = None
    try:
        tok = client.post("/api/auth/login", json=ADMIN).json()["access_token"]
        auth = {"Authorization": f"Bearer {tok}"}

        kb_id = client.post(
            "/api/kb", json={"name": f"exp-hyb-{uuid.uuid4().hex[:8]}"}, headers=auth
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
        detail = client.get(f"/api/documents/{doc_id}", headers=auth).json()
        chunk_count = detail["chunk_count"]
        print(f"[建库] {chunk_count} chunks，耗时 {index_ms:.0f}ms，collection={exp_collection}")

        retriever = DenseRetriever(qdrant=QdrantService(collection=exp_collection))

        per_query = []
        ranks = {"bm25": [], "dense": [], "hybrid": []}
        lat = {"bm25": [], "dense": [], "hybrid": []}
        rrf_lat: list[float] = []

        for q in EVAL_SET:
            bm25_hits, bm25_ms = _timed(bm25_search, q["query"], kb_id=kb_id, top_k=TOP_K)
            dense_hits, dense_ms = _timed(retriever.search, q["query"], kb_id=kb_id, top_k=TOP_K)
            hyb_hits, hyb_ms = _timed(
                hybrid_search, q["query"], kb_id=kb_id, dense_retriever=retriever, top_m=TOP_K
            )
            # 单独测 RRF 融合阶段开销（纯内存排名融合，与并行召回解耦）
            _, rrf_ms = _timed(rrf_fuse, [dense_hits, bm25_hits], top_m=TOP_K)
            rrf_lat.append(rrf_ms)
            r_b = _hit_rank(bm25_hits, q["gold_primary"])
            r_d = _hit_rank(dense_hits, q["gold_primary"])
            r_h = _hit_rank(hyb_hits, q["gold_primary"])
            ranks["bm25"].append(r_b)
            ranks["dense"].append(r_d)
            ranks["hybrid"].append(r_h)
            lat["bm25"].append(bm25_ms)
            lat["dense"].append(dense_ms)
            lat["hybrid"].append(hyb_ms)
            per_query.append({
                "id": q["id"], "category": q["category"], "query": q["query"],
                "gold_primary": q["gold_primary"], "gold_section": q["gold_section"],
                "bm25": {"hit": r_b is not None, "rank": r_b, "latency_ms": round(bm25_ms, 1)},
                "dense": {"hit": r_d is not None, "rank": r_d, "latency_ms": round(dense_ms, 1)},
                "hybrid": {"hit": r_h is not None, "rank": r_h, "latency_ms": round(hyb_ms, 1)},
            })

        summary = {m: _summarize(ranks[m], lat[m]) for m in ("bm25", "dense", "hybrid")}
        stage_latency = {
            "bm25_recall": summary["bm25"]["avg_latency_ms"],
            "dense_recall": summary["dense"]["avg_latency_ms"],
            "rrf_fusion": round(sum(rrf_lat) / len(rrf_lat), 1) if rrf_lat else 0.0,
            "hybrid_end_to_end": summary["hybrid"]["avg_latency_ms"],
        }
        best_single = max(summary["bm25"]["hit@5"], summary["dense"]["hit@5"])
        verdict = {
            "rrf_hit@5": summary["hybrid"]["hit@5"],
            "best_single_hit@5": best_single,
            "rrf_ge_best_single": bool(summary["hybrid"]["hit@5"] >= best_single),
        }

        report = {
            "experiment": "Day19 混合检索对比 (BM25 vs Dense vs Hybrid-RRF)",
            "corpus": {"chapters": 10, "chunks": chunk_count},
            "eval_size": len(EVAL_SET), "top_k": TOP_K, "rrf_k": settings.RRF_K,
            "embedding_model": settings.EMBEDDING_MODEL,
            "summary": summary, "verdict": verdict,
            "stage_latency_ms": stage_latency, "per_query": per_query,
        }
        out_dir = PROJECT_ROOT / "data" / "eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "hybrid_eval_day19.json"
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path = out_dir / "hybrid_eval_day19.md"
        _write_markdown(report, md_path)

        # 打印对比表格
        print("\n===== 逐 query 命中（rank，- 为未命中）=====")
        print(f"{'ID':>2} {'类别':<6} {'gold':<12} {'BM25':>5} {'Dense':>6} {'Hybrid':>7}")
        for pq in per_query:
            fmt = lambda r: str(r["rank"]) if r["hit"] else "-"  # noqa: E731
            print(f"{pq['id']:>2} {pq['category']:<6} {pq['gold_primary']:<12} "
                  f"{fmt(pq['bm25']):>5} {fmt(pq['dense']):>6} {fmt(pq['hybrid']):>7}")
        print("\n===== 汇总指标 =====")
        print(f"{'方法':<12} {'Hit@5':>8} {'MRR':>8} {'平均延迟(ms)':>14}")
        for m, label in (("bm25", "BM25"), ("dense", "Dense"), ("hybrid", "Hybrid-RRF")):
            s = summary[m]
            print(f"{label:<12} {str(s['hit@5'])+'/'+str(s['total']):>8} "
                  f"{s['mrr']:>8} {s['avg_latency_ms']:>14}")
        print("\n===== 各阶段延迟(ms) =====")
        print(f"BM25召回={stage_latency['bm25_recall']}  Dense召回={stage_latency['dense_recall']}  "
              f"RRF融合={stage_latency['rrf_fusion']}  Hybrid端到端={stage_latency['hybrid_end_to_end']}")
        print(f"\n[验收] RRF Hit@5={verdict['rrf_hit@5']} >= 单路最好={verdict['best_single_hit@5']}"
              f" -> {'通过' if verdict['rrf_ge_best_single'] else '未通过'}")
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
