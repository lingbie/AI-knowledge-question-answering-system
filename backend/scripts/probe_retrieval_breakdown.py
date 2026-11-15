"""检索链路分段延迟探针（TTFT 优化辅助）

进程内直测 retrieve() 内部各阶段：Query 改写（LLM）、BM25、Dense、RRF、parent 去重、Rerank。
用于确认首 token 前检索段 ~1.9s 的具体构成。
运行（cwd=backend）：.\\venv\\Scripts\\python.exe scripts/probe_retrieval_breakdown.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.core.config import PROJECT_ROOT, settings  # noqa: E402

DATASET_PATH = PROJECT_ROOT / "data" / "eval" / "eval_dataset.json"

from app.services.llm.siliconflow_service import LLMService  # noqa: E402
from app.services.rerank.reranker_service import RerankerService  # noqa: E402
from app.services.retrieval.dense_retriever import dense_search  # noqa: E402
from app.services.retrieval.hybrid_search import hybrid_search  # noqa: E402
from app.services.retrieval.bm25_retriever import bm25_search  # noqa: E402
from app.services.retrieval.query_rewriter import rewrite_query  # noqa: E402
from app.services.retrieval.retrieval_pipeline import (  # noqa: E402
    dedup_candidates_by_parent,
)

with open(DATASET_PATH, encoding="utf-8") as f:
    items = [it for it in json.load(f)["items"] if it["category"] == "精确术语"][:3]

llm = LLMService()
reranker = RerankerService()

# 预热（连接/索引首载）
bm25_search(items[0]["query"], kb_id=items[0]["kb_id"], top_k=20)

for it in items:
    q, kb = it["query"], it["kb_id"]
    print(f"\n=== [{it['category']}] {q!r} kb={kb} ===")
    t0 = time.perf_counter()
    q2, rw = rewrite_query(q)
    t_rw = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    bm = bm25_search(q2, kb_id=kb, top_k=20)
    t_bm = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    dn = dense_search(q2, kb_id=kb, top_k=20)
    t_dn = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    fused = hybrid_search(q2, kb, top_m=15)
    t_hy = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    cands = dedup_candidates_by_parent(fused)
    t_dd = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _ = reranker.rerank(q2, cands, top_n=5)
    t_rr = (time.perf_counter() - t0) * 1000

    print(
        f"rewrite={t_rw:.0f}ms(改写={q2 != q!s}) bm25={t_bm:.0f}ms({len(bm)}) "
        f"dense={t_dn:.0f}ms({len(dn)}) hybrid总={t_hy:.0f}ms({len(fused)}) "
        f"parent去重={t_dd:.0f}ms({len(cands)}) rerank={t_rr:.0f}ms"
    )
    print(f"检索串行合计≈{t_rw + t_hy + t_dd + t_rr:.0f}ms")
