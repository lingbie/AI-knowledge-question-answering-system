# 检索链路四阶段对比总结（论文第 4 章素材）

> 汇总 Day 19-23 实验：BM25 / Dense / Hybrid-RRF / Hybrid-RRF+Reranker 四路对比，量化混合检索
> 与重排序的递进增益。数据源：`hybrid_eval_day19.{json,md}`、`rerank_eval_day23.{json,md}`。

## 一、实验设置

- 语料：10 章 AI 专业课程文档，切分 10 个 chunk（每章一段，区分度高）
- 评价集：10 条 query，三类——精确术语类（BM25 强项）/ 语义改写类（不含 gold 字面，Dense 强项）/ 组合检索类
- 指标：Hit@5（Top-5 命中数）、MRR（首个命中排名倒数均值）、分段延迟
- 链路：BM25(Top-20) + Dense(Top-20) → RRF(k=60, Top-M=15) → Reranker(bge-reranker-v2-m3, Top-N=5)

## 二、四路对比（统一 10 query，Top-5 口径）

| 方法 | Hit@5 | MRR | 平均延迟(ms) | 阶段 |
| --- | --- | --- | --- | --- |
| BM25 稀疏 | 9/10 | 0.85 | 3.7 | 单路召回 |
| Dense 稠密 | 10/10 | 0.92 | 133.8 | 单路召回 |
| Hybrid-RRF 融合 | 10/10 | 0.92 | 97.3（并行） | 双路融合 |
| Hybrid-RRF+Reranker | 10/10 | **1.0** | 端到端 ~470（含精排 ~300） | 完整链路 |

**递进结论**：MRR 0.85(BM25) < 0.92(Dense) = 0.92(RRF) < **1.0(Reranker)**。混合检索（RRF）保证召回
不低于单路最好（Hit@5 10/10）；重排序（Reranker）进一步把排序质量提到满分。

## 三、核心亮点：语义改写难 query 的 rank 演变（query 10）

query：「怎么让计算机判断两句话表达的意思是否接近」，gold=「余弦相似度」（第五章，不含字面）

| 方法 | query 10 排名 | 说明 |
| --- | --- | --- |
| BM25 | — 未命中 | 无字面匹配，稀疏检索召回失败 |
| Dense | 5 | 语义召回到，但排名靠后 |
| Hybrid-RRF | 5 | 融合未改善排名 |
| **Reranker** | **1** | Cross-Encoder 细粒度交互，精排提到第 1（Δ+4） |

这是 Reranker 价值的直接证据：对纯语义改写、双塔召回排名靠后的难 query，Cross-Encoder 通过
query-文档拼接交互建模，显著提升排序质量（MRR 0.92→1.0 的唯一来源）。

## 四、调参结论（rerank_eval_day23）

- **Top-M**（Reranker 输入候选数，5/10/15/20）：Hit@5、MRR 全饱和（10/10, 1.0），精排延迟随候选数上升
  （157→280ms）；**取 Top-M=15** 平衡召回充分性与延迟。
- **Top-N**（最终证据数，1/3/5/10）：gold 均排 rank 1，Hit@N 全满分；**取 Top-N=5** 为 LLM 提供充分且不冗余的证据。

## 五、延迟成本与优化

- Reranker batch 推理（P1-2）：一次请求传全部候选对，15 对候选精排 ~300-520ms（网络 IO 主导）。
- 完整链路端到端 ~470-800ms（召回融合 ~100-165ms + 精排 ~300-520ms），满足在线问答延迟要求。
- 稳定性：Reranker API 偶发故障（Server disconnected）时，检索管道自动降级为 RRF Top-N，链路不中断（Day 22）。

## 六、关键发现：拒答阈值（Day 29 警示）

Reranker 的 relevance_score 对字面重叠敏感：精确术语类 top_score 达 0.93-0.99，但**语义改写类即使
正确排 rank 1，top_score 也仅 0.011-0.142**（query 3/4/10）。→ Day 29 两层拒答第一层若用固定阈值
（如 top_score<0.3）硬拒答，会误拒语义改写类正确检索；阈值须基于"无答案类"query 的分数分布设定，
或改用相对信号（top1-top2 分差）。

## 七、数据溯源

- `hybrid_eval_day19.{json,md}`：BM25 / Dense / Hybrid-RRF 三路对比（Day 19-20）
- `rerank_eval_day23.{json,md}`：RRF vs RRF+Reranker 重排前后对比 + Top-M/Top-N 调参（Day 23）
