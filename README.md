# 基于混合检索与重排序的知识问答系统

**Query 改写 → BM25 + Dense 双路召回 → RRF 融合 → Cross-Encoder 精排 → 父子 Chunk 回填 → 证据约束生成 → 页码级引用与拒答**

面向专业文档（课程讲义、技术手册、扫描版教材）的检索增强问答系统。覆盖文档入库、父子双层切分、混合检索、Query 改写、重排序、RAG 生成、多轮上下文、引用溯源、两层拒答、会话与缓存、权限与版本流水的完整链路，前后端分离，SSE 流式输出，并配有检索层与答案层的离线评价脚本。

<div align="center">

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776ab)
![Vue 3](https://img.shields.io/badge/Vue-3.5-42b883)
![Tests](https://img.shields.io/badge/tests-374%20passed-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

</div>

---

## 目录

[核心链路](#核心链路) · [实测效果](#实测效果) · [答案层评价与多模型对比](#答案层评价与多模型对比) · [功能一览](#功能一览) · [技术栈](#技术栈) · [快速开始](#快速开始) · [扫描版教材入库](#扫描版教材入库vlm-ocr) · [API 一览](#api-一览) · [SSE 事件协议](#sse-事件协议) · [关键配置](#关键配置) · [项目结构](#项目结构) · [数据模型](#数据模型) · [测试](#测试) · [设计取舍](#设计取舍) · [当前状态与路线图](#当前状态与路线图) · [许可证](#许可证)

---

## 核心链路

```
用户提问（续问时可带会话历史）
  ├─ 追问改写                 有历史时把「它 / 上述方法」补全为可独立检索的查询（失败回退原话）
  ├─ BM25 关键词召回 (Top-20)    jieba 分词 + 领域术语词典 + 停用词表
  └─ Dense 语义召回 (Top-20)     bge-large-zh-v1.5 + Qdrant (1024 维 / Cosine)
         ↓
     RRF 排名融合 (k=60, Top-M=15)
         ↓
     Cross-Encoder 精排 (bge-reranker-v2-m3, Top-N=5；候选按 Parent 去重)
         ↓
     硬拒答判定：无证据 / top_score 过低 → 不调 LLM 直接拒答
         ↓
     证据组装：Child 命中 → 回填同 Parent 正文（文档名 / 页码 / 章节）+ 近 6 条历史 + 滚动摘要注入 Prompt
         ↓
     生成（默认 DeepSeek-V3，可换 Qwen / GLM） → 逐段流式 → 软拒答检测 → 引用 + SSE 事件
```

链路上有四条独立的降级路径，任何一环失效都不会中断问答：

- **Query 改写失败**（异常 / 超时 / 输出跑偏）→ 回退原始 query，检索链路不中断；首轮无历史时根本不调用改写
- **Reranker 不可用** → 检索管道标记 `degraded`，退化为 RRF Top-N 顺序，且此时**不再套用相关度阈值**（两种分数量纲不同）
- **Embedding 单条超限** → 批量请求被拒时自动降为逐条编码，只丢弃确认无法编码的片段，不让整篇文档入库失败
- **流式生成中断**（网络异常 / 客户端断开）→ 已生成的部分照常回填落库，绝不遗留空消息

## 实测效果

评价集 v0.4 共 100 条（精确术语 / 语义改写 / 组合检索 / 跨Chunk / 无答案 各 20 条），12 个教材知识库；双层切分下仅 Child 建索引，命中后回填 Parent。80 条有答案 query 的排序口径：

| 方案 | Hit@5 | GoldRecall@5 | MRR@10 | Hit@1 | 平均检索延迟 |
|---|---|---|---|---|---|
| A 仅 BM25 | 70.0% | 40.0% | 0.5030 | 36.3% | 17.4 ms |
| B 仅 Dense | 81.3% | 48.1% | 0.5894 | 45.0% | 150.3 ms |
| C Hybrid + RRF | 80.0% | 47.1% | 0.5879 | 43.8% | 134.5 ms |
| **D + Reranker** | 80.0% | 41.5% | **0.6923** | **60.0%** | 1.74 s（P95 2.35 s；正常约 0.3 s，均值受外部 API 波动影响） |

读数：

- Dense 单路强于 BM25（Hit@5 81.3% vs 70.0%），语义改写类仍是共同短板，这正是引入 Query 改写的动机
- Reranker 是排序增益的主要来源：MRR@10 0.5879 → 0.6923（+17.8%），Hit@1 43.8% → 60.0%（把最相关的块排到第 1 位）；D 的 Hit@5 / GoldRecall 低于 B/C 属预期——精排以单块相关性为目标，多 gold 的跨 Chunk 覆盖会下降
- Parent 口径下 D 优势更明显：MRR@10 0.7025 vs C 0.5944（回填父块后精排收益进一步放大）
- 典型案例：语义改写 query「怎么让计算机判断两句话表达的意思是否接近」答案段落无任何字面词——BM25 未命中 → Dense 第 5 → RRF 仍第 5 → Reranker 提到第 1

方案间差异的显著性（`scripts/significance_test.py`，80 条配对 query，详见 [`data/eval/significance_test_results_v04.json`](data/eval/significance_test_results_v04.json)）：

- D vs C：ΔMRR@10 = +0.104，Wilcoxon p=0.024，paired bootstrap 95% CI [+0.018, +0.194] 不含 0（p=0.018）——**精排在 RRF 融合之上有真实增益，达到显著**
- D vs B：ΔMRR@10 = +0.103，Wilcoxon p=0.031，bootstrap CI [+0.014, +0.195]（p=0.025）——显著优于单路 Dense 基线
- Parent 口径下结论更强：D vs C p=0.016 / 0.008，D vs B p=0.035 / 0.029，全部显著
- Hit@10：D 91.3% 为四方案最优（McNemar 方向一致但计数少未达显著）；@1/@5/@10 敏感性表见结果 JSON
- 对比 50 条时代（40 条有效 query）：当时 D vs C 仅边缘显著（p=0.057）、D vs B 不显著（p=0.176），样本量翻倍后结论由「方向一致」变为「统计显著」——评价集扩充的直接价值

端到端与流式（20 query 抽样，串行口径）：

| 指标 | 数值 |
|---|---|
| 端到端延迟 平均 / P50 / P95 | 10.9 s / 10.4 s / 18.4 s |
| 其中 LLM 生成 / 检索 | 8.5 s / 2.3 s（Query 改写 1.7 s + 精排 0.3 s） |
| 流式 TTFT 优化前 → 后 | 3.20 s → **1.76 s**（P95 3.94 s → 2.09 s） |

TTFT 的收益来自把 Query 改写移出流式链路（非流式仍保留）：检索段 1.90 s → 0.47 s。

复现（cwd=backend）：

```bash
python scripts/run_evaluation.py                  # 检索层：A/B/C/D 四方案
python scripts/run_evaluation.py --rewrite        # 检索层：Query 改写前后对比
python scripts/run_answer_eval.py --generate      # 答案层：跑 100 条，导出判定模板
python scripts/run_answer_eval.py --score         # 答案层：汇总已填分数的 CSV
python scripts/run_answer_eval.py --compare       # 多模型：汇总各模型 *_score.json
python scripts/calc_kappa.py --human <人工.csv> --ai <AI.csv>   # 双人标注一致性（Cohen's Kappa）
python scripts/run_performance.py                 # 端到端延迟 + 5 并发
python scripts/measure_ttft.py --label optimized  # 流式首 token 延迟
python scripts/significance_test.py               # 方案间显著性检验 + @1/@5/@10 敏感性表
```

原始数据与完整分析见 [`data/eval/`](data/eval)。

## 答案层评价与多模型对比

检索指标只说明「找没找到证据」，不说明「答案对不对」。为此用同源 100 条评价集（v0.4）跑完整链路（检索 → 拒答 → 生成 → 引用），按统一口径逐条判定：

- `answer_score`：1 = 与 gold 语义一致 / 0.5 = 部分正确（遗漏或多余但不矛盾）/ 0 = 错误
- `citation_score`：1 = 引用支撑答案（文档与页码正确）/ 0 = 错位、缺失或无引用
- 无答案类只看是否正确拒答；端到端正确率把「答对」与「正确拒答」合并计分

**双人标注与一致性校验**：人工标注与 AI 独立标注双盲并行（`scripts/calc_kappa.py`），结果见 [`data/eval/kappa_results.json`](data/eval/kappa_results.json)：

- `answer_score`：原始一致率 90.0%，Cohen's κ = 0.717（substantial；序数线性加权 κ = 0.845），8 条分歧均为「AI 判 1 / 人工判 0.5」，仲裁采纳更严格的人工判定
- `citation_score`：预仲裁一致率 76.2%、κ = 0——分歧 19 条全部为单方向（人工 0 / AI 1），根因是 AI 侧只验证「引用存在且表面相关」，人工侧回语料原文逐条核对页码后发现引用错位；仲裁采纳核验结果，分歧呈系统性恰好说明单标注员会漏掉此类偏差，双人流程有效
- 27 条分歧仲裁后达成 100% 一致，定稿 [`answer_eval_DeepSeek-V3_final.csv`](data/eval/answer_eval_DeepSeek-V3_final.csv)

DeepSeek-V3 在 100 条定稿口径下的答案层指标（[`answer_eval_DeepSeek-V3_score.json`](data/eval/answer_eval_DeepSeek-V3_score.json)）：

| 指标 | 值 |
|---|---|
| 答案正确率（有答案类 80 条） | 86.2% |
| 引用准确率 | 76.2% |
| 误拒率 | 0.0% |
| 正确拒答率（无答案类 20 条） | 100% |
| 端到端正确率 | 89.0% |
| 平均响应时间 | 10.20 s（中位 9.91 / P95 25.71 s） |

分类别答案正确率：精确术语 92.5% > 组合检索 87.5% > 语义改写 85.0% > 跨Chunk 80.0%——组合与跨 Chunk 类需要多块证据协同，仍是检索层的改进方向。

旧 50 条单人口径的三模型对比（历史结果，供参考）：

| 模型 | 答案正确率 | 引用准确率 | 误拒率 | 正确拒答率 | 端到端正确率 | 中位 / P95 延迟 |
|---|---|---|---|---|---|---|
| DeepSeek-V3 | 96.2% | 100% | 0.0% | 100% | 97.0% | 9.25 / 18.81 s |
| Qwen2.5-72B-Instruct | 97.5% | 100% | 2.5% | 100% | 98.0% | 8.32 / 17.63 s |
| GLM-4.5-Air | 95.0% | 92.1% | 5.0% | 100% | 96.0% | 11.89 / 21.00 s |

注意：旧口径引用准确率虚高（单人判定未回原文核实页码），100 条双人核验口径下引用错位被真实暴露（76.2%），两个数字不可直接对比。

**两层拒答防线的实证**：100 条口径下检索层阈值已不可分（无答案类最高 top_score 0.794 > 有答案类最低 0.146，`separable=false`）——无答案题 qa-025（光合作用）的 top1 误命中推荐系统书中的 LaTeX 公式块、qa-021（Kubernetes）得分 0.766，属检索层阈值误报；但 LLM 生成层在证据约束 Prompt 下对这 20 条无答案题**全部正确拒答**，未产生幻觉回答。结论：检索层阈值负责拦截低分噪声，生成层负责兜住检索层的误报，两层组合下正确拒答率 100%、误拒率 0%，暂不调整阈值。

## 功能一览

**文档入库**

- PDF / TXT / Markdown 三类入口，`ALLOWED_FILE_TYPES` 可控白名单；SHA256 同库去重（重复返回 409）
- PDF 按字号判定标题层级并保留页码；Markdown 还原 `<!-- PAGE:n -->` 页码标记与标题层级，保护 ``` 代码围栏、丢弃跨页重复的纸质页眉
- 清洗页眉页脚 / 异常字符 / 冗余空白；切分按「标题边界强制断块 + token 预算贪心聚合 + 相邻重叠」，token 口径与 Embedding 发送端统一，切片不会在发送前被截断
- 父子双层切分（Parent 768 / Child 256 token）：仅 Child 建向量与 BM25 索引，命中后经 `parent_chunk_id` 回填同 Parent 正文作为生成上下文
- 入库经 `BackgroundTasks` 异步执行，BM25 索引先于向量建库，进度可查（`/api/kb/{id}/reindex/status`）

**检索与重排序**

- BM25：`rank_bm25` + jieba + 自定义领域术语词典（`data/processed/ai_terms.txt`）与停用词表（175 词）
- Dense：Qdrant 1024 维 Cosine，payload 携带 `kb_id / document_id / chunk_no` 做库级过滤
- Query 改写：口语化问题先改写为规范术语查询（非流式默认开启；流式默认关闭以压低 TTFT），改写失败自动回退原话
- 精排候选按 Parent 去重：同一父块的多个 Child 只保留 RRF 名次最高的一个，恢复 Reranker 区分度
- RRF 融合与 Cross-Encoder 精排分阶段记录延迟，逐次落 `retrieval_logs` 供离线分析

**问答生成**

- 证据约束 Prompt（资料不足按规定拒答），答案逐 token 流式
- 多轮上下文：带历史追问时注入近 6 条消息（上限 2000 字），并用 LLM 把「它 / 上述方法」补全为可独立检索的查询；首轮零额外开销
- 滚动摘要：历史超出窗口被丢弃的更早消息，由 LLM 增量压缩成一段摘要存入 `conversations.summary`（游标 `summary_upto_message_id` 避免重复摘要），随 system prompt 注入，长对话仍保留最开始的目标与关键事实；摘要失败自动沿用旧摘要、不阻断问答
- 引用溯源到片段级：文档名 / 页码 / 章节标题 / 片段预览 / 相关度分数，可经 API 独立取回
- 两层拒答：生成前按证据与分数硬拒（省一次生成开销），生成后按拒答标志软兜底
- QA 缓存 `qa:{kb_id}:{kb_version}:{sha256(query)}`，知识库版本递增使旧 key 自然失效；全库问答以 `scope=all` + 公共库版本之和为缓存维度（任一公共库变更即整体失效）；带历史或滚动摘要生成的答案只读不写缓存（key 只含 query，防跨会话串答）

**会话与治理**

- 会话/消息成对落库，先占位后回填以关联检索日志；标题取首个提问，续问不覆盖
- 知识库归属 `owner_id`：写操作（改库 / 上传 / 删除 / 重建索引）要求创建者本人或管理员，读操作全库可见；名称在同一创建者内唯一（重名返回 409，不同用户之间可重名），列表与详情返回创建者用户名
- 版本流水 `kb_version_logs` 记录「谁、因何、从 vN 到 vN+1、影响多少片段」，知识库详情页可直接查看

**周边**

- JWT 认证、`student` / `admin` 角色、账号启停；回答点赞/点踩反馈
- `/health` 返回 MySQL / Redis 连通性状态（依赖未启动时整体 `degraded` 但 HTTP 仍 200，便于骨架验证）；FastAPI 自动文档 `/docs`
- Vue 3 + Element Plus 四页：智能问答 / 知识库管理 / 历史会话 / 登录，Markdown 渲染 + 引用卡片 + 打字机效果

## 技术栈

| 层次 | 选型 |
|---|---|
| 后端 | Python 3.11 + FastAPI + SQLAlchemy 2 + Alembic |
| 前端 | Vue 3 + Element Plus + Pinia + Vue Router + Vite |
| 结构化存储 | MySQL 8.0（utf8mb4） |
| 缓存 / 进度状态 | Redis 7 |
| 向量数据库 | Qdrant（1024 维 / Cosine） |
| Embedding | `BAAI/bge-large-zh-v1.5` |
| Reranker | `BAAI/bge-reranker-v2-m3`（Cross-Encoder） |
| 生成模型 | 默认 `deepseek-ai/DeepSeek-V3`；对比 `Qwen/Qwen2.5-72B-Instruct` / `zai-org/GLM-4.5-Air` |
| 扫描版 OCR | `Qwen/Qwen3-VL-30B-A3B-Instruct`（逐页转带页码标记的 Markdown） |
| 关键词检索 | rank_bm25 + jieba + 自定义术语词典 |
| 排名融合 | RRF（k=60，Top-M=15） |
| 通信 | RESTful + SSE（sse-starlette） |
| 模型接入 | 硅基流动 OpenAI 兼容 API（`LLM_BASE_URL` 可换任何兼容端点） |
| 部署 | Docker Compose 全栈 5 服务（MySQL / Redis / Qdrant / FastAPI / Nginx），前后端单机一键部署 |
| 离线评测 | 检索层四方案 / 答案层人工判定 / 多模型对比 / 端到端性能 / 流式 TTFT |

> 四个模型全部走 OpenAI 兼容 API，无需本地 GPU、无需下载权重。换自建 vLLM / Ollama 只需改 `LLM_BASE_URL` 与对应模型名。

## 快速开始

### 1. 环境要求

- Python 3.11+、Node.js 18+、Docker Desktop
- 一个 OpenAI 兼容的 API Key（默认对接[硅基流动](https://cloud.siliconflow.cn)，免费额度即可跑通）

### 2. 起基础设施

```bash
cd deploy
docker compose up -d          # MySQL 3306 / Redis 6379 / Qdrant 6333
```

### 3. 起后端

```bash
cd backend
python -m venv venv
# Windows PowerShell: venv\Scripts\Activate.ps1 ｜ Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # Windows 用 copy；至少填 SILICONFLOW_API_KEY
alembic upgrade head          # 建表（含权限与版本流水迁移）
python -m scripts.init_admin  # 幂等创建默认管理员 admin / admin123

uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. 起前端

```bash
cd frontend
npm install
npm run dev                   # http://localhost:5174（CORS 默认放行 5174；5173 已分配给微商城项目）
```

### 5. 冒烟验证

```bash
curl http://127.0.0.1:8000/health          # MySQL / Redis 连通性状态
open http://127.0.0.1:8000/docs            # 交互式 API 文档
```

登录后进「知识库管理」上传一个 PDF 或 TXT，回到「智能问答」提问即可看到流式答案与引用卡片。

### 生产部署（云服务器）

应用本体已容器化：`backend/Dockerfile`（python:3.11-slim，启动时自动 alembic 迁移 + 初始化管理员）与 `frontend/Dockerfile`（node 构建 + nginx 托管 dist，`/api` 同源反代并针对 SSE 关闭缓冲）。

```bash
cd deploy
cp .env.example .env    # 必填 SECRET_KEY（强随机）与 SILICONFLOW_API_KEY
docker compose up -d --build
```

- 5 服务：mysql / redis / qdrant / backend / frontend；数据库端口默认仅绑 `127.0.0.1`，公网入口由 `WEB_PORT` 控制（本机部署实测 8080，需安全组放行）
- 2GB 小内存机器可跑：compose 内已限制 MySQL buffer pool / Redis maxmemory / Qdrant 搜索线程，建议配合 4G swap
- 数据持久化：`data/raw`（上传原文）与 `data/processed`（BM25 pkl + 术语词典）以 volume 挂载宿主机仓库目录，重建容器不丢数据

## 扫描版教材入库（VLM OCR）

扫描版 PDF 常见形态是纯图片（单本 280–460 MB、文字层为空），直接上传解不出正文；转成「图片 + 隐形文字层」的搜索版也不行——隐形层字号只有 4–6 pt，会让基于字号判标题的解析器彻底失效（实测 1216 个切片出现 1013 个不同标题，其中 35 % 是出版社信息/公式碎片，均长仅 91 字）。

因此扫描版统一走「先 OCR 成 Markdown，再当作文档上传」：

```powershell
cd backend
$env:PYTHONPATH="."

# 1) 逐页 OCR（断点续跑：中断后重跑同一命令即可，已完成页走页缓存）
.\venv\Scripts\python.exe -m scripts.ocr_textbook --all --src ./data/raw
#    单本试点：--book 数据结构 --src ./data/raw --pages 100-120
#    跳过封面/版权/目录：--skip-front 12

# 2) 质量闸门：均长 / 失败页率 / 页码覆盖率 / 可疑标题率 / 超长切片率，不达标退出码 1
.\venv\Scripts\python.exe -m scripts.ocr_quality --all

# 3) 入库：建库 + 上传 + 轮询建库状态，打印每本的 chunk / 向量数
.\venv\Scripts\python.exe -m scripts.load_kb --kb 数据结构 --file "..\data\ocr\数据结构.md"

# 4) 抽查：走线上同一条 SSE 链路，打印拒答标志与引用的页码 / 小节标题
.\venv\Scripts\python.exe -m scripts.check_kb --kb-id 983 --question "什么是广义表"
```

要点：

- 产物格式为 `<!-- PAGE:页码 -->` 标记行 + 该页 Markdown；识别失败的页写 `<!-- PAGE:n FAILED -->`，入库时整页跳过，不会变成检索证据。**页码来自写入端而不是模型识别**，因此引用卡片上的「p104」是真实书页。
- 模型选型有实测依据（见 `backend/app/services/ingestion/vlm_ocr.py` 模块说明）：`Qwen3-VL-30B-A3B` 与 32B 准确率无差、单页快约 20 %；`DeepSeek-OCR` 虽 3 s/页但会静默输出空页，`PaddleOCR-VL` 输出含坐标 token，均已排除。可用 `VLM_OCR_MODEL` 替换。
- 单页约 10–20 秒（`VLM_OCR_WORKERS=5` 并发，超配额返回 429）；批量按「小本优先」排序，同样耗时下能多完成几本。
- `scripts.ocr_textbook` 的 `--src` 默认值指向作者本地教材目录，公开使用时请显式指定。
- 前端「知识库」页也可直接上传 `.md`（与 `.pdf/.txt` 同一入口）。

## API 一览

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/auth/login` | 登录，返回 JWT |
| GET | `/api/auth/me` | 当前用户 |
| GET | `/health` | MySQL / Redis 连通性 |
| POST / GET | `/api/kb` | 创建 / 列出知识库 |
| GET / DELETE | `/api/kb/{kb_id}` | 详情 / 删除（含向量与索引清理） |
| POST | `/api/kb/{kb_id}/documents` | 上传文档，异步触发入库流水线 |
| GET | `/api/kb/{kb_id}/documents` | 文档列表 |
| POST | `/api/kb/{kb_id}/reindex` | 整库重建索引 |
| GET | `/api/kb/{kb_id}/reindex/status` | 建库进度 |
| GET | `/api/kb/{kb_id}/versions` | 版本流水 |
| GET / DELETE | `/api/documents/{document_id}` | 文档处理状态 / 删除文档 |
| POST | `/api/chat/stream` | **SSE 流式问答**（落库会话与消息） |
| POST / GET | `/api/conversations` | 创建 / 列出会话 |
| GET / DELETE | `/api/conversations/{conv_id}` | 会话详情（含消息与引用）/ 删除 |
| POST | `/api/conversations/{conv_id}/messages` | 会话内提问（非流式，走缓存） |
| GET | `/api/messages/{message_id}/citations` | 引用溯源 |
| POST | `/api/feedbacks` | 提交 / 更新回答反馈（同一消息幂等） |
| GET | `/api/feedbacks/{message_id}` | 查询某条消息的反馈 |

## SSE 事件协议

`POST /api/chat/stream`，请求体 `{query, kb_id?, conversation_id?}`，响应为具名事件流：

| 事件 | data | 用途 |
|---|---|---|
| `meta` | `conversation_id` / `message_id` / `user_message_id` / `kb_id` | 前端持有会话 id，用于续问与刷新后恢复历史 |
| `status` | `stage`: `retrieving` / `retrieved` / `generating` / `error`，附证据数、`top_score`、`degraded`、检索耗时 | 阶段进度提示 |
| `token` | 答案增量字符串 | 打字机拼接 |
| `citations` | 引用数组 | 渲染引用卡片 |
| `done` | `refused` / `cache_hit` / `answer_chars` / `evidence_count` / `top_score` / `degraded` / `retrieval_ms` / `llm_ms` | 结束统计；命中缓存时直接 `token`+`citations`+`done` 短路，不再生成 |

## 关键配置

完整清单见 [`backend/.env.example`](backend/.env.example)，最常动的是这几项：

| 变量 | 默认 | 说明 |
|---|---|---|
| `SILICONFLOW_API_KEY` | — | 模型服务 Key，唯一必填项 |
| `LLM_BASE_URL` / `LLM_MODEL` | `https://api.siliconflow.cn/v1` / `deepseek-ai/DeepSeek-V3` | 换成任意 OpenAI 兼容端点 |
| `EMBEDDING_MODEL` / `RERANKER_MODEL` | `BAAI/bge-large-zh-v1.5` / `BAAI/bge-reranker-v2-m3` | 换 Embedding 模型必须同步改 `EMBEDDING_DIM` 并重建索引 |
| `BM25_TOP_K` / `DENSE_TOP_K` / `RRF_K` / `RRF_TOP_M` / `RERANK_TOP_N` | 20 / 20 / 60 / 15 / 5 | 检索链路参数，取值依据见上文实测 |
| `RERANK_PARENT_DEDUP` | true | 精排候选按 Parent 去重（同一父块只保留名次最高的 Child） |
| `REFUSAL_TOP_SCORE_THRESHOLD` | 0.117（config 兜底 0.25） | 硬拒答阈值，**仅在精排成功时生效**；100 条口径下有答案/无答案分数区间重叠（`separable=false`），阈值不再单独承担全部拒答职能，误报由生成层兜底（见「两层拒答防线的实证」） |
| `QUERY_REWRITE_ENABLED` / `QUERY_REWRITE_STREAM_ENABLED` | true / false | 非流式改写开、流式改写关（优先 TTFT）；两种失败都回退原话 |
| `MAX_HISTORY_MESSAGES` / `MAX_HISTORY_CHARS` | 6 / 2000 | 多轮上下文注入上限（按字符预算从新到旧截断） |
| `ROLLING_SUMMARY_ENABLED` / `ROLLING_SUMMARY_MAX_CHARS` / `ROLLING_SUMMARY_MAX_TOKENS` | true / 600 / 400 | 滚动摘要开关、摘要长度上限与 LLM 输出上限（超出窗口的早期消息增量压缩后注入 Prompt） |
| `QA_CACHE_ENABLED` / `QA_CACHE_TTL_SECONDS` | true / 3600 | QA 缓存开关与 TTL |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 384 / 64 | 切片 token 预算与重叠 |
| `PARENT_CHUNK_SIZE` / `CHILD_CHUNK_SIZE` | 768 / 256 | 父子双层切分粒度（Parent 供生成，Child 供检索） |
| `MAX_UPLOAD_SIZE_MB` / `ALLOWED_FILE_TYPES` | 50 / `pdf,txt,md` | 上传限制 |
| `VLM_OCR_MODEL` / `VLM_OCR_WORKERS` / `VLM_OCR_DPI` | `Qwen/Qwen3-VL-30B-A3B-Instruct` / 5 / 200 | 扫描版入库 |
| `CORS_ORIGINS` | `http://localhost:5174,...` | 逗号分隔 |

> 配置原则：所有可调项都在 `.env.example` 显式列出，不依赖代码默认值，避免「本地跑得通、部署缺配置」。

## 项目结构

```
.
├── backend/
│   ├── app/
│   │   ├── api/              # 路由：auth / kb / documents / messages / chat / conversations / feedbacks
│   │   ├── core/             # 配置、数据库、Redis、JWT 与依赖注入
│   │   ├── models/           # SQLAlchemy 模型
│   │   ├── schemas/          # Pydantic 模型
│   │   ├── services/
│   │   │   ├── ingestion/    # 解析(PDF/TXT/MD) · 清洗 · 父子双层切分 · 流水线 · 存储 · 版本流水 · VLM OCR
│   │   │   ├── retrieval/    # Query 改写 · BM25 · Dense · RRF · Qdrant · Embedding · 建库 · 进度 · 检索日志
│   │   │   ├── rerank/       # Cross-Encoder 精排（含降级）
│   │   │   ├── rag/          # 生成 · 流式 · 引用 · 拒答 · 缓存
│   │   │   └── chat/         # 会话编排（落库 + 缓存 + 流式 + 滚动摘要）
│   │   └── utils/            # Token 估算（切分与发送共用口径）
│   ├── alembic/versions/     # 迁移：初始表结构 / 会话 kb_id 可空 / 知识库 owner / 版本流水
│   ├── scripts/              # 评测：run_evaluation · run_answer_eval · significance_test · run_performance · measure_ttft · run_functional_tests；工具：init_admin · build_vector_index · probe_retrieval_breakdown · ocr_textbook · ocr_quality · load_kb · check_kb · fix_degenerate_chunks
│   ├── tests/                # 374 个单元与集成测试
│   └── .env.example
├── frontend/
│   └── src/{api,router,stores,styles,views}
├── data/
│   ├── raw/                  # 上传的原始文档（不入库）
│   ├── ocr/                  # VLM OCR 产物（不入库）
│   ├── processed/            # 术语词典 / 停用词表入库，.pkl 索引不入库
│   └── eval/                 # 检索层 / 答案层 / 多模型 / 性能 / TTFT 评测数据与分析
├── deploy/
│   ├── docker-compose.yml    # MySQL + Redis + Qdrant
│   └── mysql/init/           # 首次启动建库脚本
├── LICENSE                   # MIT
└── README.md
```

## 数据模型

| 表 | 作用 | 关键字段 |
|---|---|---|
| `users` | 账号与角色 | `role ∈ {student, admin}`、`status ∈ {active, disabled}`、bcrypt 哈希 |
| `knowledge_bases` | 知识库 | `owner_id`（归属，NULL 为无主库仅管理员可管）、`version`（缓存失效与流水定位） |
| `documents` | 文档元信息 | `hash`（同库去重）、`status ∈ {pending, processing, completed, failed}` |
| `document_chunks` | 检索最小单元 | `parent_chunk_id`（双层结构：Child 指向 Parent，Parent 不建索引）、`page_no` / `section_title`（引用溯源）、`chunk_hash`、`vector_point_id`（关联 Qdrant） |
| `kb_version_logs` | 版本流水 | `action ∈ {create, document_add, document_delete, reindex}`、`prev_version → version`、`operator_id`、`detail` |
| `conversations` / `messages` | 会话与问答 | `kb_id` 可为 NULL（全库会话）；`summary` / `summary_upto_message_id` 为滚动摘要及其增量游标；消息带 `citations_json`、`latency_ms` |
| `retrieval_logs` | 逐次检索快照 | `retriever_type ∈ {bm25, dense, hybrid, hybrid_rerank}`、`results_json`、`latency_ms` |
| `feedbacks` | 回答评价 | `score ∈ {1, -1}`、`comment` |

删除链路全部走 DB 级联 + 服务层显式清理（Qdrant 向量、BM25 pkl、物理文件、Redis 进度），不留孤儿向量。

## 测试

```bash
cd backend
.\venv\Scripts\python.exe -m pytest tests -q      # Linux/macOS: python -m pytest tests -q
# 当前：374 passed（实测 138.59s，约 2 分 19 秒）
```

- 接口级功能回归：`scripts/run_functional_tests.py` 对运行中的服务跑 43 项 HTTP 用例（25 项功能 + 18 项异常/安全），不依赖 pytest 环境
- 依赖外部服务的用例通过 `skipif` 探测 MySQL / Redis / Qdrant / API Key，**缺环境自动跳过而不是报错**，CI 上无依赖也能跑纯单元部分
- 需要外部服务的用例一律独占资源：独立 Qdrant collection、随机命名的知识库、只清理本次新增的 Redis key，用例之间不互相覆盖，也不碰开发者正在用的数据
- 全链路 e2e 只把生成环节换成固定输出的假 LLM（检索、落库、缓存全走真实链路），避免大模型措辞波动把编排正确的链路误判为失败；真实生成的语义质量由拒答专项用例覆盖

## 设计取舍

几个「为什么不做」和「为什么这样做」，都是踩过坑之后的结论：

- **版本流水不提供回滚。** 只记录变更事实与摘要，不保存历史 chunk 正文与向量副本。回滚需要为每个版本保留全套切片副本，存储成本随语料规模线性增长，收益却远低于「重建索引」这条已经够用的路径。
- **全库问答用聚合版本做缓存维度。** `scope=all` 时取全部公共库 `version` 之和，任一公共库变更即整体失效；宁可变更多次也不返回陈旧答案。带历史或滚动摘要生成的答案只读不写缓存——key 只含 query，写进去会被其他会话误用。
- **缓存 Key 必须含 `kb_id`。** 各知识库 version 都从 1 起，只用 version + query hash 会跨库碰撞。
- **拒答阈值按「无答案类」分布标定，且 `degraded` 时不套用。** 无答案类 120 个样本（10 query × 12 库）在 D 方案下的 top_score 分布为 p50=0.0146 / p75=0.0688 / p90=0.1979 / **max=0.7941**，与有答案组最低分 0.1496 **不可完全分离**（评测脚本判定 `separable: false`）。取 0.117 只能硬拒 83.3%（100/120），其余 16.7% 由生成后软拒答兜底——这正是两层拒答设计存在的意义，任何单阈值都做不到「彻底无关全挡住、有答案全放行」。降级后的 RRF 分与精排分量纲不同，混用阈值更是错上加错。
- **检索用 Child、生成用 Parent，精排前按 Parent 去重。** 细粒度 Child 提升匹配精度，但同父块的多个 child 同时进精排会互相挤占 Top-N 名额。同一评价集上去重前后对比：MRR@10 **0.6492 → 0.6738（+3.8%）**、跨 Chunk 类 Hit@5 0.8 → 0.9；代价是 Hit@5 0.800 → 0.775、GoldRecall@5 0.5233 → 0.455（同父块的多个 gold 在去重后 Top-5 只能覆盖一个 child，部分属评价口径效应——生成时反正会回填整个父块）。净收益为正，但不是「无损」。
- **流式链路默认不做 Query 改写。** 改写是检索前的一次串行 LLM 调用，实测把 TTFT 从 1.76 s 抬到 3.20 s；流式优先响应速度，改写只保留在非流式链路（`QUERY_REWRITE_STREAM_ENABLED` 可改回）。
- **Token 估算口径全局唯一。** 切分器与 Embedding 发送端共用 `utils/tokens.estimate_tokens`，否则「切分时以为合规、发送时被 API 拒 400」会让整篇文档静默入库失败。符号密集的公式页是真实触发场景。
- **BM25 索引先于向量建库。** 向量建库要调外部 API、可能失败或很慢，先把本地可用的稀疏索引建起来，任何时刻都能检索到内容。
- **问答落库采用「先占位后回填」。** assistant 消息先插入拿到 `message_id`，检索日志才能关联到这条消息；流式中断时回填已生成部分，不遗留空消息。
- **扫描版教材不硬解 PDF。** 与其在解析器里堆 OCR 兜底、再被隐形文字层的假标题打崩，不如把 OCR 做成显式的上游步骤，产物是可人工核对的 Markdown。

## 当前状态与路线图

已具备：完整入库/检索/生成链路、父子双层切分、Query 改写、多轮上下文（滑动窗口 + 滚动摘要）、SSE 流式、引用与两层拒答、会话与缓存、权限与版本流水、扫描版 OCR 工作流、检索层/答案层/多模型/性能/TTFT 评测脚本与方案间显著性检验（100 条 v0.4 口径下 D 方案增益全部显著）、答案层评价集扩充至 100 条并完成双人标注一致性校验（κ=0.717）、374 个测试与 43 项接口级功能回归、全栈容器化部署（Compose 5 服务 + Nginx 反代，已上云验证）。

尚未完成（欢迎 Issue / PR）：

- [ ] 检索失败案例自动归因（当前靠人工查看 `retrieval_logs`）
- [x] 答案层评价集扩充与双人标注一致性校验（v0.4：100 条，κ=0.717，27 条分歧已仲裁定稿）
- [ ] 前端组件级测试与 CI 流水线
- [ ] 多模型对比在 100 条双人口径下重跑（当前为旧 50 条单人口径）

## 许可证

[MIT](LICENSE)
