# 基于混合检索与重排序技术的知识问答系统

> 人工智能工程技术专业本科毕业设计
>
> 学生：唐凌 ｜ 学号：202301540126 ｜ 指导教师：周展

面向人工智能工程技术专业学习场景，围绕课程讲义、实验指导书、技术文档与项目实践资料，构建一个**可检索、可重排、可引用、可评价、可部署**的专业知识问答系统。

核心技术链路：

```
用户提问
  └─ BM25 关键词精确检索 ┐
                        ├─ RRF 排名融合 ─ Reranker 重排序 ─ RAG 生成 ─ 引用溯源 / 无答案拒答
  └─ Dense 语义向量检索 ┘
```

---

## 技术栈

| 层次 | 选型 |
|---|---|
| 后端 | Python 3.11 + FastAPI |
| 前端 | Vue 3 + Element Plus + Pinia + Vite |
| 结构化存储 | MySQL 8.0 |
| 缓存 | Redis 7 |
| 向量数据库 | Qdrant（1024 维 / Cosine） |
| Embedding | 硅基流动 API `BAAI/bge-large-zh-v1.5` |
| Reranker | 硅基流动 API `BAAI/bge-reranker-v2-m3` |
| 大模型 | 硅基流动 API `deepseek-ai/DeepSeek-V3` |
| 关键词检索 | rank_bm25 + jieba + 自定义术语词典 |
| 排名融合 | RRF（k=60，Top-M=15） |
| 通信 | RESTful API + SSE 流式输出 |
| 部署 | Docker Compose + Nginx |

> 大模型、Embedding、Reranker 均通过硅基流动（SiliconFlow）OpenAI 兼容 API 调用，无需本地下载模型。

---

## 目录结构

```
knowledge-qa-system/
├── frontend/          # Vue 3 前端
├── backend/           # FastAPI 后端
│   ├── app/
│   │   ├── api/       # 路由
│   │   ├── core/      # 配置、安全、依赖
│   │   ├── models/    # SQLAlchemy 模型
│   │   ├── schemas/   # Pydantic 模型
│   │   ├── services/  # 业务逻辑
│   │   │   ├── ingestion/   # 文档入库
│   │   │   ├── retrieval/   # 检索
│   │   │   ├── rerank/      # 重排序
│   │   │   └── llm/         # 大模型调用
│   │   └── utils/
│   ├── tests/
│   ├── alembic/
│   ├── requirements.txt
│   └── .env.example
├── data/
│   ├── raw/           # 原始文档
│   ├── processed/     # BM25 索引、术语词典
│   └── eval/          # 评价集
├── deploy/
│   ├── docker-compose.yml
│   ├── nginx/
│   └── scripts/
├── scripts/           # 辅助脚本
├── README.md
└── .gitignore
```

---

## 快速开始

> 以下为环境搭建说明，随开发进度逐步完善。

### 1. 环境要求

- Python 3.11+
- Node.js 18+
- Docker Desktop
- 硅基流动平台 API Key（https://cloud.siliconflow.cn）

### 2. 后端

```bash
cd backend
python -m venv venv
# Windows PowerShell
venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # 填写 SILICONFLOW_API_KEY 等配置
uvicorn app.main:app --reload
```

### 3. 前端

```bash
cd frontend
npm install
npm run dev
```

### 4. 基础设施（MySQL / Redis / Qdrant）

```bash
cd deploy
docker-compose up -d
```

---

## 核心功能

- **知识库与文档入库**：PDF/TXT 上传、解析、清洗、切片、索引与删除重建，保留页码、章节元数据。
- **混合检索**：BM25 + Dense 双路召回，RRF 融合。
- **重排序**：硅基流动 Cross-Encoder Reranker 二阶段精排。
- **RAG 问答**：证据约束生成，引用溯源（文档名/页码/章节/片段），证据不足拒答，SSE 流式输出。
- **用户与后台管理**：登录鉴权、权限区分（学生/管理员）、文档管理、会话历史、用户反馈。
- **效果评价**：50 条评价集，BM25 / Dense / 完整方案三种方案对比（Recall@5、MRR）。

---

## 分支策略

- `main`：稳定版本，每次里程碑打 Tag
- `develop`：日常集成开发
- `feature/*`：功能分支，从 `develop` 切出，完成后合并回 `develop`

---

## 许可

本项目为本科毕业设计，仅供学习与答辩使用。
