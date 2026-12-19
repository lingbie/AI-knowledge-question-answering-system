"""应用配置模块

使用 pydantic-settings 从环境变量 / backend/.env 文件加载配置。
所有配置项与 .env.example 一一对应。
"""
import logging
import secrets
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录：backend/app/core/config.py -> parents[3] = 仓库根
PROJECT_ROOT = Path(__file__).resolve().parents[3]

logger = logging.getLogger(__name__)

# 已知的弱默认 SECRET_KEY（与 .env.example 中的占位值保持一致）
_WEAK_SECRET_DEFAULTS = {"", "change-me-to-a-random-secret-key", "changeme", "secret"}


class Settings(BaseSettings):
    """全局配置（单例，通过 get_settings() 获取）"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---------- 应用 ----------
    APP_NAME: str = "knowledge-qa-system"
    APP_ENV: str = "development"
    APP_DEBUG: bool = True
    API_PREFIX: str = "/api"

    # ---------- 安全 / JWT ----------
    SECRET_KEY: str = "change-me-to-a-random-secret-key"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440

    # ---------- CORS ----------
    # 逗号分隔的来源列表，如 "http://localhost:5174,http://127.0.0.1:5174"（前端固定跑 5174）
    CORS_ORIGINS: str = "http://localhost:5174,http://127.0.0.1:5174"

    # ---------- MySQL ----------
    MYSQL_HOST: str = "127.0.0.1"
    MYSQL_PORT: int = 3306
    MYSQL_USER: str = "root"
    MYSQL_PASSWORD: str = "root"
    MYSQL_DATABASE: str = "knowledge_qa"
    DATABASE_URL: str = ""

    # ---------- Redis ----------
    REDIS_HOST: str = "127.0.0.1"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0

    # ---------- Qdrant ----------
    QDRANT_HOST: str = "127.0.0.1"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION: str = "knowledge_chunks"
    EMBEDDING_DIM: int = 1024

    # ---------- 硅基流动 API ----------
    SILICONFLOW_API_KEY: str = ""
    LLM_BASE_URL: str = "https://api.siliconflow.cn/v1"
    LLM_MODEL: str = "deepseek-ai/DeepSeek-V3"
    EMBEDDING_MODEL: str = "BAAI/bge-large-zh-v1.5"
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    LLM_MAX_TOKENS: int = 2048
    LLM_TEMPERATURE: float = 0.3

    # ---------- VLM OCR（扫描版教材接入） ----------
    # 五模型实测选型：Qwen3-VL-30B-A3B 与 32B 准确率无差、单页快约 20%；
    # DeepSeek-OCR 虽 3s/页但存在静默输出空内容的页，PaddleOCR-VL 输出含坐标 token，均已排除。
    VLM_OCR_MODEL: str = "Qwen/Qwen3-VL-30B-A3B-Instruct"
    VLM_OCR_WORKERS: int = 5          # 并发页数，受 API Key 最大并发配额约束，超限返 429
    VLM_OCR_DPI: int = 200            # 页面渲染分辨率
    VLM_OCR_MAX_TOKENS: int = 3000    # 单页输出上限
    OCR_OUTPUT_DIR: str = "data/ocr"  # OCR 产物目录（派生数据，不入版本库）

    # ---------- 检索参数 ----------
    BM25_TOP_K: int = 20
    DENSE_TOP_K: int = 20
    RRF_K: int = 60
    RRF_TOP_M: int = 15
    RERANK_TOP_N: int = 5
    # Rerank 候选按 parent 去重（双层结构优化）：同一 parent 的多个 child 只保留 RRF 名次
    # 最高的一个进入精排。动机：细粒度 child 使同主题邻居块分数挤压（12 库双层实测：
    # 40 条中 8 条首 gold 名次下沉、MRR@10 由 0.697 降至 0.649），去重后候选为不同
    # parent 的代表性块，恢复 Reranker 区分度；RAG 层本就要扩展回 parent，对最终证据无损。
    # DB 中查不到的 chunk（测试 mock / 存量单层 chunk）各视为独立 parent，不受影响。
    RERANK_PARENT_DEDUP: bool = True
    # Query 改写（加分项 3）：检索前用 LLM 将口语化问题改写为精确查询，提升双路召回；
    # 论文对比实验（改写前后 Recall@5/MRR）通过 QUERY_REWRITE_ENABLED 开关切换
    QUERY_REWRITE_ENABLED: bool = True
    QUERY_REWRITE_TEMPERATURE: float = 0.1  # 改写要求确定性，低于答案生成温度
    QUERY_REWRITE_MAX_TOKENS: int = 64      # 改写输出短查询，防跑偏
    # 流式问答（SSE）是否走 Query 改写：改写是检索前的一次串行 LLM 调用（实测 0.3~1.5s），
    # 直接抬高流式首 token 延迟（TTFT）；默认 False——流式优先响应速度，非流式链路与
    # 论文对比实验（QUERY_REWRITE_ENABLED）不受影响。置 True 可恢复流式改写。
    QUERY_REWRITE_STREAM_ENABLED: bool = False

    # ---------- 多轮上下文 ----------
    # 追问时把本会话最近 N 条消息（user/assistant 交替）拼进 RAG Prompt，让模型理解指代与省略；
    # 检索仍只用当前问题（历史不参与召回，避免噪声），历史按字符预算从新到旧截断防 Prompt 膨胀。
    MAX_HISTORY_MESSAGES: int = 6
    MAX_HISTORY_CHARS: int = 2000
    # 滚动摘要：历史消息超出上述窗口被丢弃时，用 LLM 把被丢弃的更早消息压缩成一段摘要
    # 存入 conversations.summary 并随 Prompt 注入，避免长对话丢失最开始的信息
    ROLLING_SUMMARY_ENABLED: bool = True
    ROLLING_SUMMARY_MAX_CHARS: int = 600   # 摘要正文上限（超出截断）
    ROLLING_SUMMARY_MAX_TOKENS: int = 400  # 摘要 LLM 调用输出上限

    # ---------- 拒答（Day 29 两层拒答） ----------
    # 硬拒答阈值：仅当 Reranker 精排成功(degraded=False)时，top_score 低于此值直接拒答、不调 LLM。
    # 依据 50 条评价集正式标定（data/eval/eval_day38_analysis.md，2026-11-10）：
    # D 方案 top1 relevance_score 分布为 命中类 min=0.7407 / 无答案类 max=0.2027，二者完全可分；
    # 取 T=0.25 时无答案 100% 拒答、gold 命中类 0% 误拒（被拒的 2 条有答案 query 本身检索已失败）。
    REFUSAL_TOP_SCORE_THRESHOLD: float = 0.25

    # ---------- QA 缓存（Day 30，Redis） ----------
    # Key=qa:{kb_id}:{kb_version}:{query_hash}，TTL 默认 1 小时；kb.version 递增使旧版本 key 自然失效。
    QA_CACHE_ENABLED: bool = True
    QA_CACHE_TTL_SECONDS: int = 3600

    # ---------- Chunk 切分 ----------
    CHUNK_SIZE: int = 384       # 单个 Chunk 目标 token 数（近似）
    CHUNK_OVERLAP: int = 64     # 相邻 Chunk 重叠 token 数（近似）
    # 父子双层结构（加分项 P0-1）：Parent 用于答案生成上下文，Child 用于检索匹配（仅 Child 建向量/BM25）
    PARENT_CHUNK_SIZE: int = 768  # Parent Chunk 目标 token 数（答案上下文粒度）
    CHILD_CHUNK_SIZE: int = 256   # Child Chunk 目标 token 数（检索匹配粒度）

    # ---------- 文件上传 ----------
    UPLOAD_DIR: str = "data/raw"
    MAX_UPLOAD_SIZE_MB: int = 50
    # md 为 OCR 产物（带页码标记的 Markdown）的上传通道，由 md_parser 解析
    ALLOWED_FILE_TYPES: str = "pdf,txt,md"

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def _build_database_url(cls, v: str, info) -> str:
        """未显式配置 DATABASE_URL 时，由 MySQL 字段自动拼接"""
        if v:
            return v
        data = info.data
        return (
            f"mysql+pymysql://{data.get('MYSQL_USER', 'root')}:{data.get('MYSQL_PASSWORD', 'root')}"
            f"@{data.get('MYSQL_HOST', '127.0.0.1')}:{data.get('MYSQL_PORT', 3306)}"
            f"/{data.get('MYSQL_DATABASE', 'knowledge_qa')}?charset=utf8mb4"
        )

    @model_validator(mode="after")
    def _guard_secret_key(self) -> "Settings":
        """弱默认 SECRET_KEY 防线：生产环境拒绝启动，开发环境自动生成随机密钥。"""
        if self.SECRET_KEY in _WEAK_SECRET_DEFAULTS:
            if self.APP_ENV == "production":
                raise ValueError(
                    "生产环境必须配置强随机 SECRET_KEY（在 backend/.env 中设置，"
                    "可用 python -c \"import secrets; print(secrets.token_urlsafe(48))\" 生成）"
                )
            self.SECRET_KEY = secrets.token_urlsafe(48)
            logger.warning(
                "SECRET_KEY 为弱默认值，已自动生成随机密钥（重启后已有登录态将失效）；"
                "建议在 backend/.env 中配置固定强随机值"
            )
        return self

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def allowed_file_types_list(self) -> list[str]:
        return [t.strip().lower() for t in self.ALLOWED_FILE_TYPES.split(",") if t.strip()]

    @property
    def max_upload_size_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def upload_dir_path(self) -> Path:
        """上传根目录绝对路径。

        UPLOAD_DIR 为相对路径时相对项目根目录解析（而非 uvicorn 工作目录），
        确保文件统一落在仓库根的 data/raw 下。
        """
        p = Path(self.UPLOAD_DIR)
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    @property
    def ocr_output_dir_path(self) -> Path:
        """OCR 产物目录绝对路径，相对路径同样按项目根解析。"""
        p = Path(self.OCR_OUTPUT_DIR)
        return p if p.is_absolute() else (PROJECT_ROOT / p)


@lru_cache
def get_settings() -> Settings:
    """配置单例入口"""
    return Settings()


settings = get_settings()
