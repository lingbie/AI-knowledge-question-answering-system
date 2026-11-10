"""应用配置模块

使用 pydantic-settings 从环境变量 / backend/.env 文件加载配置。
所有配置项与 .env.example 一一对应。
"""
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录：backend/app/core/config.py -> parents[3] = 仓库根
PROJECT_ROOT = Path(__file__).resolve().parents[3]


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
