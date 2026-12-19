# 知识问答系统 - 后端镜像
# 构建：docker compose build backend（在 deploy/ 下，context=../backend）
# 运行时入口：docker-entrypoint.sh（alembic 迁移 -> init_admin -> uvicorn）
# 固定基础镜像 digest：避免 python:3.11-slim 浮动标签更新导致后续依赖层缓存整层失效
FROM python:3.11-slim@sha256:92367a2e4d19c31689d6260cb90e903ae39a5fa8ffceae7d825a4dbbf505d7cc

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 先装依赖（独立一层，代码改动时不重装）
# 使用阿里云 PyPI 镜像：海外出口带宽慢时显著加速依赖下载
COPY requirements.txt ./
RUN pip install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt

# 应用代码（config.py 位于 /app/app/core/，其 parents[3]=/app 即运行时项目根）
COPY alembic.ini docker-entrypoint.sh ./
COPY alembic ./alembic
COPY app ./app
COPY scripts ./scripts
RUN chmod +x docker-entrypoint.sh \
    && mkdir -p /app/data/raw /app/data/processed /app/data/ocr

EXPOSE 8000

# /health 返回 MySQL/Redis 连通性，依赖未就绪时整体 degraded 但 HTTP 仍 200
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
    CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

ENTRYPOINT ["./docker-entrypoint.sh"]
