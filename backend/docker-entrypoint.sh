#!/bin/sh
# 后端容器启动入口：数据库迁移 -> 初始化管理员 -> 启动 API 服务
# 失败即退出（set -e），避免迁移失败后带病运行
set -e

echo "[entrypoint] alembic upgrade head ..."
alembic upgrade head

echo "[entrypoint] init admin (幂等) ..."
python -m scripts.init_admin

echo "[entrypoint] uvicorn (workers=2) ..."
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2
