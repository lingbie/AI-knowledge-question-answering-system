"""API 路由聚合

业务路由统一注册到 api_router，由 main.py 挂载到 settings.API_PREFIX（/api）下。
健康检查（/health）单独挂载在根路径，见 main.py。
后续各周新增：auth、kb、documents、chat、messages、feedbacks ...
"""
from fastapi import APIRouter

api_router = APIRouter()
