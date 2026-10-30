"""通用响应 Schema"""
from pydantic import BaseModel


class HealthComponent(BaseModel):
    """单个依赖服务的健康状态"""
    status: str  # up / down
    detail: str = ""


class HealthResponse(BaseModel):
    """/health 响应体"""
    status: str  # ok / degraded
    app: str
    env: str
    mysql: HealthComponent
    redis: HealthComponent
