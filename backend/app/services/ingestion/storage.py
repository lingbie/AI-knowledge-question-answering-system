"""文件上传存储服务

职责：
- 校验文件类型（扩展名在 ALLOWED_FILE_TYPES 内）与大小（<= MAX_UPLOAD_SIZE_MB）
- 流式读取并计算 SHA256（用于去重）
- 落盘到 data/raw/{kb_id}/ 目录

不包含数据库逻辑，DB 记录与去重判断由 API 层负责。
"""
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from fastapi import HTTPException, UploadFile, status

from app.core.config import settings
from app.utils.files import rmtree_with_retry, unlink_with_retry

# 单次读取块大小（1MB），流式计算 hash 与写盘，避免大文件占用内存
_CHUNK_SIZE = 1024 * 1024

# 保留中文/字母/数字/下划线/点/短横线，其余替换为下划线，防止路径穿越与非法字符
_UNSAFE_NAME = re.compile(r"[^\w.\-\u4e00-\u9fff]")


@dataclass
class StoredFile:
    """上传文件的元信息"""
    file_type: str   # pdf / txt / md
    size: int        # 字节
    hash: str        # SHA256
    path: Path       # 绝对路径
    rel_path: str    # 相对项目根目录的路径（写入 DB）


def _validate_ext(filename: str) -> str:
    """校验扩展名，返回小写类型（pdf/txt/md）。非法类型抛 400。"""
    suffix = Path(filename).suffix.lower().lstrip(".")
    allowed = settings.allowed_file_types_list
    if suffix not in allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"不支持的文件类型 '.{suffix}'，仅允许：{', '.join(allowed)}",
        )
    return suffix


def _safe_filename(filename: str) -> str:
    """清洗文件名，去除路径分隔符与非法字符，避免路径穿越。"""
    name = Path(filename).name  # 仅取 basename，丢弃任何目录部分
    name = _UNSAFE_NAME.sub("_", name).strip("._")
    return name or "unnamed"


async def save_upload(kb_id: int, file: UploadFile) -> StoredFile:
    """校验并保存上传文件到 data/raw/{kb_id}/，返回元信息。

    - 类型/大小非法抛 HTTPException
    - 文件名为空抛 400
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="文件名不能为空",
        )

    file_type = _validate_ext(file.filename)
    max_bytes = settings.max_upload_size_bytes

    target_dir = settings.upload_dir_path / str(kb_id)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / _safe_filename(file.filename)

    hasher = hashlib.sha256()
    size = 0
    try:
        with target_path.open("wb") as out:
            while True:
                chunk = await file.read(_CHUNK_SIZE)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"文件超过大小上限 {settings.MAX_UPLOAD_SIZE_MB}MB",
                    )
                hasher.update(chunk)
                out.write(chunk)
    except HTTPException:
        # 超限或校验失败：清理半成品文件
        target_path.unlink(missing_ok=True)
        raise
    except Exception as exc:  # noqa: BLE001
        target_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"文件保存失败：{exc}",
        )
    finally:
        await file.close()

    if size == 0:
        target_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="文件内容为空",
        )

    rel_path = target_path.relative_to(settings.upload_dir_path.parent).as_posix()
    return StoredFile(
        file_type=file_type,
        size=size,
        hash=hasher.hexdigest(),
        path=target_path,
        rel_path=rel_path,
    )


def resolve_path(rel_path: str) -> Path:
    """将 DB 中存储的相对路径（相对 data/ 目录）还原为绝对路径。"""
    return settings.upload_dir_path.parent / rel_path


def remove_file(rel_path: str) -> None:
    """按相对项目根目录的路径删除物理文件（用于去重命中或回滚）。"""
    path = settings.upload_dir_path.parent / rel_path
    # Windows 下刚写入的文件可能被 AV/索引器瞬时占用，短重试后再放弃
    unlink_with_retry(path)


def remove_kb_dir(kb_id: int) -> None:
    """删除某知识库的整个上传目录 data/raw/{kb_id}（用于删除知识库/测试清理）。

    清理语义：重试后仍被占用则放弃（与原 ignore_errors 一致），不阻塞主流程。
    """
    rmtree_with_retry(settings.upload_dir_path / str(kb_id), ignore_errors=True)
