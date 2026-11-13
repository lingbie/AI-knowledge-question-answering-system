"""文件删除的 Windows 加固。

Windows 上刚写入的文件可能被杀毒软件/Windows 索引器短暂占用
（默认共享模式不含 FILE_SHARE_DELETE），写入后立即 unlink/rmtree
可能抛 PermissionError。本模块提供短间隔重试封装，删除失败时
重试若干次，仍失败则抛出原始异常由调用方决定降级行为。
"""
import shutil
import time
from pathlib import Path

# 重试参数：覆盖 AV/索引器的瞬时扫描占用（全量 IO 负载下可达数百毫秒至秒级）
_RETRY_ATTEMPTS = 10
_RETRY_DELAY = 0.25


def unlink_with_retry(
    path: Path,
    attempts: int = _RETRY_ATTEMPTS,
    delay: float = _RETRY_DELAY,
) -> None:
    """删除单个文件，瞬时占用（PermissionError 等 OSError）时重试。"""
    for i in range(attempts):
        try:
            path.unlink(missing_ok=True)
            return
        except OSError:
            if i == attempts - 1:
                raise
            time.sleep(delay)


def rmtree_with_retry(
    path: Path,
    attempts: int = 5,
    delay: float = 0.2,
    ignore_errors: bool = False,
) -> None:
    """递归删除目录，瞬时占用时重试；目录不存在时静默返回。

    ignore_errors=True 时重试耗尽后静默返回（清理类调用），否则抛出原始异常。
    """
    for i in range(attempts):
        try:
            if path.exists():
                shutil.rmtree(path)
            return
        except OSError:
            if i == attempts - 1:
                if ignore_errors:
                    return
                raise
            time.sleep(delay)
