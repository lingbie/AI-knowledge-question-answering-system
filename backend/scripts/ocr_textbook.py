"""教材批量 OCR 预处理脚本（扫描版接入）

把 D:\\教材知识库 下的纯扫描 PDF 逐页交给硅基流动 VLM 转录为带页码标记的 Markdown，
产物落在 data/ocr/，再由上传口（md/txt 通道）进入既有解析-清洗-切分-建库链路。

用法（backend 目录下，需 $env:PYTHONPATH="."）：
    # 试点：只跑《数据结构》第 100-120 页，产物 data\\ocr\\数据结构_p100-120.md
    .\\venv\\Scripts\\python.exe -m scripts.ocr_textbook --book 数据结构 --pages 100-120

    # 整本
    .\\venv\\Scripts\\python.exe -m scripts.ocr_textbook --book 数据结构

    # 全部书（默认跳过已入库的机器学习），并跳过每本前 12 页封面/版权/目录
    .\\venv\\Scripts\\python.exe -m scripts.ocr_textbook --all --skip-front 12 --exclude 机器学习

说明：
- 逐页结果缓存在 data/ocr/.{书名}.pages/，中断后重跑只补缺页，试点页会被整本复用
- --workers 不要超过 API Key 的最大并发配额（免费账户默认 5），超限返回 429 由脚本退避重试
- 失败页在产物中留 `<!-- PAGE:n FAILED -->` 占位，绝不静默丢页
- 运行期间通过 SetThreadExecutionState 阻止系统进入待机（见 keep_awake）
"""
from __future__ import annotations

import argparse
import ctypes
import logging
import re
import sys
import time
from pathlib import Path

import pymupdf

from app.core.config import settings
from app.services.ingestion.vlm_ocr import VLMOcrService, write_progress

# 单页经验耗时（秒），仅用于开跑前的时间预估；实测 Qwen3-VL-30B-A3B 均值约 51s
_SEC_PER_PAGE = 51.0

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("ocr_textbook")
# httpx 会为每次 POST 打一行 INFO，8 小时批量下日志会被刷屏；进度由 vlm_ocr 每 10 页报一次
logging.getLogger("httpx").setLevel(logging.WARNING)


def parse_pages(spec: str | None) -> list[int] | None:
    """解析页码范围：'100-120' 或 '5,8,100-120'；空规格返回 None（整本）。"""
    if not spec:
        return None
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(\d+)-(\d+)$", part)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            if lo > hi:
                raise ValueError(f"页码范围反了：{part}")
            pages.update(range(lo, hi + 1))
        elif part.isdigit():
            pages.add(int(part))
        else:
            raise ValueError(f"页码格式不正确：{part}（支持 '12' 或 '100-120'）")
    return sorted(pages)


def resolve_books(src: Path, book: str | None, exclude: list[str]) -> list[Path]:
    """按书名关键字筛选待处理 PDF，排除指定书名。"""
    if not src.exists():
        raise FileNotFoundError(f"源目录不存在：{src}")
    pdfs = sorted(src.glob("*.pdf"))
    if book:
        pdfs = [p for p in pdfs if book in p.stem]
    for word in exclude:
        pdfs = [p for p in pdfs if word not in p.stem]
    return pdfs


def out_name(stem: str, pages: list[int] | None) -> str:
    """试点产物带页码后缀，避免覆盖整本产物。"""
    if not pages:
        return f"{stem}.md"
    return f"{stem}_p{pages[0]}-{pages[-1]}.md"


# SetThreadExecutionState 标志位
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


def keep_awake(enable: bool = True) -> None:
    """运行期间阻止系统进入待机，退出时恢复默认策略。

    不是可选项：实测本机在 13:14-14:10 先后五次进入「新型待机」（System 日志 Kernel-Power 506/507），
    每次待机期间整个进程被冻结，吞吐从试点的 10.6 s/页（并发 5）滑到 29 s/页，
    并造成“请求 300s 超时”的假象（实际上是根本没在收发）。八小时挂机不卡住睡眠，
    一整晚可能只跑几十页。只影响当前进程的执行状态，不改系统电源方案。
    """
    if sys.platform != "win32":
        return
    flags = _ES_CONTINUOUS | (_ES_SYSTEM_REQUIRED if enable else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)
    logger.info("已%s系统待机", "禁止" if enable else "恢复允许")


def main() -> None:
    parser = argparse.ArgumentParser(description="扫描版教材批量 VLM OCR 预处理")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--book", help="按书名关键字处理单本，如 数据结构")
    group.add_argument("--all", action="store_true", help="处理源目录下全部 PDF")
    parser.add_argument("--src", default=r"D:\教材知识库", help="教材 PDF 所在目录")
    parser.add_argument("--out", default=None, help="产物目录，默认 settings.OCR_OUTPUT_DIR")
    parser.add_argument("--pages", default=None, help="只处理指定页码，如 100-120 或 5,8,20-30")
    parser.add_argument("--skip-front", type=int, default=0, help="跳过每本前 N 页（封面/版权/目录）")
    parser.add_argument("--exclude", action="append", default=[], help="按关键字排除书名，可重复")
    parser.add_argument("--workers", type=int, default=None, help="并发页数，默认 settings.VLM_OCR_WORKERS")
    parser.add_argument("--model", default=None, help="VL 模型名，默认 settings.VLM_OCR_MODEL")
    parser.add_argument("--dpi", type=int, default=None, help="渲染分辨率，默认 settings.VLM_OCR_DPI")
    args = parser.parse_args()

    src = Path(args.src)
    out_dir = Path(args.out) if args.out else settings.ocr_output_dir_path
    pages = parse_pages(args.pages)
    books = resolve_books(src, args.book if not args.all else None, args.exclude)

    if not books:
        print(f"在 {src} 下没有匹配的书本（book={args.book!r} exclude={args.exclude}）")
        return

    svc = VLMOcrService(model=args.model, workers=args.workers, dpi=args.dpi)

    plan: list[tuple[Path, list[int]]] = []
    for pdf in books:
        probe = pymupdf.open(str(pdf))
        total = probe.page_count
        probe.close()
        todo = pages if pages else list(range(args.skip_front + 1, total + 1))
        todo = [p for p in todo if 1 <= p <= total]
        plan.append((pdf, todo))
        print(f"{pdf.stem:<18} 共 {total:>4} 页 -> 本次处理 {len(todo):>4} 页")

    total_pages = sum(len(t) for _, t in plan)
    # 小本优先：目标是「保底 N 本入库」而非「页数均衡」。同样耗时下，升序处理能多完成几本：
    # 升序累计页数 172/355/581/815/1054… vs 字母序（Linux 350 页在前）350/604/843/1097…
    plan.sort(key=lambda item: len(item[1]))
    est_hours = total_pages * _SEC_PER_PAGE / max(1, svc.workers) / 3600
    print(
        f"\n模型={svc.model} 并发={svc.workers} DPI={svc.dpi} 产物目录={out_dir}\n"
        f"合计 {total_pages} 页，预估耗时约 {est_hours:.1f} 小时（按 {_SEC_PER_PAGE:.0f}s/页，小本优先）\n"
        f"开始时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n"
    )

    records: list[dict] = []
    t_all = time.perf_counter()
    keep_awake()
    try:
        for pdf, todo in plan:
            out = out_dir / out_name(pdf.stem, pages)
            try:
                res = svc.ocr_pdf(pdf, out, pages=todo, cache_tag=pdf.stem)
            except Exception as exc:  # noqa: BLE001 单本失败不阻断批量
                logger.exception("OCR %s 整体失败", pdf.name)
                records.append({"book": pdf.stem, "error": str(exc)[:200]})
                print(f"!! {pdf.stem} 失败：{exc}\n")
                continue
            records.append(
                {
                    "book": pdf.stem,
                    "out": out.as_posix(),
                    "total_pages": res.total_pages,
                    "ok_pages": res.ok_pages,
                    "failed_pages": res.failed_pages,
                    "cached_pages": res.cached_pages,
                    "chars": res.chars,
                    "minutes": round(res.seconds / 60, 1),
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "failures": res.failures[:50],
                }
            )
            print(f"{res.summary()}\n产物：{out}\n")
    finally:
        keep_awake(enable=False)

    write_progress(out_dir / "_progress.json", {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "books": records})
    ok = sum(r.get("ok_pages", 0) for r in records)
    bad = sum(r.get("failed_pages", 0) for r in records)
    print(
        f"全部完成：{len(records)} 本，成功 {ok} 页 / 失败 {bad} 页，"
        f"总耗时 {(time.perf_counter() - t_all) / 3600:.2f} 小时，进度见 {out_dir / '_progress.json'}"
    )


if __name__ == "__main__":
    main()
