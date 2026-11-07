"""OCR 产物质量核查脚本（入库前置闸门）

对 scripts/ocr_textbook.py 的产物跑一遍真实的 解析 -> 清洗 -> 切分 链路（不连库、不调
Embedding API），输出可判读的质量指标，并给出 pass/fail。

为什么需要它：RapidOCR 搜索版曾让 1216 个 chunk 出现 1012 个互不相同的「标题」
（实为封面人名、出版社），chunk 平均仅 107.8 字，肉眼翻产物很难发现。指标化一次、
阈值卡住，才敢把 2700+ 页批量灌进知识库。

用法（backend 目录下，需 $env:PYTHONPATH="."）：
    # 单个产物
    .\\venv\\Scripts\\python.exe scripts\\ocr_quality.py data\\ocr\\数据结构.md

    # 整个产物目录
    .\\venv\\Scripts\\python.exe scripts\\ocr_quality.py --all

    # 只看前 N 页（快速抽查）
    .\\venv\\Scripts\\python.exe scripts\\ocr_quality.py data\\ocr\\xx.md --max-pages 80

退出码：全部合格 0，任一不合格 1（可直接用于批量前的守门判断）。
"""
from __future__ import annotations

import argparse
import re
import statistics
import sys
from pathlib import Path

from app.core.config import settings
from app.services.ingestion.chunker import chunk_blocks
from app.services.ingestion.cleaner import clean_blocks
from app.services.ingestion.md_parser import parse_md
from app.services.ingestion.vlm_ocr import PAGE_MARKER_RE
from app.services.retrieval.embedding import MAX_INPUT_TOKENS, estimate_api_tokens

# 判定阈值均经实测标定，不是拍脑袋：
# - MIN_AVG_CHARS：VLM 试点 269 字/chunk（按字符计）vs 搜索版基线 107.8 字
# - MAX_FAILED_RATIO：放宽到 5%，因为整页插图/空白页本身就可能被判无效
# - 可疑标题占比：搜索版基线实测 355/1013 = 35.0%（把公式、正文句子当成标题），
#   VLM 试点 0/37 = 0%；取 10% 为红线，能干净分开两侧且留有余量
# - 超长 chunk：试点 1/60 个（估算 492 token，仅超 480 上限 12），由 embedding 截断防护兜住，
#   因此按占比 5% 判失败，而不是要求绝对为 0
MIN_AVG_CHARS = 160          # chunk 平均字数下限
MAX_FAILED_RATIO = 0.05      # 失败页占比上限
MIN_PAGE_COVERAGE = 0.8      # 有正文的页占有效页的下限
MAX_SUSPECT_TITLE_RATIO = 0.1  # 可疑标题占去重标题的比例上限
MAX_OVERLIMIT_RATIO = 0.05   # 需被 Embedding 截断的 chunk 占比上限
MIN_TITLES_FOR_SUSPECT_CHECK = 10  # 标题太少时不做可疑度判定

# “这不像标题”的特征：版权页字段，或长得像句子（正常标题短、带编号）
_SUSPECT_RE = re.compile(
    r"出版社|主编|副主编|责任编辑|责任印制|责任校对|印张|ISBN|定价|网址|经销|印刷"
)
_MAX_TITLE_CHARS = 30


def _page_stats(path: Path) -> tuple[int, int]:
    """统计产物中的总页标记数与 FAILED 页标记数。"""
    total = failed = 0
    for line in path.read_text(encoding="utf-8").split("\n"):
        match = PAGE_MARKER_RE.match(line.strip())
        if match:
            total += 1
            failed += 1 if match.group(2) else 0
    return total, failed


def _is_suspect_title(title: str) -> bool:
    """标题是否更像正文句子/版权页字段（而非章节名）。"""
    return bool(_SUSPECT_RE.search(title)) or len(title) > _MAX_TITLE_CHARS


def evaluate(path: Path, max_pages: int | None) -> dict:
    """对单个产物计算质量指标。"""
    total_pages, failed_pages = _page_stats(path)

    chunks = chunk_blocks(clean_blocks(parse_md(path)), document_id=0, kb_id=0)
    if max_pages:
        chunks = [c for c in chunks if c.page_no is None or c.page_no <= max_pages]

    lengths = [len(c.content) for c in chunks]
    titles = sorted({c.section_title for c in chunks if c.section_title})
    suspects = [t for t in titles if _is_suspect_title(t)]
    no_title = sum(1 for c in chunks if not c.section_title)
    over = [c for c in chunks if estimate_api_tokens(c.content) > MAX_INPUT_TOKENS]
    valid_pages = total_pages - failed_pages
    pages_with_text = len({c.page_no for c in chunks if c.page_no})

    return {
        "file": path.name,
        "total_pages": total_pages,
        "failed_pages": failed_pages,
        "failed_ratio": failed_pages / total_pages if total_pages else 0.0,
        "chunks": len(chunks),
        "avg_chars": statistics.fmean(lengths) if lengths else 0.0,
        "median_chars": statistics.median(lengths) if lengths else 0.0,
        "p95_chars": sorted(lengths)[int(len(lengths) * 0.95) - 1] if lengths else 0,
        "distinct_titles": len(titles),
        "suspect_titles": len(suspects),
        "suspect_ratio": len(suspects) / len(titles) if titles else 0.0,
        "suspect_samples": suspects[:5],
        "chunks_without_title": no_title,
        "overlimit_chunks": len(over),
        "overlimit_ratio": len(over) / len(chunks) if chunks else 0.0,
        "page_coverage": pages_with_text / valid_pages if valid_pages else 0.0,
        "empty": not chunks,
    }


def verdict(m: dict) -> list[str]:
    """返回不合格原因列表（空即合格）。"""
    reasons: list[str] = []
    if m["empty"]:
        reasons.append("未切出任何 chunk")
        return reasons
    if m["avg_chars"] < MIN_AVG_CHARS:
        reasons.append(f"chunk 平均字数 {m['avg_chars']:.0f} < {MIN_AVG_CHARS}")
    if m["failed_ratio"] > MAX_FAILED_RATIO:
        reasons.append(f"失败页占比 {m['failed_ratio']:.1%} > {MAX_FAILED_RATIO:.0%}")
    if m["page_coverage"] < MIN_PAGE_COVERAGE:
        reasons.append(f"页码覆盖率 {m['page_coverage']:.1%} < {MIN_PAGE_COVERAGE:.0%}")
    if m["overlimit_ratio"] > MAX_OVERLIMIT_RATIO:
        reasons.append(
            f"{m['overlimit_chunks']} 个 chunk（{m['overlimit_ratio']:.1%}）超过 Embedding 输入上限 "
            f"{MAX_INPUT_TOKENS} token"
        )
    if m["distinct_titles"] >= MIN_TITLES_FOR_SUSPECT_CHECK and m["suspect_ratio"] > MAX_SUSPECT_TITLE_RATIO:
        reasons.append(
            f"可疑标题 {m['suspect_titles']}/{m['distinct_titles']}（{m['suspect_ratio']:.0%}）"
            f"，例：{m['suspect_samples'][:3]}"
        )
    return reasons


def print_report(m: dict, reasons: list[str]) -> None:
    flag = "PASS" if not reasons else "FAIL"
    print(
        f"[{flag}] {m['file']}\n"
        f"       页 {m['total_pages']}（失败 {m['failed_pages']} {m['failed_ratio']:.1%}）"
        f" 覆盖率 {m['page_coverage']:.1%}   chunk {m['chunks']}"
        f"  均长 {m['avg_chars']:.0f}/中位 {m['median_chars']:.0f}/P95 {m['p95_chars']} 字\n"
        f"       标题 {m['distinct_titles']} 个（可疑 {m['suspect_titles']} {m['suspect_ratio']:.0%}）"
        f"   无标题 chunk {m['chunks_without_title']}"
        f"   超长 chunk {m['overlimit_chunks']}（{m['overlimit_ratio']:.1%}）"
    )
    for r in reasons:
        print(f"       !! {r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="OCR 产物质量核查")
    parser.add_argument("paths", nargs="*", help="产物 .md 文件路径")
    parser.add_argument("--all", action="store_true", help=f"核查 {settings.ocr_output_dir_path} 下全部产物")
    parser.add_argument("--max-pages", type=int, default=None, help="只统计前 N 页（快速抽查）")
    args = parser.parse_args()

    targets: list[Path] = [Path(p) for p in args.paths]
    if args.all:
        targets += sorted(settings.ocr_output_dir_path.glob("*.md"))
    targets = [p for p in targets if p.exists()]
    if not targets:
        print("没有可核查的产物（--all 或给出文件路径）")
        return 1

    print(f"CHUNK_SIZE={settings.CHUNK_SIZE} OVERLAP={settings.CHUNK_OVERLAP} "
          f"阈值：均长>={MIN_AVG_CHARS} 字、失败页<={MAX_FAILED_RATIO:.0%}、"
          f"覆盖率>={MIN_PAGE_COVERAGE:.0%}、可疑标题<={MAX_SUSPECT_TITLE_RATIO:.0%}、"
          f"超长 chunk<={MAX_OVERLIMIT_RATIO:.0%}\n")

    failed_books = 0
    for path in targets:
        m = evaluate(path, args.max_pages)
        reasons = verdict(m)
        print_report(m, reasons)
        failed_books += 1 if reasons else 0

    print(f"\n合计 {len(targets)} 份产物，合格 {len(targets) - failed_books} 份，不合格 {failed_books} 份")
    return 1 if failed_books else 0


if __name__ == "__main__":
    sys.exit(main())
