"""VLM OCR 服务（扫描版教材接入）

通过硅基流动视觉语言模型（默认 Qwen/Qwen3-VL-30B-A3B-Instruct）把扫描版 PDF 的
每一页「读」成 Markdown 文本，供后续解析-清洗-切分链路进入知识库。

背景：D 盘 12 本教材中 11 本为纯扫描图（原文字层提取字符数 = 0）且体积 280-460MB，
远超上传上限；而此前 RapidOCR 生成的「图片+隐形文字层」搜索版 PDF 把字号压到
4.0-5.7pt，导致 pdf_parser 的字号判标题彻底失效（实测 1216 个 chunk 出现 1012 个
互不相同的 section_title，且多为封面人名/出版社），chunk 平均仅 107.8 字。
本模块让模型直接给出 Markdown 标题层级与 LaTeX 公式，绕开字号依赖。

要点：
- 页 → 200dpi PNG → chat/completions（image_url data URI）→ Markdown，页码由调用侧
  以 `<!-- PAGE:n -->` 标记写入产物，不依赖模型识别页码
- 输出有效性校验（is_valid_markdown）：空文本、超短文本、坐标 token 残留、解码残留
  一律判为无效。VLM 偶发「秒回一个 `}`」这类静默失败，若不校验就会悄悄丢页
- 并发调用 + 429/超时指数退避；单页彻底失败只占位，不阻断整本
- 断点续跑：每页成功结果单独落 cache 目录，重跑只补缺页，产物按页序拼装
- 线程本地各自打开 PDF：PyMuPDF 的 document 对象不可跨线程共享
"""
from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf
from openai import APIError, OpenAI, RateLimitError

from app.core.config import settings

logger = logging.getLogger(__name__)

# 单页请求超时（秒）：VL 模型逐页生成较慢，实测 30-80s，给足余量
_REQUEST_TIMEOUT = 300.0
# SDK 内置重试次数（网络抖动/5xx）；限流与内容无效由本模块的 attempts 循环处理
_SDK_RETRIES = 2
# 单页最大尝试次数（含首试）
_MAX_ATTEMPTS = 3
# 退避基数（秒），第 n 次重试等待 _BACKOFF_BASE * 2**n；限流另加 _RATELIMIT_PENALTY
_BACKOFF_BASE = 3.0
_RATELIMIT_PENALTY = 10.0

# 正文页通常 800-1500 字，但封面/章首分隔页/整页插图可能只有一行标题（实测《java程序设计》
# 第 1 页全文即「# 第一部分 基础知识」），因此**不能拿长度当有效性判据**；
# 此处仅用于识别「整页只返回一个解码残留符号」的坏输出。
MIN_VALID_CHARS = 8
# 短于此字数接受时记日志，便于人工抽查是否漏识别
_SHORT_PAGE_CHARS = 30
# 页码标记：由 format_page_marker 写入、md_parser 读出，是 OCR 产物与解析链路之间的契约
# 第 2 组非空即该页转录失败（FAILED），解析侧必须跳过，不能当正文
PAGE_MARKER_RE = re.compile(r"^<!--\s*PAGE:(\d+)(?:\s+(FAILED))?\s*-->$")
FAILED_MARKER = "FAILED"


def format_page_marker(page_no: int, failed: bool = False) -> str:
    """生成产物中的页码标记行（与 PAGE_MARKER_RE 一一对应）。"""
    suffix = f" {FAILED_MARKER}" if failed else ""
    return f"<!-- PAGE:{page_no}{suffix} -->"


# 转录指令。刻意要求「不输出页眉页脚页码」——既省输出 token（实测可省 10%+），
# 也避免模型把页码识别成正文；页码统一由 PAGE_MARKER 提供。
OCR_PROMPT = """本页是中文计算机类教材的一页扫描图，请完整转录为 Markdown，严格遵守：
1. 标题用 # 标记层级：「第4章 …」或「4 聚类」用 #，「4.4 …」用 ##，「4.4.2 …」用 ###；「三、xxx」「算法4.2：xxx」这类小标题用 ## 或 ###。
2. 正文逐段转录，段落间空一行；不合并段落、不概括、不改写、不补充任何解释。
3. 数学公式用 LaTeX：行内用 \\( \\)，独立成行用 \\[ \\]；希腊字母、上下标、求和号必须完整，不得用汉字或字母近似代替。
4. 表格还原成 Markdown 表格；伪代码/算法逐步输出，保留行首编号。
5. 插图不描述外观，只在图注位置输出一行：[图：<图注原文>]。
6. 页眉、页脚、页码一律不要输出。
7. 只输出转录结果，不要任何说明文字，不要用代码块包裹整页。"""


class VLMOcrError(RuntimeError):
    """VLM OCR 调用失败（未配置 Key 或不可恢复的错误）。"""


@dataclass
class PageResult:
    """单页 OCR 结果。"""

    page_no: int                 # 1-based 页码
    markdown: str = ""           # 有效转录内容（无效时为空）
    attempts: int = 0            # 实际尝试次数
    seconds: float = 0.0         # 本页总耗时
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str = ""              # 最终失败原因（成功为空）

    @property
    def ok(self) -> bool:
        return bool(self.markdown)


@dataclass
class BookResult:
    """整本 OCR 汇总。"""

    pdf: Path = Path(".")
    out_path: Path = Path(".")
    total_pages: int = 0
    ok_pages: int = 0
    failed_pages: int = 0
    cached_pages: int = 0        # 断点续跑中直接复用的页数
    chars: int = 0
    seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    failures: list[int] = field(default_factory=list)

    def summary(self) -> str:
        avg = self.chars / self.ok_pages if self.ok_pages else 0.0
        return (
            f"{self.pdf.stem}: 成功 {self.ok_pages}/{self.total_pages} 页"
            f"（复用 {self.cached_pages}）平均 {avg:.0f} 字/页 "
            f"耗时 {self.seconds / 60:.1f} 分 tokens={self.prompt_tokens}+/{self.completion_tokens}-"
            + (f" 失败页={self.failures[:20]}" if self.failures else "")
        )


def is_valid_markdown(md: str | None) -> bool:
    """校验模型输出是否可作为该页转录结果。

    只拦三类真实出现过的失败，**绝不因输出短而判失败**（封面/分隔页本来就短）：
    - 空输出
    - 坐标 token 残留（PaddleOCR-VL 输出夹 `<|LOC_160|>`，需官方 parser 才能还原）
    - 解码残留（DeepSeek-OCR 实测三页里两页只返回 `}`、`}^` 这类 1-10 字符碎片）
    """
    text = (md or "").strip()
    if not text:
        return False
    if "|LOC_" in text or text.startswith("<|"):
        return False
    if len(text) < MIN_VALID_CHARS and text[0] in "}]^":
        return False
    return True


class VLMOcrService:
    """扫描版 PDF → Markdown 的 VLM OCR 封装。

    默认参数取自 settings，脚本侧可覆盖以便调整模型、并发与试点页范围。
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        dpi: int | None = None,
        max_tokens: int | None = None,
        workers: int | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else settings.SILICONFLOW_API_KEY
        self.base_url = base_url or settings.LLM_BASE_URL
        self.model = model or settings.VLM_OCR_MODEL
        self.dpi = dpi or settings.VLM_OCR_DPI
        self.max_tokens = max_tokens or settings.VLM_OCR_MAX_TOKENS
        self.workers = max(1, workers or settings.VLM_OCR_WORKERS)
        self._client: OpenAI | None = None
        self._local = threading.local()
        self._lock = threading.Lock()

    # ---------- 基础设施 ----------

    @property
    def client(self) -> OpenAI:
        """懒加载并复用 OpenAI 客户端（线程安全：SDK 客户端本身可共享）。"""
        if self._client is None:
            if not self.api_key or self.api_key.startswith("sk-xxx"):
                raise VLMOcrError("未配置有效的 SILICONFLOW_API_KEY，无法调用 VLM OCR")
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=_REQUEST_TIMEOUT,
                max_retries=_SDK_RETRIES,
            )
        return self._client

    def _doc(self, pdf_path: Path) -> pymupdf.Document:
        """返回当前线程独占的 PDF 句柄（PyMuPDF document 不可跨线程共享）。"""
        cached = getattr(self._local, "doc", None)
        cached_path = getattr(self._local, "path", None)
        if cached is not None and cached_path == str(pdf_path):
            return cached
        doc = pymupdf.open(str(pdf_path))
        self._local.doc = doc
        self._local.path = str(pdf_path)
        return doc

    def render_page(self, pdf_path: Path, page_no: int) -> str:
        """把 1-based 页码渲染为 base64 PNG。"""
        page = self._doc(pdf_path)[page_no - 1]
        zoom = self.dpi / 72.0
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
        return base64.b64encode(pix.tobytes("png")).decode()

    # ---------- 单页 ----------

    def ocr_page_once(self, img_b64: str) -> tuple[str, int, int]:
        """调用一次 VLM，返回 (markdown, prompt_tokens, completion_tokens)。"""
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": OCR_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                    ],
                }
            ],
            max_tokens=self.max_tokens,
            temperature=0.0,
        )
        usage = resp.usage
        return (
            (resp.choices[0].message.content or "").strip(),
            usage.prompt_tokens if usage else 0,
            usage.completion_tokens if usage else 0,
        )

    def ocr_page(self, pdf_path: Path, page_no: int) -> PageResult:
        """单页 OCR：无效输出与异常都重试，退避递增；最终失败返回空 markdown。"""
        res = PageResult(page_no=page_no)
        t0 = time.perf_counter()
        for attempt in range(_MAX_ATTEMPTS):
            res.attempts = attempt + 1
            try:
                md, ptok, ctok = self.ocr_page_once(self.render_page(pdf_path, page_no))
                if is_valid_markdown(md):
                    res.markdown = md
                    res.prompt_tokens = ptok
                    res.completion_tokens = ctok
                    res.seconds = time.perf_counter() - t0
                    if len(md) < _SHORT_PAGE_CHARS:
                        logger.info("第 %d 页仅 %d 字，按空白页/封面页接受：%s", page_no, len(md), md[:30])
                    return res
                res.error = f"输出无效（长度={len(md)}）：{md[:40]!r}"
                logger.warning("OCR 第 %d 页第 %d 次输出无效：%s", page_no, attempt + 1, res.error)
            except RateLimitError as exc:
                res.error = f"限流：{exc}"
                time.sleep(_BACKOFF_BASE * (2**attempt) + _RATELIMIT_PENALTY)
                continue
            except (APIError, OSError) as exc:
                res.error = f"{type(exc).__name__}: {str(exc)[:120]}"
                logger.warning("OCR 第 %d 页第 %d 次调用异常：%s", page_no, attempt + 1, res.error)
            if attempt < _MAX_ATTEMPTS - 1:
                time.sleep(_BACKOFF_BASE * (2**attempt))
        res.seconds = time.perf_counter() - t0
        return res

    # ---------- 整本 ----------

    @staticmethod
    def _cache_dir(out_path: Path, cache_tag: str | None = None) -> Path:
        """逐页缓存目录。

        给定 cache_tag（一般用书名）时按书名归一，这样试点页的产物能被整本重跑直接复用；
        未给定时退化为按产物文件名加 .pages 后缀。
        """
        if cache_tag:
            return out_path.parent / f".{cache_tag}.pages"
        return out_path.with_suffix(out_path.suffix + ".pages")

    def ocr_pdf(
        self,
        pdf_path: str | Path,
        out_path: str | Path,
        pages: Sequence[int] | None = None,
        progress_every: int = 10,
        cache_tag: str | None = None,
    ) -> BookResult:
        """整本（或指定页范围）OCR，返回汇总结果。

        - 已有逐页缓存的页直接复用，实现断点续跑
        - pages 为 None 时处理全部页，否则只处理给定 1-based 页码
        - 产物格式：`<!-- PAGE:n -->` 标记 + 该页 Markdown；失败页写 `<!-- PAGE:n FAILED -->`
        """
        pdf = Path(pdf_path)
        out = Path(out_path)
        if not pdf.exists():
            raise VLMOcrError(f"PDF 不存在：{pdf}")
        out.parent.mkdir(parents=True, exist_ok=True)
        cache = self._cache_dir(out, cache_tag)
        cache.mkdir(parents=True, exist_ok=True)

        probe = pymupdf.open(str(pdf))
        try:
            page_count = probe.page_count
        finally:
            probe.close()
        targets = list(pages) if pages else list(range(1, page_count + 1))
        targets = [p for p in targets if 1 <= p <= page_count]

        todo = [p for p in targets if not (cache / f"p{p:04d}.md").exists()]
        res = BookResult(pdf=pdf, out_path=out, total_pages=len(targets), cached_pages=len(targets) - len(todo))

        logger.info("开始 OCR %s：共 %d 页，待处理 %d 页，并发 %d", pdf.name, len(targets), len(todo), self.workers)
        t0 = time.perf_counter()
        state = {"done": 0}

        def _handle(pr: PageResult) -> None:
            state["done"] += 1
            res.seconds = time.perf_counter() - t0
            res.prompt_tokens += pr.prompt_tokens
            res.completion_tokens += pr.completion_tokens
            if pr.ok:
                (cache / f"p{pr.page_no:04d}.md").write_text(pr.markdown, encoding="utf-8")
            else:
                (cache / f"p{pr.page_no:04d}.fail").write_text(pr.error or "unknown", encoding="utf-8")
            if state["done"] % progress_every == 0 or state["done"] == len(todo):
                logger.info(
                    "  进度 %d/%d 页（已耗时 %.1f 分，失败 %d）",
                    state["done"], len(todo), (time.perf_counter() - t0) / 60, len(res.failures),
                )

        # 冷启动预热：实测端点首请求会被排队，5 并发同发时首批 5 页全部撞上 300s 超时
        # 再重试，整本白等约 6.5 分钟。先串行跑 1 页拉热，再把剩余页放并发。
        head = todo[:1] if (self.workers > 1 and len(todo) > self.workers) else []
        rest = todo[len(head):]
        for page_no in head:
            _handle(self.ocr_page(pdf, page_no))

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for pr in pool.map(lambda p: self.ocr_page(pdf, p), rest):
                _handle(pr)

        for page_no in targets:
            cached_md = cache / f"p{page_no:04d}.md"
            if cached_md.exists():
                res.ok_pages += 1
                res.chars += len(cached_md.read_text(encoding="utf-8"))
            else:
                res.failed_pages += 1
                res.failures.append(page_no)

        self._assemble(cache, out, targets)
        res.seconds = time.perf_counter() - t0
        logger.info("%s", res.summary())
        return res

    @staticmethod
    def _assemble(cache: Path, out: Path, targets: Iterable[int]) -> None:
        """按页序把逐页缓存拼成产物文件，失败页写 FAILED 标记（绝不静默丢页）。"""
        parts: list[str] = []
        for page_no in targets:
            md_file = cache / f"p{page_no:04d}.md"
            if md_file.exists():
                body = md_file.read_text(encoding="utf-8")
                parts.append(f"{format_page_marker(page_no)}\n\n{body}\n")
            else:
                parts.append(f"{format_page_marker(page_no, failed=True)}\n")
        out.write_text("\n".join(parts), encoding="utf-8")


def write_progress(path: str | Path, payload: dict[str, Any]) -> None:
    """写批量进度 sidecar（供脚本记录整本级别的成功/失败统计，便于中断后查看）。"""
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
