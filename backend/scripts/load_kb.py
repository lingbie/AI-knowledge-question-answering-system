"""把 OCR 产物（或任意 PDF/TXT）批量灌进知识库的命令行入库工具

替代「在浏览器里一本本点上传」：一次调用完成 登录 -> 建库(可选) -> 上传 -> 轮询建库状态，
并把每本文档的 chunk 数、向量数打印出来，方便确认「这本真的进库了」。

用法（backend 目录下，需 $env:PYTHONPATH="."，后端已在跑）：
    # 一本：没有「数据结构」这个库就自动建
    .\\venv\\Scripts\\python.exe -m scripts.load_kb --kb 数据结构 --file ..\\data\\ocr\\数据结构.md

    # 多本 + 通配（每本一个同名知识库时，用 shell 展开或重复 --file）
    .\\venv\\Scripts\\python.exe -m scripts.load_kb --kb 教材 --file "..\\data\\ocr\\*.md"

    # 整个产物目录：逐本先过质量闸门，合格才建库入库（跳过不合格页试点产物）
    .\\venv\\Scripts\\python.exe -m scripts.load_kb --all-ocr

    # 指定已有库 id，并在上传后额外做一次整库重建索引
    .\\venv\\Scripts\\python.exe -m scripts.load_kb --kb-id 798 --file a.md --reindex

说明：
- 上传后后端会异步执行 解析->清洗->切分->BM25+向量建库，本脚本轮询 /api/documents/{id}
  直到 completed/failed；超时不算失败，打印当前进度并继续下一份
- 同名文件（SHA256 相同）后端会去重，脚本按返回码如实打印 duplicate
- --all-ocr 的库名取产物文件名（去掉 _p100-120 这类页码后缀），一本一个知识库，
  质量闸门不过的书不入库，避免用「能传但答不准」的脏语料拉低整体效果
"""
from __future__ import annotations

import argparse
import glob
import re
import sys
import time
from pathlib import Path

import httpx

from app.core.config import settings
from scripts.init_admin import DEFAULT_ADMIN_PASSWORD, DEFAULT_ADMIN_USERNAME

# 轮询参数：单文档建库主要是 Embedding 网络往返，千级 chunk 约 1-3 分钟
_POLL_INTERVAL = 5.0
_STATE_DONE = "completed"
_STATE_FAILED = "failed"
# 页码试点产物（如 数据结构_p100-120.md）不是整本教材，--all-ocr 不入库
_PILOT_SUFFIX_RE = re.compile(r"_p\d+(-\d+)?$", re.IGNORECASE)


def _kb_name_of(path: Path) -> str:
    """由产物文件名取知识库名：去掉页码范围后缀与括号备注。"""
    return _PILOT_SUFFIX_RE.sub("", path.stem).strip() or path.stem


def _login(client: httpx.Client, user: str, password: str) -> str:
    """登录取 JWT，失败直接退出（后续所有接口都要鉴权）。"""
    resp = client.post("/api/auth/login", json={"username": user, "password": password})
    resp.raise_for_status()
    return resp.json()["access_token"]


def _ensure_kb(client: httpx.Client, name: str) -> int:
    """按名称取知识库 id，不存在则创建。"""
    rows = client.get("/api/kb").raise_for_status().json()
    for row in rows:
        if row["name"] == name:
            print(f"知识库已存在：{name} (id={row['id']}, 文档 {row['document_count']} 个)")
            return int(row["id"])
    resp = client.post("/api/kb", json={"name": name, "description": "OCR 产物入库"})
    if resp.status_code == 409:  # 并发下可能已被创建，回查一次
        rows = client.get("/api/kb").raise_for_status().json()
        return next(int(r["id"]) for r in rows if r["name"] == name)
    resp.raise_for_status()
    kb = resp.json()
    print(f"已创建知识库：{name} (id={kb['id']})")
    return int(kb["id"])


def _wait_index(client: httpx.Client, doc_id: int, timeout: float) -> dict:
    """轮询文档详情直到建库完成/失败或超时，返回最后一次 index_status。"""
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        detail = client.get(f"/api/documents/{doc_id}").raise_for_status().json()
        last = detail.get("index_status") or {}
        state = last.get("state")
        if detail["status"] == _STATE_FAILED or state in (_STATE_DONE, _STATE_FAILED):
            last["doc_status"] = detail["status"]
            last["chunk_count"] = detail.get("chunk_count", last.get("chunk_count"))
            return last
        time.sleep(_POLL_INTERVAL)
    last["state"] = f"timeout>{int(timeout)}s"
    last["doc_status"] = "processing"
    return last


def load_files(client: httpx.Client, kb_id: int, files: list[Path], timeout: float) -> int:
    """逐个上传并等待建库，返回失败份数。"""
    bad = 0
    for path in files:
        size_kb = path.stat().st_size / 1024
        with path.open("rb") as fh:
            resp = client.post(
                f"/api/kb/{kb_id}/documents",
                files={"file": (path.name, fh, "text/markdown")},
                timeout=300.0,
            )
        if resp.status_code == 409:
            print(f"[skip] {path.name}（{size_kb:.0f}KB）已存在，后端按内容哈希去重")
            continue
        if resp.status_code not in (200, 201):
            bad += 1
            print(f"[FAIL] {path.name} 上传失败 {resp.status_code}：{resp.text[:160]}")
            continue
        doc = resp.json()
        print(f"[up] {path.name}（{size_kb:.0f}KB）-> document_id={doc['id']}，等待建库…")
        st = _wait_index(client, int(doc["id"]), timeout)
        if st.get("state") == _STATE_DONE and st.get("doc_status") == _STATE_DONE:
            print(
                f"[ok] {path.name} chunk={st.get('chunk_count')} 向量={st.get('vector_count')}"
            )
        else:
            bad += 1
            print(f"[FAIL] {path.name} state={st.get('state')} doc={st.get('doc_status')} 错误={st.get('error')}")
    return bad


def load_all_ocr(client: httpx.Client, timeout: float) -> tuple[list[str], list[str]]:
    """逐本「质量闸门 -> 建库 -> 入库」，返回 (已入库书名, 被拦书名)。

    闸门放在入库前而不是事后：一本不合格的书灌进库后，它的脏 chunk 会持续污染检索结果，
    删库重建比一开始不传便宜得多。
    """
    from scripts.ocr_quality import evaluate, verdict  # 只在 --all-ocr 下需要，避开循环依赖

    ocr_dir = settings.ocr_output_dir_path
    products = sorted(p for p in ocr_dir.glob("*.md") if not p.name.startswith("_"))
    if not products:
        print(f"产物目录没有可入库的 .md：{ocr_dir}")
        return [], []

    loaded: list[str] = []
    rejected: list[str] = []
    print(f"产物目录 {ocr_dir} 共 {len(products)} 份\n")
    for path in products:
        name = _kb_name_of(path)
        if name != path.stem:
            print(f"[skip] {path.name} 是页码试点产物，不作为整本入库")
            continue
        m = evaluate(path, None)
        reasons = verdict(m)
        if reasons:
            rejected.append(name)
            print(f"[FAIL] {name} 质量闸门不过：" + "；".join(reasons))
            continue
        print(f"[gate] {name} 合格：chunk {m['chunks']} 均长 {m['avg_chars']:.0f} 标题 {m['distinct_titles']}")
        bad = load_files(client, _ensure_kb(client, name), [path], timeout)
        if bad == 0:
            loaded.append(name)
    return loaded, rejected


def main() -> int:
    parser = argparse.ArgumentParser(description="OCR 产物/文档批量入库")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--kb", help="知识库名称，不存在则自动创建")
    group.add_argument("--kb-id", type=int, help="已有知识库 id")
    parser.add_argument("--file", action="append", default=[], help="待上传文件，可重复、支持通配")
    parser.add_argument(
        "--all-ocr", action="store_true",
        help="扫描整个 OCR 产物目录，逐本过质量闸门后入库（库名取书名）",
    )
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="后端地址")
    parser.add_argument("--username", default=DEFAULT_ADMIN_USERNAME)
    parser.add_argument("--password", default=DEFAULT_ADMIN_PASSWORD)
    parser.add_argument("--timeout", type=float, default=1800, help="单文档建库等待上限（秒）")
    parser.add_argument("--reindex", action="store_true", help="上传完成后额外触发整库重建索引")
    args = parser.parse_args()

    if not args.all_ocr and not args.file:
        parser.error("要么 --all-ocr，要么 --file 指定待上传文件")
    if args.all_ocr and (args.file or args.kb or args.kb_id):
        parser.error("--all-ocr 按书名自动建库，不要同时传 --file/--kb/--kb-id")

    files: list[Path] = []
    for spec in args.file:
        hits = sorted(Path(p) for p in glob.glob(spec)) if any(ch in spec for ch in "*?[") else [Path(spec)]
        missing = [p for p in hits if not p.exists()]
        if missing:
            print(f"文件不存在：{', '.join(str(m) for m in missing)}")
        files += [p for p in hits if p.exists()]
    if args.file and not files:
        print("没有可上传的文件")
        return 1

    with httpx.Client(base_url=args.api, timeout=60.0) as client:
        client.headers["Authorization"] = f"Bearer {_login(client, args.username, args.password)}"
        if args.all_ocr:
            loaded, rejected = load_all_ocr(client, args.timeout)
            print(f"\n入库完成 {len(loaded)} 本：{'、'.join(loaded) or '无'}")
            if rejected:
                print(f"质量闸门拦下 {len(rejected)} 本：{'、'.join(rejected)}")
            return 0 if loaded else 1

        kb_id = args.kb_id if args.kb_id else _ensure_kb(client, str(args.kb))
        print(f"共 {len(files)} 个文件 -> kb_id={kb_id}\n")
        bad = load_files(client, kb_id, files, args.timeout)
        if args.reindex:
            resp = client.post(f"/api/kb/{kb_id}/reindex")
            print(f"\n已触发整库重建索引：{resp.status_code} {resp.json().get('detail', '')}")

    print(f"\n完成：成功 {len(files) - bad} / 失败 {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
