"""入库后的真实问答抽查：一问一答打印引用页码与小节标题

用途：load_kb.py 只证明「chunk/向量数对了」，不能证明「问得答、引用对得上书页」。
本脚本走线上同一条 SSE 链路（/api/chat/stream），把每题的拒答标志、降级标志、
top 命中的 page_no / section_title / score 打印出来，用来人工判断这批语料是否真的可用。

用法（backend 目录下，需 $env:PYTHONPATH="."，后端已在跑）：
    # 内置题目集（教材常用概念题）抽查某个库
    .\\venv\\Scripts\\python.exe -m scripts.check_kb --kb-id 983

    # 自带题目，一行一题（UTF-8）
    .\\venv\\Scripts\\python.exe -m scripts.check_kb --kb-id 983 --question "什么是哈夫曼树"

    # 从文件读题目并给出通过率（低于 --min-answerable 时退出码 1，可做闸门）
    .\\venv\\Scripts\\python.exe -m scripts.check_kb --kb-id 983 --file ..\\data\\eval\\数据结构.txt

说明：拒答（refused）不算失败 —— 题目超出该库范围时拒答是正确行为，reason=no_evidence 多为超纲，
reason=low_score 才是检索质量问题。脚本只统计「有答案」的比例，引用页码全为 ? 则说明 OCR 产物丢了 PAGE 标记。
"""
from __future__ import annotations

import argparse
import json
import sys

import httpx

from scripts.init_admin import DEFAULT_ADMIN_PASSWORD, DEFAULT_ADMIN_USERNAME

# 教材类通用抽查题：不依赖具体书目，只用来验证「检索->生成->引用」链路是否真的通
DEFAULT_QUESTIONS = [
    "顺序表和链表在插入和删除操作上的性能差异是什么？",
    "什么是时间复杂度？如何分析一个循环程序的复杂度？",
    "请说明栈和队列的区别及各自典型应用场景。",
]


def _login(client: httpx.Client, user: str, password: str) -> str:
    resp = client.post("/api/auth/login", json={"username": user, "password": password})
    resp.raise_for_status()
    return str(resp.json()["access_token"])


def _ask(client: httpx.Client, query: str, kb_id: int) -> dict:
    """发一次 SSE 问答，聚合成 {answer, citations, refused, degraded, reason, top_score}。"""
    answer: list[str] = []
    out: dict = {"answer": "", "citations": [], "refused": None, "degraded": None, "reason": None}
    with client.stream("POST", "/api/chat/stream", json={"query": query, "kb_id": kb_id}) as resp:
        if resp.status_code != 200:
            resp.read()
            raise RuntimeError(f"问答接口返回 {resp.status_code}：{resp.text[:160]}")
        event = ""
        for line in resp.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
                continue
            if not line.startswith("data:"):
                continue
            data = json.loads(line.split(":", 1)[1].strip())
            if event == "token":
                answer.append(data if isinstance(data, str) else str(data))
            elif event == "citations":
                out["citations"] = data or []
            elif event == "done":
                out["refused"] = data.get("refused")
                out["degraded"] = data.get("degraded")
                out["reason"] = data.get("reason")
                out["top_score"] = data.get("top_score")
    out["answer"] = "".join(answer)
    return out


def check(client: httpx.Client, kb_id: int, questions: list[str], show: int) -> tuple[int, int]:
    """逐题提问并打印，返回 (可答题数, 总题数)。"""
    ok = 0
    for i, q in enumerate(questions, 1):
        res = _ask(client, q, kb_id)
        cits = res["citations"]
        answered = res["refused"] is False and bool(res["answer"].strip())
        ok += 1 if answered else 0
        flag = "答" if answered else "拒"
        print(f"[{flag}] {i}. {q}")
        print(
            f"     refused={res['refused']} reason={res['reason']} "
            f"degraded={res['degraded']} top_score={res.get('top_score')} 命中={len(cits)} 答案={len(res['answer'])}字"
        )
        for c in cits[:show]:
            page = c.get("page_no")
            print(
                f"     - p{page if page is not None else '?':<5} "
                f"score={c.get('relevance_score')!s:<8} {c.get('section_title')!r}"
            )
        if answered:
            print("     " + res["answer"][:150].replace("\n", " "))
    return ok, len(questions)


def main() -> int:
    parser = argparse.ArgumentParser(description="知识库问答抽查")
    parser.add_argument("--kb-id", type=int, required=True, help="要抽查的知识库 id")
    parser.add_argument("--question", action="append", default=[], help="自定义题目，可重复")
    parser.add_argument("--file", help="题目文件，一行一题（UTF-8）")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--username", default=DEFAULT_ADMIN_USERNAME)
    parser.add_argument("--password", default=DEFAULT_ADMIN_PASSWORD)
    parser.add_argument("--show", type=int, default=3, help="每题打印的引用条数")
    parser.add_argument("--min-answerable", type=float, default=0.0, help="可答比例下限，0 表示不设闸门")
    args = parser.parse_args()

    questions = list(args.question)
    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            questions += [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
    if not questions:
        questions = DEFAULT_QUESTIONS

    with httpx.Client(base_url=args.api, timeout=300.0) as client:
        client.headers["Authorization"] = f"Bearer {_login(client, args.username, args.password)}"
        print(f"kb_id={args.kb_id}  题数={len(questions)}\n")
        try:
            ok, total = check(client, args.kb_id, questions, args.show)
        except RuntimeError as exc:
            print(f"[FAIL] {exc}")
            return 1

    ratio = ok / total if total else 0.0
    print(f"\n可答 {ok}/{total}（{ratio:.0%}）")
    return 0 if ratio >= args.min_answerable else 1


if __name__ == "__main__":
    sys.exit(main())
