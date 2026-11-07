"""清理「零信息量退化 chunk」的一次性数据修复脚本。

背景（缺陷：符号密集文本被 embedding 拒 400）：
扫描版教材里的分隔线被 OCR 识别成一整行纯减号 / 纯转义下划线，这类片段
- 不含任何字母、数字、汉字（``str.isalnum()`` 对 CJK 也为 True），对检索毫无价值；
- 真实 token 数远高于旧估算口径，Embedding API 直接返回 400，逐条降级后仍失败，
  最终 ``vector_point_id`` 永久为 NULL（语义召回落空），而 BM25 却依然会命中它。

入库侧已在 cleaner 增加退化行剔除，新文档不再产生这类片段；本脚本负责清理
**修复前已入库**的历史数据：删除退化 chunk -> 重建受影响知识库的 BM25 -> 记一条版本流水。
向量化（Qdrant）无需处理：这些 chunk 本来就没有写入过向量点。

用法（在 backend 目录下）：
    .\\venv\\Scripts\\python.exe -m scripts.fix_degenerate_chunks          # 只报告，不改动
    .\\venv\\Scripts\\python.exe -m scripts.fix_degenerate_chunks --apply  # 实际删除并重建索引
脚本可重复执行：第二次运行只会报告「无可清理项」。
"""
from __future__ import annotations

import sys

from sqlalchemy import text

from app.core.database import SessionLocal
from app.models import DocumentChunk
from app.services.ingestion.versioning import bump_version
from app.services.retrieval.bm25_retriever import build_bm25_index

# 只处理足够长的退化串：短符号行可能是列表符或表格残片，留在库里影响极小
_MIN_LEN = 50


def _is_degenerate(content: str) -> bool:
    """整段不含任何字母 / 数字 / 汉字，即为一行（或多行）纯符号。"""
    return len(content) >= _MIN_LEN and not any(ch.isalnum() for ch in content)


def _find_candidates(db) -> list[DocumentChunk]:
    """全表扫描退化 chunk（一次性运维，量级可接受，不建额外索引）。"""
    rows = db.query(DocumentChunk).filter(DocumentChunk.vector_point_id.is_(None)).all()
    return [c for c in rows if _is_degenerate(c.content or "")]


def _describe(db, c: DocumentChunk) -> str:
    kb_id, filename = db.execute(
        text("SELECT d.kb_id, d.filename FROM documents d WHERE d.id = :i"), {"i": c.document_id}
    ).one()
    charset = "".join(sorted({ch for ch in c.content}))[:12]
    return (
        f"chunk_id={c.id} doc={c.document_id}({filename}) kb={kb_id} chunk_no={c.chunk_no} "
        f"len={len(c.content)} 字符集={charset!r}"
    )


def main(argv: list[str]) -> int:
    apply = "--apply" in argv
    db = SessionLocal()
    try:
        candidates = _find_candidates(db)
        print(f"退化 chunk 候选：{len(candidates)} 条")
        for c in candidates:
            print("  -", _describe(db, c))
        if not candidates:
            print("剩余缺向量 chunk：", db.execute(
                text("SELECT COUNT(1) FROM document_chunks WHERE vector_point_id IS NULL")
            ).scalar())
            return 0
        if not apply:
            print("未加 --apply，仅报告，数据库未改动。")
            return 0

        kb_ids = sorted({
            db.execute(text("SELECT kb_id FROM documents WHERE id = :i"), {"i": c.document_id}).scalar()
            for c in candidates
        })
        count_by_kb: dict[int, int] = {k: 0 for k in kb_ids}
        for c in candidates:
            kb = db.execute(
                text("SELECT kb_id FROM documents WHERE id = :i"), {"i": c.document_id}
            ).scalar()
            count_by_kb[kb] += 1
            db.delete(c)
        db.commit()  # 业务变更先落地，版本流水自行 commit，二者不共享事务

        for kb in kb_ids:
            n = build_bm25_index(db, kb)
            detail = f"数据修复：删除 {count_by_kb[kb]} 条零信息量符号片段（无字母/数字/汉字、embedding 拒收），并重建 BM25"
            v = bump_version(db, kb, action="reindex", detail=detail, operator_id=None)
            print(f"kb={kb} BM25 重建 {n} 条，version -> {v}")

        left = db.execute(
            text("SELECT COUNT(1) FROM document_chunks WHERE vector_point_id IS NULL")
        ).scalar()
        print(f"已删除 {sum(count_by_kb.values())} 条；剩余缺向量 chunk：{left}")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
