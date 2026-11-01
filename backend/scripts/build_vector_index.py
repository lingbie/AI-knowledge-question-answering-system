"""向量建库脚本（Day 12）

读取 document_chunks -> Embedding 批量编码 -> 写入 Qdrant -> 回填 vector_point_id。

用法（backend 目录下）：
    .\\venv\\Scripts\\python.exe -m scripts.build_vector_index --kb-id 1
    .\\venv\\Scripts\\python.exe -m scripts.build_vector_index --document-id 5
    .\\venv\\Scripts\\python.exe -m scripts.build_vector_index --all
    追加 --reindex 表示先删除旧向量再重建
"""
from __future__ import annotations

import argparse

from app.core.database import SessionLocal
from app.models import KnowledgeBase
from app.services.retrieval.index_builder import index_document_chunks, index_kb


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 Qdrant 向量索引")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--kb-id", type=int, help="对指定知识库建库")
    group.add_argument("--document-id", type=int, help="对指定文档建库")
    group.add_argument("--all", action="store_true", help="对全部知识库建库")
    parser.add_argument("--reindex", action="store_true", help="先删除旧向量再重建")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        if args.document_id is not None:
            n = index_document_chunks(db, args.document_id, reindex=args.reindex)
            print(f"[document_id={args.document_id}] 写入向量 {n} 条")
        elif args.kb_id is not None:
            n = index_kb(db, args.kb_id, reindex=args.reindex)
            print(f"[kb_id={args.kb_id}] 写入向量 {n} 条")
        else:  # --all
            kbs = db.query(KnowledgeBase).all()
            if not kbs:
                print("当前没有任何知识库，无需建库")
                return
            total = 0
            for kb in kbs:
                n = index_kb(db, kb.id, reindex=args.reindex)
                print(f"[kb_id={kb.id} name={kb.name}] 写入向量 {n} 条")
                total += n
            print(f"全部完成，累计写入向量 {total} 条")
    finally:
        db.close()


if __name__ == "__main__":
    main()
