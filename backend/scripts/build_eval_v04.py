# -*- coding: utf-8 -*-
"""生成 eval_dataset.json v0.4：旧 50 条 + 新 50 条候选 → 100 条
新条目 id 从 qa-051 起；无答案类 kb_id=None、gold_chunk_ids=[]（与旧口径一致）
"""
import json
import shutil
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_candidates_v04 import CANDIDATES

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
DS_PATH = os.path.join(ROOT, 'data', 'eval', 'eval_dataset.json')
BAK_PATH = os.path.join(ROOT, 'data', 'eval', 'eval_dataset.v03.backup.json')

def main():
    with open(DS_PATH, encoding='utf-8') as f:
        ds = json.load(f)
    old_items = ds['items']
    old_queries = {it['query'].strip() for it in old_items}
    old_ids = {it['id'] for it in old_items}

    # 旧条目 difficulty 取值口径
    diff_by_cat = {}
    for it in old_items:
        diff_by_cat.setdefault(it['category'], set()).add(it.get('difficulty'))
    print('difficulty 口径:', {k: sorted(v) for k, v in diff_by_cat.items()})

    # 重新锚定（与 verify 脚本同逻辑），收集 gold ids
    from app.core.database import SessionLocal
    from app.models.knowledge import Document, DocumentChunk
    from sqlalchemy import or_
    db = SessionLocal()

    new_items = []
    seq = 51
    problems = []
    for c in CANDIDATES:
        if c['cat'] == '无答案':
            item = dict(id=f'qa-{seq:03d}', category=c['cat'], kb_id=None,
                        query=c['q'], gold_answer='', gold_chunk_ids=[], difficulty='easy')
            new_items.append(item); seq += 1
            continue
        if c['q'].strip() in old_queries:
            problems.append(f"query 与旧题重复: {c['q']}")
        conds = [DocumentChunk.section_title.like('%%%s%%' % a[0]) for a in c['anchors']]
        rows = (db.query(DocumentChunk.id, DocumentChunk.section_title, DocumentChunk.content)
                  .join(Document, Document.id == DocumentChunk.document_id)
                  .filter(Document.kb_id == c['kb'], DocumentChunk.chunk_type == 'child', or_(*conds))
                  .limit(40).all())
        gold_ids = []
        for a in c['anchors']:
            g = [r for r in rows if a[1] is None or a[1] in (r[2] or '')]
            if not g:
                problems.append(f"{c['q'][:20]} 概念 '{a[0]}' 无锚定")
                continue
            for r in g[:4]:  # 每概念最多取 4 条
                if r[0] not in gold_ids:
                    gold_ids.append(r[0])
        if len(gold_ids) < 1:
            problems.append(f"{c['q'][:20]} gold 为空")
            continue
        diff = 'medium' if len(gold_ids) >= 2 else 'easy'
        if c['cat'] == '跨Chunk':
            diff = 'hard' if len(gold_ids) >= 3 else 'medium'
        new_items.append(dict(id=f'qa-{seq:03d}', category=c['cat'], kb_id=c['kb'],
                              query=c['q'], gold_answer=c['ans'],
                              gold_chunk_ids=gold_ids, difficulty=diff))
        seq += 1
    db.close()

    if problems:
        print('!! 存在问题，中止写入:')
        for p in problems:
            print('  -', p)
        sys.exit(1)

    assert not (old_ids & {it['id'] for it in new_items}), 'id 冲突'
    all_q = [it['query'].strip() for it in old_items + new_items]
    assert len(all_q) == len(set(all_q)), 'query 重复'

    # 备份旧版
    shutil.copy(DS_PATH, BAK_PATH)
    ds['items'] = old_items + new_items
    ds['meta']['version'] = '0.4.0-eval-expansion'
    ds['meta']['total_target'] = 100
    ds['meta']['completed'] = 100
    ds['meta']['created_at'] = '2026-11-29'
    ds['meta']['note'] = ('v0.4 扩充至 100 条（2026-11-29）：新增 50 条（五类各 10），'
                          '覆盖 12 本教材未使用章节，gold 经章节标题+内容关键词双校验锚定到数据库 child chunk；'
                          '无答案类扩至 20 条且均与教材领域无关。旧 50 条原样保留（v0.3 见 eval_dataset.v03.backup.json）。')
    with open(DS_PATH, 'w', encoding='utf-8') as f:
        json.dump(ds, f, ensure_ascii=False, indent=2)
    print(f"OK v0.4 写入 {len(ds['items'])} 条")
    from collections import Counter
    print('类别分布:', Counter(it['category'] for it in ds['items']))
    print('新条目 gold 数分布:', Counter(len(it['gold_chunk_ids']) for it in new_items))

if __name__ == '__main__':
    main()
