# -*- coding: utf-8 -*-
"""v0.4 新增条目自检：抽 10 条走真实混合检索链路，验证 gold 可命中（Hit@10）"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
DS_PATH = os.path.join(ROOT, 'data', 'eval', 'eval_dataset.json')

def main():
    with open(DS_PATH, encoding='utf-8') as f:
        ds = json.load(f)
    new_items = [it for it in ds['items'] if it['id'] >= 'qa-051' and it['category'] != '无答案']
    sample = []
    seen_cat = set()
    for it in new_items:  # 每类抽前 3 条
        if sum(1 for s in sample if s['category'] == it['category']) < 3 and len(sample) < 10:
            sample.append(it)
    from app.services.retrieval.hybrid_search import hybrid_search
    ok = miss = 0
    for it in sample:
        rrf = hybrid_search(it['query'], it['kb_id'], top_m=15, bm25_top_k=20, dense_top_k=20)
        got = {getattr(c, 'chunk_id', None) or c.get('chunk_id') for c in rrf}
        hit = got & set(it['gold_chunk_ids'])
        status = 'HIT' if hit else 'MISS'
        if hit: ok += 1
        else: miss += 1
        print(f"{it['id']} {it['category']} kb={it['kb_id']} {status} hit={sorted(hit)[:3]} of {len(it['gold_chunk_ids'])} golds | {it['query'][:26]}")
    print(f'-- self-check: {ok} hit / {miss} miss (of {len(sample)})')

if __name__ == '__main__':
    main()
