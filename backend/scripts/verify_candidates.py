# -*- coding: utf-8 -*-
"""验证 eval_candidates_v04 中 40 条有答案候选题的 gold 锚定：打印命中 chunk 供人工核对"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_candidates_v04 import CANDIDATES
from app.core.database import SessionLocal
from app.models.knowledge import Document, DocumentChunk
from sqlalchemy import or_

def main():
    db = SessionLocal()
    ok = fail = 0
    for i, c in enumerate(CANDIDATES):
        if c['cat'] == '无答案':
            print('[%d] %s kb=None OK(无锚定)' % (i, c['cat']))
            continue
        conds = [DocumentChunk.section_title.like('%%%s%%' % a[0]) for a in c['anchors']]
        rows = (db.query(DocumentChunk.id, DocumentChunk.document_id,
                         DocumentChunk.page_no, DocumentChunk.section_title,
                         DocumentChunk.content)
                  .join(Document, Document.id == DocumentChunk.document_id)
                  .filter(Document.kb_id == c['kb'],
                          DocumentChunk.chunk_type == 'child',
                          or_(*conds)).limit(40).all())
        # 每个概念独立校验：内容必含该锚点自己的关键词
        groups = []
        for a in c['anchors']:
            g = [r for r in rows if a[1] is None or a[1] in (r[4] or '')]
            groups.append(g)
        rows = []
        for g in groups:
            rows.extend(g)
        covered = sum(1 for g in groups if g)
        if rows and covered == len(c['anchors']):
            ok += 1
            ids = ','.join(str(r[0]) for r in rows[:8])
            pages = ','.join(str(r[2]) for r in rows[:8])
            secs = ' // '.join(sorted({(r[3] or '')[:16] for r in rows[:6]}))
            print('[%d] %s kb=%d groups=%d/%d total=%d ids=[%s] pages=[%s] secs: %s'
                  % (i, c['cat'], c['kb'], covered, len(c['anchors']),
                     len(rows), ids, pages, secs))
        else:
            fail += 1
            print('[%d] %s kb=%d PARTIAL(%d/%d) q=%s'
                  % (i, c['cat'], c['kb'], covered, len(c['anchors']), c['q'][:32]))
    print('-- anchor ok=%d fail=%d' % (ok, fail))
    db.close()

if __name__ == '__main__':
    main()
