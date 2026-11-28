"""Chunk 切分器（Day 9；加分项 P0-1 父子双层）

单层策略（对应实施计划 Day 9，现作为 Parent 层的构建方式保留）：
- 优先按标题/段落边界切分：遇到标题强制断块（标题不跨话题做重叠），
  其余按 token 预算贪心聚合相邻块
- token 一律用 app.utils.tokens.estimate_tokens 估算（与 Embedding 发送同一口径），
  保证 chunk 不会超模型上限，不需要在发送前被截断
- fallback 固定长度：单个块超过 chunk_size 时，按句子边界拆分为 <= chunk_size 的片段
  （句子仍超长则按字符硬切）
- 相邻 Chunk 保留 overlap 个 token 的重叠（在贪心聚合处统一处理，避免重复重叠）
- 每个 Chunk 保留元数据 {chunk_no, page_no, section_title, document_id, kb_id}
- 计算 chunk_hash（内容 SHA256）

父子双层结构（加分项 P0-1）：
- Parent（默认 768 token，无重叠）：大粒度块，用于答案生成上下文，不建向量/BM25
- Child（默认 256 token，按句子边界拆分）：小粒度块，检索匹配的最小单元，
  仅 Child 建向量与 BM25 索引；命中 Child 后经 parent_chunk_id 回查 Parent 组装上下文
- Child 继承 Parent 的页码/章节元数据；chunk_no 全文档连续编号（Parent 在前、Child 接续）

另提供 run_chunking：解析 -> 清洗 -> 双层切分 -> 写入 document_chunks -> 更新文档状态。
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import settings
from app.models import Document, DocumentChunk
from app.services.ingestion.cleaner import clean_blocks
from app.services.ingestion.md_parser import parse_md
from app.services.ingestion.pdf_parser import ParsedBlock, parse_pdf
from app.services.ingestion.storage import resolve_path
from app.services.ingestion.text_utils import join_cjk_aware
from app.services.ingestion.txt_parser import parse_txt
from app.utils.tokens import estimate_tokens

logger = logging.getLogger(__name__)

# 句子切分：在中英文句末标点/分号/换行之后断开（保留标点）
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？；!?;\n])")


@dataclass
class Chunk:
    """切分后的 Chunk（内存结构，落库前）

    - chunk_type：parent（答案上下文块）/ child（检索匹配块），单层时代默认 child
    - parent_chunk_no：仅 Child 有值，指向同批次 Parent 的 chunk_no（落库时映射为 parent_chunk_id）
    """

    chunk_no: int
    content: str
    page_no: int | None
    section_title: str | None
    document_id: int
    kb_id: int
    chunk_hash: str
    chunk_type: str = "child"
    parent_chunk_no: int | None = None

    def to_orm(self) -> DocumentChunk:
        return DocumentChunk(
            document_id=self.document_id,
            chunk_no=self.chunk_no,
            content=self.content,
            page_no=self.page_no,
            section_title=self.section_title,
            chunk_type=self.chunk_type,
            chunk_hash=self.chunk_hash,
        )


def _split_sentences(text: str) -> list[str]:
    """按句末标点切分，保留标点，过滤空白片段。"""
    parts = _SENT_SPLIT_RE.split(text)
    return [p for p in parts if p.strip()]


def _hard_split(text: str, chunk_size: int) -> list[str]:
    """按字符硬切，使每片 token 数 <= chunk_size（用于超长单句）。"""
    pieces: list[str] = []
    cur = ""
    cur_tokens = 0
    for ch in text:
        ct = estimate_tokens(ch)
        if cur and cur_tokens + ct > chunk_size:
            pieces.append(cur)
            cur = ""
            cur_tokens = 0
        cur += ch
        cur_tokens += ct
    if cur:
        pieces.append(cur)
    return pieces


def _split_oversized(text: str, chunk_size: int) -> list[str]:
    """把超长文本按句子边界拆成 <= chunk_size 的片段（不含重叠）。"""
    sentences = _split_sentences(text)
    if not sentences:
        return _hard_split(text, chunk_size)

    pieces: list[str] = []
    cur: list[str] = []
    cur_tokens = 0
    for sent in sentences:
        st = estimate_tokens(sent)
        if st > chunk_size:
            # 当前累积先落地，再对超长句硬切
            if cur:
                pieces.append("".join(cur))
                cur, cur_tokens = [], 0
            pieces.extend(_hard_split(sent, chunk_size))
            continue
        if cur and cur_tokens + st > chunk_size:
            pieces.append("".join(cur))
            cur, cur_tokens = [], 0
        cur.append(sent)
        cur_tokens += st
    if cur:
        pieces.append("".join(cur))
    return pieces


def _take_tail(text: str, max_tokens: int) -> str:
    """取文本末尾不超过 max_tokens 的部分，优先在句子边界断开（用于重叠）。"""
    if max_tokens <= 0 or not text:
        return ""
    sentences = _split_sentences(text)
    if not sentences:
        return _char_tail(text, max_tokens)
    tail: list[str] = []
    tail_tokens = 0
    for sent in reversed(sentences):
        st = estimate_tokens(sent)
        if tail_tokens + st > max_tokens:
            break
        tail.insert(0, sent)
        tail_tokens += st
    if not tail:
        return _char_tail(text, max_tokens)
    return "".join(tail)


def _char_tail(text: str, max_tokens: int) -> str:
    """按字符取末尾 <= max_tokens 的片段。"""
    result = ""
    tokens = 0
    for ch in reversed(text):
        ct = estimate_tokens(ch)
        if tokens + ct > max_tokens:
            break
        result = ch + result
        tokens += ct
    return result


def _expand_units(blocks: list[ParsedBlock], chunk_size: int, overlap: int) -> list[tuple]:
    """把块展开为切分单元 (text, page_no, section_title, is_heading)。

    非标题块若超过 piece_budget(= chunk_size - overlap)，先按句子拆成多个片段；
    这保证每个原子单元 <= chunk_size - overlap，与重叠前缀相加后总长 <= chunk_size。
    """
    piece_budget = max(1, chunk_size - overlap)
    units: list[tuple] = []
    for b in blocks:
        text = (b.text or "").strip()
        if not text:
            continue
        page_no = b.page_no
        section = b.metadata.get("section_title")
        is_heading = b.metadata.get("type") == "heading"
        if not is_heading and estimate_tokens(text) > piece_budget:
            for piece in _split_oversized(text, piece_budget):
                if piece.strip():
                    units.append((piece, page_no, section, False))
        else:
            units.append((text, page_no, section, is_heading))
    return units


def _make_chunk(chunk_no: int, content: str, page_no, section, document_id: int, kb_id: int) -> Chunk:
    return Chunk(
        chunk_no=chunk_no,
        content=content,
        page_no=page_no,
        section_title=section,
        document_id=document_id,
        kb_id=kb_id,
        chunk_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
    )


def chunk_blocks(
    blocks: list[ParsedBlock],
    document_id: int,
    kb_id: int,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[Chunk]:
    """将清洗后的块切分为 Chunk 列表。

    Args:
        blocks: 解析+清洗后的 ParsedBlock 列表（按阅读顺序）
        document_id / kb_id: 归属标识，写入每个 Chunk 元数据
        chunk_size: 单块目标 token 数，默认取 settings.CHUNK_SIZE
        overlap: 相邻块重叠 token 数，默认取 settings.CHUNK_OVERLAP
    """
    chunk_size = settings.CHUNK_SIZE if chunk_size is None else chunk_size
    overlap = settings.CHUNK_OVERLAP if overlap is None else overlap
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须为正数")
    overlap = max(0, min(overlap, chunk_size - 1))  # 重叠必须小于窗口

    units = _expand_units(blocks, chunk_size, overlap)
    chunks: list[Chunk] = []
    buffer: list[tuple] = []          # (text, page_no, section)
    buf_tokens = 0
    prev_tail = ""                    # 上一块的重叠尾巴
    prev_tail_tokens = 0

    def emit(carry: bool) -> None:
        """把当前 buffer 落为一个 Chunk；carry=True 时保留重叠尾巴。"""
        nonlocal buffer, buf_tokens, prev_tail, prev_tail_tokens
        if not buffer:
            return
        body = "\n".join(t for (t, _, _) in buffer)
        content = join_cjk_aware(prev_tail, body, sep="\n") if prev_tail else body
        page_no = buffer[0][1]
        section = buffer[0][2]
        chunks.append(_make_chunk(len(chunks), content, page_no, section, document_id, kb_id))
        if carry and overlap > 0:
            prev_tail = _take_tail(body, overlap)
            prev_tail_tokens = estimate_tokens(prev_tail)
        else:
            prev_tail = ""
            prev_tail_tokens = 0
        buffer = []
        buf_tokens = 0

    for text, page_no, section, is_heading in units:
        # 标题强制断块，且不跨话题保留重叠
        if is_heading and buffer:
            emit(carry=False)
        t = estimate_tokens(text)
        budget = chunk_size - prev_tail_tokens
        if buffer and buf_tokens + t > budget:
            emit(carry=True)
            budget = chunk_size - prev_tail_tokens
        buffer.append((text, page_no, section))
        buf_tokens += t
    emit(carry=False)

    logger.info("document_id=%s 切分得到 %d 个 chunk", document_id, len(chunks))
    return chunks


def save_chunks(db: Session, document_id: int, chunks: list[Chunk]) -> int:
    """写入 document_chunks 表（幂等：先删除该文档旧 chunk 再插入）。返回写入数量。"""
    db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).delete(
        synchronize_session=False
    )
    for c in chunks:
        db.add(c.to_orm())
    db.commit()
    return len(chunks)


def chunk_blocks_two_layer(
    blocks: list[ParsedBlock],
    document_id: int,
    kb_id: int,
    parent_size: int | None = None,
    child_size: int | None = None,
) -> tuple[list[Chunk], list[Chunk]]:
    """父子双层切分（加分项 P0-1）：返回 (parents, children)。

    - Parent 层：复用 chunk_blocks（PARENT_CHUNK_SIZE，无重叠——Parent 间重叠会使
      相邻 Parent 的 Child 内容重复，故关闭）
    - Child 层：对每个 Parent 正文按句子边界拆到 <= CHILD_CHUNK_SIZE（复用
      _split_oversized，超长句硬切兜底），继承 Parent 的页码/章节元数据
    - Child 无重叠：Parent 已提供完整上下文，Child 只需负责小粒度匹配
    - chunk_no 全文档连续：Parent 0..P-1，Child 接续 P..P+C-1（同一事务内唯一）
    """
    parent_size = settings.PARENT_CHUNK_SIZE if parent_size is None else parent_size
    child_size = settings.CHILD_CHUNK_SIZE if child_size is None else child_size
    if parent_size <= 0 or child_size <= 0:
        raise ValueError("parent_size / child_size 必须为正数")
    if child_size >= parent_size:
        raise ValueError("child_size 必须小于 parent_size（双层结构前提）")

    parents = chunk_blocks(blocks, document_id, kb_id, chunk_size=parent_size, overlap=0)
    for p in parents:
        p.chunk_type = "parent"

    children: list[Chunk] = []
    for p in parents:
        for piece in _split_oversized(p.content, child_size):
            if not piece.strip():
                continue
            children.append(
                Chunk(
                    chunk_no=0,  # 占位，最后统一重编号
                    content=piece,
                    page_no=p.page_no,
                    section_title=p.section_title,
                    document_id=document_id,
                    kb_id=kb_id,
                    chunk_hash=hashlib.sha256(piece.encode("utf-8")).hexdigest(),
                    chunk_type="child",
                    parent_chunk_no=p.chunk_no,
                )
            )
    for i, c in enumerate(children):
        c.chunk_no = len(parents) + i

    logger.info(
        "document_id=%s 双层切分得到 %d 个 parent / %d 个 child",
        document_id, len(parents), len(children),
    )
    return parents, children


def save_chunks_two_layer(
    db: Session, document_id: int, parents: list[Chunk], children: list[Chunk]
) -> tuple[int, int]:
    """双层写入 document_chunks（幂等：先删该文档旧 chunk 再插入）。

    顺序：删旧 -> 插 Parent -> flush 拿自增 id -> 按 parent_chunk_no 回填 Child 的
    parent_chunk_id -> 插 Child -> 提交。返回 (parent 数, child 数)。
    """
    db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).delete(
        synchronize_session=False
    )
    parent_orms: list[DocumentChunk] = []
    for p in parents:
        orm = p.to_orm()
        orm.chunk_type = "parent"
        db.add(orm)
        parent_orms.append(orm)
    db.flush()  # 拿 parent 自增 id（children FK 依赖）

    by_no = {p.chunk_no: orm for p, orm in zip(parents, parent_orms)}
    for c in children:
        orm = c.to_orm()
        parent_orm = by_no.get(c.parent_chunk_no)
        if parent_orm is None:
            raise ValueError(f"child 无法定位 parent：chunk_no={c.chunk_no} parent_chunk_no={c.parent_chunk_no}")
        orm.parent_chunk_id = parent_orm.id
        db.add(orm)
    db.commit()
    return len(parents), len(children)


def _parse_by_type(file_type: str, path: Path) -> list[ParsedBlock]:
    ft = (file_type or "").lower()
    if ft == "pdf":
        return parse_pdf(path)
    if ft == "txt":
        return parse_txt(path)
    if ft == "md":
        # OCR 产物（带 <!-- PAGE:n --> 标记）走这里，页码与标题层级都能还原
        return parse_md(path)
    raise ValueError(f"不支持的文件类型：{file_type}")


def run_chunking(db: Session, document: Document) -> list[Chunk]:
    """对单个文档执行：解析 -> 清洗 -> 双层切分 -> 写库 -> 更新状态。

    切分为父子双层（P0-1）：Parent 供答案上下文、Child 供检索匹配；
    返回 parents + children 的扁平列表（chunk_no 全文档连续），成功置 status=completed，
    异常置 status=failed 并抛出。
    """
    abs_path = resolve_path(document.path)
    try:
        document.status = "processing"
        db.commit()

        blocks = _parse_by_type(document.file_type, abs_path)
        blocks = clean_blocks(blocks)
        parents, children = chunk_blocks_two_layer(blocks, document.id, document.kb_id)
        save_chunks_two_layer(db, document.id, parents, children)

        document.status = "completed"
        db.commit()
        return parents + children
    except Exception as exc:  # noqa: BLE001
        logger.exception("文档切分失败 document_id=%s: %s", document.id, exc)
        document.status = "failed"
        db.commit()
        raise
