"""文本切分：按句子聚合，保留重叠，附带页码与来源，便于回答引用。

职责：
- 把单页文本切成大小受控、语义尽量完整的块。
- 为每个块生成稳定 ID 与来源/页码元数据，供向量库与 BM25 索引共同使用。

主要定义：
- 数据类：ChunkingConfig。
- 函数：_sentences（分句）、split_text（切块）、build_chunks（整篇文档切块）。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from contexts.medical_qa.domain.model import DocumentChunk

_SENTENCE = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]?")
_WS = re.compile(r"[ \t\u3000]+")


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """切块参数。

    Attributes:
        size: 单块目标字符数上限。
        overlap: 相邻块之间保留的重叠字符数。
        min_chars: 低于该长度的碎片会被丢弃。
    """

    size: int = 500
    overlap: int = 80
    min_chars: int = 80


def _sentences(text: str) -> list[str]:
    """把文本拆成句子列表。

    先按行切分，再按中文/英文句末标点切句；空句会被丢弃。

    Args:
        text: 原始页面文本。

    Returns:
        句子列表；文本为空时返回空列表。
    """
    cleaned = _WS.sub(" ", text.replace("\r", "\n"))
    parts: list[str] = []
    for line in cleaned.split("\n"):
        line = line.strip()
        if not line:
            continue
        parts.extend(match.group(0).strip() for match in _SENTENCE.finditer(line) if match.group(0).strip())
    return parts


def _tail(chunk: str, overlap: int) -> str:
    """取块尾的完整句子作为下一块的重叠部分。

    以前直接 `chunk[-overlap:]`，按字符硬切，块首常从词中间开始
    （实测出现 `As 以1 次/d…`，原文是 `GLP-1RAs` 被切断）。这里只收完整句子，
    一句都放不下时宁可不重叠——「少一点上下文」比「半截单词」轻。

    Args:
        chunk: 刚落下的块。
        overlap: 期望的重叠字符数上限。

    Returns:
        以句子边界开始的重叠文本；放不下时为空串。
    """
    if overlap <= 0:
        return ""
    picked: list[str] = []
    length = 0
    for sentence in reversed(_sentences(chunk)):
        if length + len(sentence) > overlap:
            break
        picked.insert(0, sentence)
        length += len(sentence)
    return "".join(picked)


def split_text(text: str, config: ChunkingConfig | None = None) -> list[str]:
    """按句子聚合把文本切成块。

    Args:
        text: 原始文本（通常是一页 PDF 的内容）。
        config: 切块参数，None 时使用默认值。

    Returns:
        文本块列表；全部小于 min_chars 时返回空列表。
    """
    config = config or ChunkingConfig()
    sentences = _sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    buffer: list[str] = []
    length = 0

    for sentence in sentences:
        # 超过目标长度且有内容时落块，并把上一块尾部作为下一块的重叠
        if length + len(sentence) > config.size and buffer:
            chunk = "".join(buffer).strip()
            chunks.append(chunk)
            # 重叠：只取上一块的完整尾句，保证下一块不从词中间开始
            tail = _tail(chunk, config.overlap)
            buffer = [tail] if tail else []
            length = len(tail)
        buffer.append(sentence)
        length += len(sentence)

    if buffer:
        chunks.append("".join(buffer).strip())

    return [c for c in chunks if len(c) >= config.min_chars]


def build_chunks(
    pages: Iterable[tuple[int, str]],
    source: str,
    title: str = "",
    config: ChunkingConfig | None = None,
) -> list[DocumentChunk]:
    """把整篇文档的逐页文本切成带元数据的块。

    Args:
        pages: (页码, 页面文本) 迭代器，页码从 1 开始。
        source: 来源文件名，参与生成稳定 ID。
        title: 文档标题。
        config: 切块参数。

    Returns:
        文本块列表，ID 形如 ``sha1(source)[:8]-页码-序号``。
    """
    config = config or ChunkingConfig()
    digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:8]
    chunks: list[DocumentChunk] = []
    for page_no, text in pages:
        for index, piece in enumerate(split_text(text, config)):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{digest}-{page_no:03d}-{index:03d}",
                    text=piece,
                    source=source,
                    page=page_no,
                    title=title,
                )
            )
    return chunks
