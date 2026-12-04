from __future__ import annotations

import pytest

from contexts.medical_qa.domain.rag.chunker import ChunkingConfig, build_chunks, split_text

TEXT = (
    "高血压是以体循环动脉压增高为主要表现的临床综合征。"
    "长期高血压是多种心血管疾病的重要危险因素。"
    "日常预防应控制食盐摄入，每日不超过五克。"
    "同时要保持规律运动，控制体重，限制饮酒。"
    "定期监测血压有助于早期发现异常。"
)


def test_split_respects_size():
    chunks = split_text(TEXT, ChunkingConfig(size=40, overlap=10, min_chars=10))
    assert len(chunks) > 1
    assert all(len(c) <= 60 for c in chunks)


def test_split_keeps_all_sentences():
    chunks = split_text(TEXT, ChunkingConfig(size=60, overlap=20, min_chars=10))
    joined = "".join(chunks)
    for sentence in TEXT.split("。"):
        if sentence:
            assert sentence[:6] in joined


def test_split_empty_text():
    assert split_text("") == []
    assert split_text("   \n\n " ) == []


def test_overlap_starts_on_sentence_boundary():
    # 重叠只取完整尾句：放得下就整句带过来，放不下就宁可不重叠，
    # 绝不能从句中（尤其单词中间）开始——实测旧实现产出过 `As 以1 次/d…`
    chunks = split_text(TEXT, ChunkingConfig(size=45, overlap=40, min_chars=5))
    assert len(chunks) >= 2
    for chunk in chunks[1:]:
        assert chunk[0] not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    # 能重叠时，重叠部分必须是上一块的完整后缀
    chunks = split_text(TEXT, ChunkingConfig(size=45, overlap=20, min_chars=5))
    head = chunks[1]
    overlap = next((head[:n] for n in range(len(head), 0, -1) if head[:n] in chunks[0]), "")
    assert overlap == "" or chunks[0].endswith(overlap)


def test_build_chunks_metadata_and_ids():
    chunks = build_chunks(
        [(1, TEXT), (2, TEXT)], source="doc.pdf", title="文档", config=ChunkingConfig(size=60, min_chars=10)
    )
    assert chunks
    assert {c.page for c in chunks} == {1, 2}
    assert all(c.source == "doc.pdf" and c.title == "文档" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_small_fragments_are_dropped():
    chunks = build_chunks(
        [(1, "短句。"), (2, TEXT)], source="s.pdf", config=ChunkingConfig(size=60, min_chars=40)
    )
    assert all(len(c.text) >= 40 for c in chunks)
    assert all("短句" not in c.text for c in chunks)
