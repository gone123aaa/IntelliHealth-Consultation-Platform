"""离线摄入：PDF → 切分 → BGE-M3 → Milvus + BM25。

职责：
- 扫描语料、逐篇抽取与切块。
- 批量向量化并写入 Milvus，最后重建 BM25 索引。
- 输出统计报告并写入 manifest，便于追踪构建时间与规模。

主要定义：
- 数据类：IngestReport。
- 函数：_manifest_path / ingest。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from contexts.medical_qa.domain.model import DocumentChunk
from contexts.medical_qa.domain.rag.chunker import ChunkingConfig, build_chunks
from contexts.medical_qa.domain.rag.cleaning import clean_document
from contexts.medical_qa.infrastructure.bm25_index import Bm25Index
from contexts.medical_qa.infrastructure.config import Settings
from contexts.medical_qa.infrastructure.embeddings import BgeM3Embedder
from contexts.medical_qa.infrastructure.milvus_store import MilvusVectorStore
from contexts.medical_qa.infrastructure.pdf_loader import list_pdfs, load_pdf_blocks, pdf_title

logger = logging.getLogger(__name__)


@dataclass
class IngestReport:
    """一次摄入的统计结果。

    Attributes:
        files: 成功处理的文件数。
        pages: 抽取到的页数。
        chunks: 生成的文本块数。
        milvus_rows: 写入 Milvus 的向量数。
        bm25_rows: 写入 BM25 索引的文档数。
        elapsed_s: 总耗时（秒）。
        skipped: 因无文本被跳过的文件名。
        dropped_pages: 被判为抽取失败而丢掉的页数。
        dropped_lines: 被当成页眉页脚删掉的行数。
        dropped_ref_blocks: 被当成参考文献删掉的块数。
        merged_hyphens: 合并掉的断行连字符数量。
    """

    files: int = 0
    pages: int = 0
    chunks: int = 0
    milvus_rows: int = 0
    bm25_rows: int = 0
    elapsed_s: float = 0.0
    skipped: list[str] = field(default_factory=list)
    dropped_pages: int = 0
    dropped_lines: int = 0
    dropped_ref_blocks: int = 0
    merged_hyphens: int = 0

    def as_dict(self) -> dict:
        """转换为可序列化字典。

        Returns:
            dataclass 字段字典。
        """
        return asdict(self)


def _manifest_path(settings: Settings) -> Path:
    """返回摄入 manifest 的路径。

    Args:
        settings: 运行配置。

    Returns:
        var/ingest_manifest.json 的绝对路径。
    """
    return settings.resolve("var/ingest_manifest.json")


def ingest(
    settings: Settings,
    *,
    pdf_paths: Sequence[Path] | None = None,
    reset: bool = False,
    embedder: BgeM3Embedder | None = None,
    store: MilvusVectorStore | None = None,
    bm25: Bm25Index | None = None,
    batch_size: int = 32,
    progress: Callable[[str], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> IngestReport:
    """执行一次完整摄入。

    Args:
        settings: 运行配置。
        pdf_paths: 指定待处理文件；None 表示扫描 data_dir。
        reset: 是否先清空向量集合。
        embedder: 可注入的向量化器（测试用）。
        store: 可注入的向量库（测试用）。
        bm25: 可注入的 BM25 索引（测试用）。
        batch_size: 向量化批大小。
        progress: 阶段文本回调，默认写日志。
        on_progress: 向量化进度回调，每批结束后收到 (已处理块数, 总块数)。

    Returns:
        摄入统计报告；无文件或无有效文本时返回空报告。
    """
    started = time.perf_counter()
    say = progress or (lambda message: logger.info("%s", message))
    report = IngestReport()

    pdfs = list(pdf_paths) if pdf_paths is not None else list_pdfs(settings.data_path)
    if not pdfs:
        say("没有找到待处理的 PDF")
        return report

    config = ChunkingConfig(size=settings.chunk_size, overlap=settings.chunk_overlap)
    all_chunks: list[DocumentChunk] = []
    for index, pdf in enumerate(pdfs, start=1):
        pages = load_pdf_blocks(pdf)
        if not pages:
            report.skipped.append(pdf.name)
            say(f"[{index}/{len(pdfs)}] 跳过（无文本）：{pdf.name}")
            continue
        # 入库前清理：丢乱码页、剔页眉页脚、切参考文献、合并断行
        cleaned, stats = clean_document(pages)
        report.dropped_pages += len(stats.dropped_pages)
        report.dropped_lines += stats.dropped_lines
        report.dropped_ref_blocks += stats.dropped_ref_blocks
        report.merged_hyphens += stats.merged_hyphens
        if not cleaned:
            report.skipped.append(pdf.name)
            say(f"[{index}/{len(pdfs)}] 跳过（清理后无文本）：{pdf.name}")
            continue
        chunks = build_chunks(cleaned, source=pdf.name, title=pdf_title(pdf), config=config)
        all_chunks.extend(chunks)
        report.files += 1
        report.pages += len(pages)
        say(
            f"[{index}/{len(pdfs)}] {pdf.name}: {len(pages)} 页 → 剔行 {stats.dropped_lines}、"
            f"乱码页 {len(stats.dropped_pages)}、参考文献块 {stats.dropped_ref_blocks}、"
            f"断行 {stats.merged_hyphens}，{len(chunks)} 块"
        )

    if not all_chunks:
        say("没有抽取到有效文本")
        return report

    embedder = embedder or BgeM3Embedder(settings)
    store = store or MilvusVectorStore(settings)
    if reset:
        say("重置向量集合 …")
        store.reset()

    say(f"开始向量化，共 {len(all_chunks)} 块（batch={batch_size}）…")
    # 分批编码 + 写入，避免一次性占用过多内存
    for offset in range(0, len(all_chunks), batch_size):
        batch = all_chunks[offset : offset + batch_size]
        vectors = embedder.embed_documents([c.text for c in batch])
        report.milvus_rows += store.upsert(batch, vectors)
        done = min(offset + batch_size, len(all_chunks))
        # 状态接口按批轮询，不能等全部结束才更新
        if on_progress is not None:
            on_progress(done, len(all_chunks))
        if offset % (batch_size * 10) == 0:
            say(f"  已处理 {done}/{len(all_chunks)}")

    report.chunks = len(all_chunks)
    say("构建 BM25 索引 …")
    bm25 = bm25 or Bm25Index(settings.bm25_path)
    report.bm25_rows = bm25.build(all_chunks)

    report.elapsed_s = round(time.perf_counter() - started, 1)
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "embedding_model": str(settings.embedding_path),
        "embedding_dim": settings.embedding_dim,
        "collection": settings.milvus_collection,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "files": [p.name for p in pdfs],
        "report": report.as_dict(),
    }
    manifest_path = _manifest_path(settings)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    say(f"完成：{report.chunks} 块 / {report.milvus_rows} 向量，用时 {report.elapsed_s}s")
    return report
