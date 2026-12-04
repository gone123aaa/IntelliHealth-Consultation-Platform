"""生成 rag 模式的人工抽检表。

每题跑一次真实问答，把「问题 / 答案全文 / 第一条依据的原文摘要 / 判定勾选」排成表，
人工只需在四档里打勾并标出「引了不相关的块」。

用法::

    $env:PYTHONIOENCODING='utf-8'
    D:\\anaconda\\envs\\ai0923\\python.exe -m scripts.spot_check
    D:\\anaconda\\envs\\ai0923\\python.exe -m scripts.spot_check --set data/eval/rag_spot.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contexts.medical_qa.domain.rag.retriever import HybridRetriever  # noqa: E402
from contexts.medical_qa.infrastructure.bm25_index import Bm25Index  # noqa: E402
from contexts.medical_qa.infrastructure.config import get_settings  # noqa: E402
from contexts.medical_qa.infrastructure.embeddings import BgeM3Embedder  # noqa: E402
from contexts.medical_qa.infrastructure.milvus_store import MilvusVectorStore  # noqa: E402
from contexts.medical_qa.interfaces.container import build_container  # noqa: E402

DEFAULT_SET = ROOT / "data" / "eval" / "rag_spot.json"
OUT = ROOT / "var" / "spot_check.md"


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 rag 人工抽检表")
    parser.add_argument("--set", default=str(DEFAULT_SET), help="题目 JSON")
    parser.add_argument("--out", default=str(OUT), help="输出 markdown")
    args = parser.parse_args()

    payload = json.loads(Path(args.set).read_text(encoding="utf-8"))
    items = payload["items"]

    settings = get_settings()
    container = build_container()
    qa = container.qa
    if qa is None:
        print("QAService 未装配")
        return 1
    # 单独建一个检索器：只想拿「依据原文」，不想改问答链路
    retriever = HybridRetriever(
        BgeM3Embedder(settings),
        MilvusVectorStore(settings),
        Bm25Index(settings.bm25_path),
        min_score=settings.retrieval_min_score,
    )

    lines = [
        "# rag 模式人工抽检表",
        "",
        "> 每题都是 `mode=rag` 的真实回答。「依据[1]」是相似度最高那一块的原文开头。",
        "> 判定四档：**答到点上 / 答了一半 / 没答到 / 编造**；另标**误引**（引了 [n] 但那块与问题无关）。",
        "",
    ]
    for index, item in enumerate(items, start=1):
        question = item["question"]
        answer = qa.answer(question, mode="rag")
        hits = retriever.search(question, top_k=1)
        snippet = hits[0].chunk.text.strip().replace("\n", " ")[:120] if hits else "（无召回）"
        source = f"{hits[0].chunk.title or hits[0].chunk.source}（第{hits[0].chunk.page}页）" if hits else "—"
        score = f"{hits[0].dense_score:.3f}" if hits and hits[0].dense_score is not None else "—"

        lines += [
            f"## {item['id']}　{question}",
            "",
            f"- 分类：{item.get('category', '—')}　状态：{answer.status.value}　"
            f"耗时：{answer.elapsed_ms} ms　证据：[{len(answer.evidence)} 条]",
            f"- 依据[1]：{source}　相似度 {score}",
            f"  > {snippet}",
            "",
            "**答案**",
            "",
            answer.text.strip(),
            "",
            f"**判定**：☐ 答到点上　☐ 答了一半　☐ 没答到　☐ 编造　　**误引**：☐",
            "",
            "---",
            "",
        ]
        print(f"[{index}/{len(items)}] {item['id']} {question} → {answer.status.value}")

    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"\n已写入 {Path(args.out).relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
