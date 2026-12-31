"""混合检索离线对照实验：dense / BM25 / RRF / 门控 RRF。

不修改线上检索逻辑，只是用同一份黄金集 v1.1 离线比较几种候选方案的
Recall@K / MRR / NDCG@10 与无答案题误召回率，结果写到 var/rag_eval/hybrid_ab.md。

用法（在 rag-eval 目录下，先停掉后端服务）：
    python -m experiments.hybrid_ab
"""

from __future__ import annotations

import sys
from pathlib import Path

RAG_EVAL_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
for p in (str(RAG_EVAL_DIR), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rag_eval.dataset import load_golden
from rag_eval.metrics import (
    macro_mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

KS = (1, 3, 5, 6, 10)
TOP_K = 10
RECALL_N = 20
RRF_K = 60
GOLDEN_PATH = PROJECT_ROOT / "data" / "eval" / "rag_recall_golden.json"
OUT_PATH = PROJECT_ROOT / "var" / "rag_eval" / "hybrid_ab.md"


def rrf_fuse(dense_hits, bm25_hits, k: int = RRF_K) -> list[str]:
    """标准 RRF：dense 与 bm25 排名倒数相加。"""
    scores: dict[str, float] = {}
    order: dict[str, tuple[int, int]] = {}
    for rank, hit in enumerate(dense_hits, 1):
        cid = hit.chunk.chunk_id
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        order.setdefault(cid, (rank, 10**9))
    for rank, hit in enumerate(bm25_hits, 1):
        cid = hit.chunk.chunk_id
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        prev = order.get(cid, (10**9, 10**9))
        order[cid] = (prev[0], rank)
    return sorted(scores, key=lambda c: (-scores[c], order[c]))


def rrf_gated(dense_hits, bm25_hits, min_score: float, k: int = RRF_K) -> list[str]:
    """门控 RRF：候选只来自通过 dense 阈值的块，BM25 只用于重排。"""
    bm25_rank = {hit.chunk.chunk_id: rank for rank, hit in enumerate(bm25_hits, 1)}
    scored: list[tuple[float, int, str]] = []
    for rank, hit in enumerate(dense_hits, 1):
        if hit.score < min_score:
            continue
        cid = hit.chunk.chunk_id
        score = 1.0 / (k + rank)
        if cid in bm25_rank:
            score += 1.0 / (k + bm25_rank[cid])
        scored.append((score, rank, cid))
    scored.sort(key=lambda row: (-row[0], row[1]))
    return [cid for _, _, cid in scored]


def main() -> int:
    from contexts.medical_qa.infrastructure.bm25_index import Bm25Index
    from contexts.medical_qa.infrastructure.config import get_settings
    from contexts.medical_qa.infrastructure.embeddings import BgeM3Embedder
    from contexts.medical_qa.infrastructure.milvus_store import MilvusVectorStore

    settings = get_settings()
    embedder = BgeM3Embedder(settings)
    vector = MilvusVectorStore(settings)
    bm25 = Bm25Index(settings.bm25_path)

    golden = load_golden(GOLDEN_PATH)
    answerable = [it for it in golden.items if it.answerable]
    unanswerable = [it for it in golden.items if not it.answerable]
    print(
        f"题目：可答 {len(answerable)}，无答案 {len(unanswerable)}；"
        f"min_score 基线 {settings.retrieval_min_score}",
        flush=True,
    )

    # 每题先取 dense top20 与 bm25 top20，供所有方案复用
    raw_hits: dict[str, tuple[list, list]] = {}
    for index, item in enumerate(golden.items, 1):
        vec = embedder.embed_query(item.question)
        dense = vector.search(vec, RECALL_N)
        sparse = bm25.search(item.question, RECALL_N)
        raw_hits[item.id] = (dense, sparse)
        if index % 10 == 0 or index == len(golden.items):
            print(f"  retrieved {index}/{len(golden.items)}", flush=True)

    def run_mode(name: str, fn) -> dict:
        rows: list[tuple[object, list[str]]] = []
        for item in golden.items:
            dense, sparse = raw_hits[item.id]
            ids = fn(dense, sparse)[:TOP_K]
            rows.append((item, ids))
        ans = [(item, ids) for item, ids in rows if item.answerable]
        unans = [(item, ids) for item, ids in rows if not item.answerable]
        stats: dict = {"mode": name, "count": len(ans)}
        for k in KS:
            stats[f"recall@{k}"] = macro_mean(
                [recall_at_k(ids, item.relevant_chunk_ids, k) for item, ids in ans]
            )
        stats["ndcg@10"] = macro_mean(
            [ndcg_at_k(ids, item.relevant_chunk_ids, 10) for item, ids in ans]
        )
        stats["mrr"] = macro_mean(
            [reciprocal_rank(ids, item.relevant_chunk_ids) for item, ids in ans]
        )
        stats["precision@10"] = macro_mean(
            [precision_at_k(ids, item.relevant_chunk_ids, 10) for item, ids in ans]
        )
        stats["no_answer_hit_rate"] = (
            sum(1 for _, ids in unans if ids) / len(unans) if unans else 0.0
        )
        stats["no_answer_mean_hits"] = (
            sum(len(ids) for _, ids in unans) / len(unans) if unans else 0.0
        )
        stats["_rows"] = rows
        return stats

    modes = {
        "dense@0.55": lambda d, s: [h.chunk.chunk_id for h in d if h.score >= 0.55],
        "dense@0.60（现行）": lambda d, s: [h.chunk.chunk_id for h in d if h.score >= 0.60],
        "bm25": lambda d, s: [h.chunk.chunk_id for h in s],
        "rrf（dense20+bm25_20，无阈值）": lambda d, s: rrf_fuse(d, s),
        "rrf_gated@0.55": lambda d, s: rrf_gated(d, s, 0.55),
        "rrf_gated@0.60": lambda d, s: rrf_gated(d, s, 0.60),
    }
    results = []
    for name, fn in modes.items():
        print(f"evaluating {name} ...", flush=True)
        results.append(run_mode(name, fn))

    def pct(v) -> str:
        return "—" if v is None else f"{v * 100:.1f}%"

    def num(v) -> str:
        return "—" if v is None else f"{v:.3f}"

    lines = [
        f"# 混合检索离线对照实验（黄金集 {golden.dataset_version}）",
        "",
        f"- 数据：{len(answerable)} 道可答题 + {len(unanswerable)} 道无答案题",
        f"- 候选池：dense top{RECALL_N} × bm25 top{RECALL_N}；输出 top{TOP_K}；RRF k={RRF_K}",
        "- 口径：Recall@K / NDCG@10 / MRR 为可答题宏平均；无答案题命中率=返回至少 1 条的比例",
        "",
        "| 方案 | Recall@1 | Recall@3 | Recall@5 | Recall@6 | Recall@10 | NDCG@10 | MRR | 无答案命中率 | 无答案平均条数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['mode']} | {pct(r['recall@1'])} | {pct(r['recall@3'])} | {pct(r['recall@5'])} | "
            f"{pct(r['recall@6'])} | {pct(r['recall@10'])} | {pct(r['ndcg@10'])} | {num(r['mrr'])} | "
            f"{pct(r['no_answer_hit_rate'])} | {r['no_answer_mean_hits']:.1f} |"
        )
    lines += ["", "## 各方案 Recall@10 未满分的题", ""]
    for r in results:
        missed = [
            item.id
            for item, ids in r["_rows"]
            if item.answerable and recall_at_k(ids, item.relevant_chunk_ids, 10) < 1.0
        ]
        lines.append(f"- **{r['mode']}**：{len(missed)} 题 {', '.join(missed) if missed else ''}")
    lines.append("")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {OUT_PATH}")
    # 关闭向量库客户端（释放 Milvus Lite 文件锁）
    try:
        if getattr(vector, "_client", None) is not None:
            vector._client.close()  # noqa: SLF001
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
