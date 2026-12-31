"""查询改写离线对照实验：原始问句 vs LLM 查询改写（黄金集 v1.1）。

目的：验证针对模糊口语 / 跨块等薄弱题型，先用 LLM 把问题改写成规范检索查询，
能否提升线上检索（dense 0.60 + BM25 过线重排）的 Recall@K / MRR。

不修改线上检索逻辑；改写结果缓存在 var/rag_eval/query_rewrites.json，
报告写 var/rag_eval/query_rewrite_ab.md。

用法（在 rag-eval 目录下，先停掉后端服务）：
    python -m experiments.query_rewrite_ab
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

RAG_EVAL_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
for p in (str(RAG_EVAL_DIR), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rag_eval.dataset import load_golden
from rag_eval.metrics import macro_mean, ndcg_at_k, recall_at_k, reciprocal_rank

KS = (1, 3, 5, 6, 10)
TOP_K = 10
GOLDEN_PATH = PROJECT_ROOT / "data" / "eval" / "rag_recall_golden.json"
CACHE_PATH = PROJECT_ROOT / "var" / "rag_eval" / "query_rewrites.json"
OUT_PATH = PROJECT_ROOT / "var" / "rag_eval" / "query_rewrite_ab.md"

REWRITE_SYSTEM = (
    "你是医学文献检索查询改写器。把用户问题改写成适合检索中文医学文献的查询句：\n"
    "1. 保留疾病、人群、药物、指标、数值、时间等限定信息；\n"
    "2. 把口语化、模糊的表达换成规范医学术语；\n"
    "3. 不要回答问题，不要添加原问题没有的信息；\n"
    "4. 只输出改写后的查询本身，不要解释、不要引号、不要编号。"
)


def _pct(v) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def _num(v) -> str:
    return "—" if v is None else f"{v:.3f}"


def evaluate(rows: list[tuple[object, list[str]]], label: str) -> dict:
    """rows: (item, hit_ids)；只统计可答题指标，无答案题统计命中率。"""
    ans = [(item, ids) for item, ids in rows if item.answerable]
    unans = [(item, ids) for item, ids in rows if not item.answerable]
    stats: dict = {"label": label, "count": len(ans), "rows": rows}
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
    stats["no_answer_hit_rate"] = (
        sum(1 for _, ids in unans if ids) / len(unans) if unans else 0.0
    )
    stats["no_answer_mean_hits"] = (
        sum(len(ids) for _, ids in unans) / len(unans) if unans else 0.0
    )
    return stats


def main() -> int:
    from contexts.medical_qa.domain.rag.retriever import HybridRetriever
    from contexts.medical_qa.infrastructure.bm25_index import Bm25Index
    from contexts.medical_qa.infrastructure.config import get_settings
    from contexts.medical_qa.infrastructure.embeddings import BgeM3Embedder
    from contexts.medical_qa.infrastructure.llm import DeepSeekLLM
    from contexts.medical_qa.infrastructure.milvus_store import MilvusVectorStore

    settings = get_settings()
    llm = DeepSeekLLM(settings)
    golden = load_golden(GOLDEN_PATH)

    cache: dict[str, dict] = {}
    if CACHE_PATH.is_file():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    # 1. 逐题生成/复用改写
    rewrites: dict[str, str] = {}
    made = 0
    for index, item in enumerate(golden.items, 1):
        cached = cache.get(item.id)
        if cached and cached.get("question") == item.question and cached.get("rewrite"):
            rewrites[item.id] = cached["rewrite"]
            continue
        started = time.perf_counter()
        try:
            text = llm.complete(REWRITE_SYSTEM, item.question, temperature=0.0, timeout_s=30.0)
        except Exception as exc:  # 失败则退回原问题并记录
            print(f"  rewrite failed {item.id}: {exc}", flush=True)
            text = item.question
        text = " ".join(text.strip().splitlines()[0].split()).strip("\"'“” ")
        rewrites[item.id] = text or item.question
        cache[item.id] = {
            "question": item.question,
            "rewrite": rewrites[item.id],
            "ms": round((time.perf_counter() - started) * 1000, 1),
        }
        made += 1
        if index % 10 == 0 or index == len(golden.items):
            print(f"  rewritten {index}/{len(golden.items)}", flush=True)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"rewrite calls made: {made}, cached: {len(golden.items) - made}", flush=True)

    # 2. 建立与线上一致的检索器
    embedder = BgeM3Embedder(settings)
    vector = MilvusVectorStore(settings)
    bm25 = Bm25Index(settings.bm25_path)
    retriever = HybridRetriever(
        embedder,
        vector,
        bm25,
        recall_top_k=settings.vector_topk,
        rrf_k=settings.rrf_k,
        final_top_k=settings.final_topk,
        min_score=settings.retrieval_min_score,
        lexical_rerank=settings.retrieval_lexical_rerank,
    )

    base_rows: list[tuple[object, list[str]]] = []
    rewrite_rows: list[tuple[object, list[str]]] = []
    for index, item in enumerate(golden.items, 1):
        try:
            base_hits = retriever.search(item.question, top_k=TOP_K)
            rewrite_hits = retriever.search(rewrites[item.id], top_k=TOP_K)
        except Exception as exc:
            print(f"  retrieval failed {item.id}: {exc}", flush=True)
            base_hits, rewrite_hits = [], []
        base_rows.append((item, [h.chunk.chunk_id for h in base_hits]))
        rewrite_rows.append((item, [h.chunk.chunk_id for h in rewrite_hits]))
        if index % 10 == 0 or index == len(golden.items):
            print(f"  retrieved {index}/{len(golden.items)}", flush=True)

    base = evaluate(base_rows, "原始问句")
    rew = evaluate(rewrite_rows, "查询改写")

    def cat_stats(rows):
        out: dict[str, list] = {}
        for item, ids in rows:
            if item.answerable:
                out.setdefault(item.category, []).append((item, ids))
        return out

    base_cats, rew_cats = cat_stats(base_rows), cat_stats(rewrite_rows)

    lines = [
        f"# 查询改写离线对照实验（黄金集 {golden.dataset_version}）",
        "",
        f"- 数据：{base['count']} 道可答题 + {base['no_answer_hit_rate'] is not None and '10' or '0'} 道无答案题",
        f"- 检索配置：min_score={settings.retrieval_min_score}、lexical_rerank={settings.retrieval_lexical_rerank}、"
        f"recall_top_k={settings.vector_topk}、top_k={TOP_K}",
        f"- 改写模型：{settings.llm_model}，temperature=0；本次新生成 {made} 条，缓存复用 {len(golden.items) - made} 条",
        "",
        "## 总体指标（宏平均）",
        "",
        "| 方案 | Recall@1 | Recall@3 | Recall@5 | Recall@6 | Recall@10 | NDCG@10 | MRR | 无答案命中率 | 无答案平均条数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stats in (base, rew):
        lines.append(
            f"| {stats['label']} | {_pct(stats['recall@1'])} | {_pct(stats['recall@3'])} | "
            f"{_pct(stats['recall@5'])} | {_pct(stats['recall@6'])} | {_pct(stats['recall@10'])} | "
            f"{_pct(stats['ndcg@10'])} | {_num(stats['mrr'])} | {_pct(stats['no_answer_hit_rate'])} | "
            f"{stats['no_answer_mean_hits']:.1f} |"
        )

    lines += ["", "## 分题型对比（Recall@3 / Recall@6 / Recall@10）", ""]
    lines.append("| 题型 | 题数 | 原始 R@3 | 改写 R@3 | 原始 R@6 | 改写 R@6 | 原始 R@10 | 改写 R@10 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cat in sorted(set(base_cats) | set(rew_cats)):
        b_group = base_cats.get(cat, [])
        r_group = rew_cats.get(cat, [])
        if not b_group:
            continue
        bvals = {k: macro_mean([recall_at_k(ids, it.relevant_chunk_ids, k) for it, ids in b_group]) for k in (3, 6, 10)}
        rvals = {k: macro_mean([recall_at_k(ids, it.relevant_chunk_ids, k) for it, ids in r_group]) for k in (3, 6, 10)}
        lines.append(
            f"| {cat} | {len(b_group)} | {_pct(bvals[3])} | {_pct(rvals[3])} | "
            f"{_pct(bvals[6])} | {_pct(rvals[6])} | {_pct(bvals[10])} | {_pct(rvals[10])} |"
        )

    lines += ["", "## 改写样例（薄弱题型）", ""]
    for cat in ("模糊口语", "跨块", "语义改写"):
        lines.append(f"### {cat}")
        lines.append("")
        for item in golden.items:
            if item.answerable and item.category == cat:
                lines.append(f"- **{item.id}** {item.question}")
                lines.append(f"  - → {rewrites[item.id]}")
        lines.append("")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[-60:]))
    print(f"\nwritten: {OUT_PATH}")
    try:
        if getattr(vector, "_client", None) is not None:
            vector._client.close()  # noqa: SLF001
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
