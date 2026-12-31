"""按需查询改写对照实验：原始问句 vs 无条件改写 vs 按需改写（黄金集 v1.2）。

动机（docs/13 §5.6）：无条件改写整体 R@1/MRR 下降、无答案命中率 20%→30%，
但语义改写/跨块小样本有收益。本实验让 LLM 先判断问题是否模糊/口语化：
- 已是规范清晰的医学问题 → need_rewrite=false，检索保持原句；
- 口语化、模糊、含口语指代 → need_rewrite=true，给出规范检索查询。

不修改线上检索逻辑；改写缓存在 var/rag_eval/query_rewrites_conditional.json，
报告写到 var/rag_eval/query_rewrite_conditional.md。

用法（在 rag-eval 目录下，先停掉后端服务）：
    python -m experiments.query_rewrite_conditional [--refresh]
"""

from __future__ import annotations

import argparse
import json
import re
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
CACHE_PATH = PROJECT_ROOT / "var" / "rag_eval" / "query_rewrites_conditional.json"
UNCONDITIONAL_PATH = PROJECT_ROOT / "var" / "rag_eval" / "query_rewrites.json"
OUT_PATH = PROJECT_ROOT / "var" / "rag_eval" / "query_rewrite_conditional.md"

CONDITIONAL_SYSTEM = (
    "你是医学文献检索的查询改写器，先判断是否需要改写，再决定输出。\n"
    "规则：\n"
    "1. 如果问题已经是规范、清晰的医学问题（有明确的疾病/药物/指标/研究对象等），不要改写，need_rewrite=false，query 原样返回；\n"
    "2. 如果问题口语化、模糊、含口语指代，need_rewrite=true，把问题改写成适合检索中文医学文献的规范查询："
    "保留疾病、人群、药物、指标、数值、时间等限定信息，不回答问题，不添加原问题没有的信息；\n"
    "3. 只输出合法 JSON，不要解释：{\"need_rewrite\": true 或 false, \"query\": \"最终检索查询\"}"
)


def _pct(v) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def _num(v) -> str:
    return "—" if v is None else f"{v:.3f}"


def _parse(text: str) -> tuple[bool, str] | None:
    """解析 JSON 输出为 (need_rewrite, query)；失败返回 None。"""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    raw_need = data.get("need_rewrite")
    if isinstance(raw_need, str):
        need = raw_need.strip().lower() in ("true", "yes", "1", "是")
    else:
        need = bool(raw_need)
    query = str(data.get("query") or "").strip()
    if not query:
        return None
    return need, query


def evaluate(rows: list[tuple[object, list[str]]], label: str) -> dict:
    ans = [(item, ids) for item, ids in rows if item.answerable]
    unans = [(item, ids) for item, ids in rows if not item.answerable]
    stats: dict = {"label": label, "count": len(ans), "rows": rows}
    for k in KS:
        stats[f"recall@{k}"] = macro_mean(
            [recall_at_k(ids, item.relevant_chunk_ids, k) for item, ids in ans]
        )
    stats["ndcg@10"] = macro_mean([ndcg_at_k(ids, item.relevant_chunk_ids, 10) for item, ids in ans])
    stats["mrr"] = macro_mean([reciprocal_rank(ids, item.relevant_chunk_ids) for item, ids in ans])
    stats["no_answer_hit_rate"] = (
        sum(1 for _, ids in unans if ids) / len(unans) if unans else 0.0
    )
    stats["no_answer_mean_hits"] = (
        sum(len(ids) for _, ids in unans) / len(unans) if unans else 0.0
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="按需查询改写对照实验")
    parser.add_argument("--refresh", action="store_true", help="忽略缓存重新调用 LLM")
    args = parser.parse_args(argv)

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

    conditional: dict[str, dict] = {}
    made = 0
    for index, item in enumerate(golden.items, 1):
        cached = cache.get(item.id)
        if not args.refresh and cached and cached.get("question") == item.question and "need_rewrite" in cached:
            conditional[item.id] = cached
            continue
        started = time.perf_counter()
        need, query = False, item.question
        try:
            text = llm.complete(CONDITIONAL_SYSTEM, item.question, temperature=0.0, timeout_s=30.0)
            parsed = _parse(text)
            if parsed is not None:
                need, query = parsed
                if not need:
                    query = item.question
        except Exception as exc:
            print(f"  conditional rewrite failed {item.id}: {exc}", flush=True)
        record = {
            "question": item.question,
            "need_rewrite": need,
            "query": query,
            "ms": round((time.perf_counter() - started) * 1000, 1),
        }
        cache[item.id] = record
        conditional[item.id] = record
        made += 1
        if index % 10 == 0 or index == len(golden.items):
            print(f"  judged {index}/{len(golden.items)}", flush=True)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"new LLM calls: {made}, cached: {len(golden.items) - made}", flush=True)

    unconditional: dict[str, str] = {}
    if UNCONDITIONAL_PATH.is_file():
        raw = json.loads(UNCONDITIONAL_PATH.read_text(encoding="utf-8"))
        unconditional = {k: str(v.get("rewrite") or v.get("question") or "") for k, v in raw.items()}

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
    cond_rows: list[tuple[object, list[str]]] = []
    uncond_rows: list[tuple[object, list[str]]] = []
    for index, item in enumerate(golden.items, 1):
        try:
            base_hits = retriever.search(item.question, top_k=TOP_K)
            cond_query = conditional[item.id]["query"] if conditional[item.id]["need_rewrite"] else item.question
            cond_hits = retriever.search(cond_query, top_k=TOP_K)
            uncond_query = unconditional.get(item.id, item.question)
            uncond_hits = retriever.search(uncond_query, top_k=TOP_K) if uncond_query else []
        except Exception as exc:
            print(f"  retrieval failed {item.id}: {exc}", flush=True)
            base_hits, cond_hits, uncond_hits = [], [], []
        base_rows.append((item, [h.chunk.chunk_id for h in base_hits]))
        cond_rows.append((item, [h.chunk.chunk_id for h in cond_hits]))
        uncond_rows.append((item, [h.chunk.chunk_id for h in uncond_hits]))
        if index % 10 == 0 or index == len(golden.items):
            print(f"  retrieved {index}/{len(golden.items)}", flush=True)

    base = evaluate(base_rows, "原始问句")
    cond = evaluate(cond_rows, "按需改写")
    uncond = evaluate(uncond_rows, "无条件改写") if unconditional else None

    def cat_stats(rows):
        out: dict[str, list] = {}
        for item, ids in rows:
            if item.answerable:
                out.setdefault(item.category, []).append((item, ids))
        return out

    base_cats, cond_cats = cat_stats(base_rows), cat_stats(cond_rows)

    triggered = [
        item for item in golden.items
        if conditional[item.id]["need_rewrite"]
        and conditional[item.id]["query"] != item.question
    ]
    triggered_ids = {item.id for item in triggered}

    lines = [
        f"# 按需查询改写对照实验（黄金集 {golden.dataset_version}）",
        "",
        f"- 数据：{base['count']} 道可答题 + 10 道无答案题",
        f"- 检索配置：min_score={settings.retrieval_min_score}、lexical_rerank={settings.retrieval_lexical_rerank}、"
        f"recall_top_k={settings.vector_topk}、top_k={TOP_K}",
        f"- 改写模型：{settings.llm_model}，temperature=0；本次新调用 {made} 次，缓存复用 {len(golden.items) - made} 次",
        f"- 触发改写：{len(triggered)}/{len(golden.items)} 题（need_rewrite=true）",
        "",
        "## 总体指标（宏平均）",
        "",
        "| 方案 | Recall@1 | Recall@3 | Recall@5 | Recall@6 | Recall@10 | NDCG@10 | MRR | 无答案命中率 | 无答案平均条数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stats in [base, cond] + ([uncond] if uncond else []):
        lines.append(
            f"| {stats['label']} | {_pct(stats['recall@1'])} | {_pct(stats['recall@3'])} | "
            f"{_pct(stats['recall@5'])} | {_pct(stats['recall@6'])} | {_pct(stats['recall@10'])} | "
            f"{_pct(stats['ndcg@10'])} | {_num(stats['mrr'])} | {_pct(stats['no_answer_hit_rate'])} | "
            f"{stats['no_answer_mean_hits']:.1f} |"
        )

    lines += ["", "## 分题型对比（原始 vs 按需改写）", ""]
    lines.append("| 题型 | 题数 | 原始 R@1 | 按需 R@1 | 原始 R@3 | 按需 R@3 | 原始 R@6 | 按需 R@6 | 原始 R@10 | 按需 R@10 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cat in sorted(base_cats):
        bgroup, cgroup = base_cats[cat], cond_cats.get(cat, [])
        def vals(group):
            return {
                k: macro_mean([recall_at_k(ids, it.relevant_chunk_ids, k) for it, ids in group]) for k in (1, 3, 6, 10)
            }
        bv, cv = vals(bgroup), vals(cgroup)
        lines.append(
            f"| {cat} | {len(bgroup)} | {_pct(bv[1])} | {_pct(cv[1])} | {_pct(bv[3])} | {_pct(cv[3])} | "
            f"{_pct(bv[6])} | {_pct(cv[6])} | {_pct(bv[10])} | {_pct(cv[10])} |"
        )

    lines += ["", "## 被触发改写的题目", ""]
    for item in triggered:
        rec = conditional[item.id]
        lines.append(f"- **{item.id}**（{item.category}）{item.question}")
        lines.append(f"  - → {rec['query']}")
    unchanged_vague = [
        item for item in golden.items
        if item.category in ("模糊口语", "语义改写", "跨块") and item.id not in triggered_ids
    ]
    if unchanged_vague:
        lines += ["", "## 未触发改写的薄弱题型（保留原句）", ""]
        for item in unchanged_vague:
            lines.append(f"- {item.id}（{item.category}）{item.question}")

    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {OUT_PATH}")
    try:
        if getattr(vector, "_client", None) is not None:
            vector._client.close()  # noqa: SLF001
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
