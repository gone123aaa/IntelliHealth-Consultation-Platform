"""第二层评测：Context Recall（LLM Judge）。

对每道可答题，先用线上检索配置取 top-K 上下文（默认 K=6，即实际喂给大模型的文献片段），
再让裁判模型把参考答案拆成原子事实、逐条判断能否由这些上下文直接支持：

    Context Recall = 被上下文支持的事实数 / 参考答案事实总数

不修改线上逻辑；裁判结果缓存在 var/rag_eval/context_recall_cache.json，
报告写到 var/rag_eval/context_recall.md 与 context_recall_detail.json。

用法（在 rag-eval 目录下，先停掉后端服务）：
    python -m experiments.context_recall [--top-k 6] [--limit N] [--refresh]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

RAG_EVAL_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
for p in (str(RAG_EVAL_DIR), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rag_eval.dataset import load_golden
from rag_eval.metrics import macro_mean

GOLDEN_PATH = PROJECT_ROOT / "data" / "eval" / "rag_recall_golden.json"
CACHE_PATH = PROJECT_ROOT / "var" / "rag_eval" / "context_recall_cache.json"
OUT_PATH = PROJECT_ROOT / "var" / "rag_eval" / "context_recall.md"
DETAIL_PATH = PROJECT_ROOT / "var" / "rag_eval" / "context_recall_detail.json"

JUDGE_SYSTEM = (
    "你是 RAG 检索上下文覆盖度评估员。给定用户问题、参考答案和检索回来的上下文片段。\n"
    "任务：把参考答案拆分成若干原子事实（每条只含一个可核查的陈述），逐条判断该事实是否被检索上下文直接支持。\n"
    "判定规则：上下文有原文或同义表述算支持（中英文缩写等价算支持）；上下文没有、只能靠常识或推断得到的一律算不支持。\n"
    '只输出合法 JSON，不要任何解释：{"facts": [{"fact": "原子事实", "supported": true}]}'
)


def _pct(v) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def _num(v) -> str:
    return "—" if v is None else f"{v:.3f}"


def _parse_judge(text: str) -> list[dict] | None:
    """从模型输出中提取 JSON 事实列表；解析失败返回 None。"""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    facts = payload.get("facts")
    if not isinstance(facts, list) or not facts:
        return None
    result: list[dict] = []
    for row in facts:
        if not isinstance(row, dict):
            continue
        fact = str(row.get("fact", "")).strip()
        if not fact:
            continue
        raw = row.get("supported")
        if isinstance(raw, str):
            supported = raw.strip().lower() in ("true", "yes", "1", "支持")
        else:
            supported = bool(raw)
        result.append({"fact": fact, "supported": supported})
    return result or None


def _cache_key(question: str, reference: str, contexts: list[tuple[str, str]]) -> str:
    payload = "\n".join([question, reference, "\n".join(f"{cid}\u0001{text}" for cid, text in contexts)])
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def judge_item(
    llm,
    item,
    contexts: list[tuple[str, str]],
) -> tuple[list[dict] | None, str | None]:
    """让裁判拆事实并判支持情况；失败重试一次。"""
    context_block = "\n".join(f"[{i}] ({cid}) {text}" for i, (cid, text) in enumerate(contexts, 1))
    user = f"问题：{item.question}\n\n参考答案：{item.reference}\n\n检索上下文：\n{context_block or '（无检索上下文）'}"
    last_error: str | None = None
    for attempt in range(2):
        try:
            text = llm.complete(
                JUDGE_SYSTEM,
                user if attempt == 0 else user + "\n\n请只输出合法 JSON。",
                temperature=0.0,
                timeout_s=60.0,
            )
        except Exception as exc:
            last_error = f"调用失败：{exc}"
            continue
        facts = _parse_judge(text)
        if facts is not None:
            return facts, None
        last_error = f"输出无法解析为 JSON：{text[:120]}"
    return None, last_error


def _load_neighbor_index() -> tuple[dict[str, tuple[str | None, str | None]], dict[str, str]]:
    """从 BM25 索引块清单构造阅读序邻块表与全文表。"""
    index_path = PROJECT_ROOT / "var" / "bm25_index.json"
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    chunks = payload["chunks"]

    def sort_key(chunk: dict) -> tuple:
        cid = str(chunk.get("chunk_id", ""))
        tail = cid.rsplit("-", 2)
        page = int(tail[-2]) if len(tail) == 3 and tail[-2].isdigit() else 0
        seq = int(tail[-1]) if len(tail) == 3 and tail[-1].isdigit() else 0
        return (chunk.get("source", ""), page, seq, cid)

    ordered = sorted(chunks, key=sort_key)
    texts = {str(c["chunk_id"]): " ".join(str(c.get("text", "")).split()) for c in chunks}
    neighbors: dict[str, tuple[str | None, str | None]] = {}
    for i, chunk in enumerate(ordered):
        cid = str(chunk["chunk_id"])
        src = chunk.get("source", "")
        prev_id = ordered[i - 1]["chunk_id"] if i > 0 and ordered[i - 1].get("source", "") == src else None
        next_id = (
            ordered[i + 1]["chunk_id"]
            if i + 1 < len(ordered) and ordered[i + 1].get("source", "") == src
            else None
        )
        neighbors[cid] = (prev_id, next_id)
    return neighbors, texts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="第二层 Context Recall（LLM Judge）评测")
    parser.add_argument("--top-k", type=int, default=None, help="上下文条数，默认取 settings.final_topk(6)")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 道可答题（调试）")
    parser.add_argument("--refresh", action="store_true", help="忽略缓存重新调用裁判")
    parser.add_argument(
        "--expand-neighbors",
        action="store_true",
        help="small-to-big：每个命中块附带阅读序前后各一块（去重），比较 Context Recall",
    )
    parser.add_argument("--baseline", default=None, help="Context Recall 基线 JSON；对比门禁，退化超过容差退出码 1")
    parser.add_argument("--max-drop", type=float, default=0.02, help="容差（绝对比例，默认 0.02 = 2pp）")
    parser.add_argument("--save-baseline", default=None, help="保存当前结果为 Context Recall 基线 JSON")
    args = parser.parse_args(argv)
    suffix = "_neighbors" if args.expand_neighbors else ""
    out_path = OUT_PATH.with_name(f"context_recall{suffix}.md")
    detail_path = DETAIL_PATH.with_name(f"context_recall{suffix}_detail.json")

    from contexts.medical_qa.domain.rag.retriever import HybridRetriever
    from contexts.medical_qa.infrastructure.bm25_index import Bm25Index
    from contexts.medical_qa.infrastructure.config import get_settings
    from contexts.medical_qa.infrastructure.embeddings import BgeM3Embedder
    from contexts.medical_qa.infrastructure.llm import DeepSeekLLM
    from contexts.medical_qa.infrastructure.milvus_store import MilvusVectorStore

    settings = get_settings()
    top_k = args.top_k or settings.final_topk
    judge_settings = settings.model_copy(update={"llm_max_tokens": 1024})
    llm = DeepSeekLLM(judge_settings)

    golden = load_golden(GOLDEN_PATH)
    items = [it for it in golden.items if it.answerable]
    if args.limit:
        items = items[: args.limit]

    cache: dict[str, dict] = {}
    if CACHE_PATH.is_file():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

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

    neighbor_map: dict[str, tuple[str | None, str | None]] = {}
    chunk_texts: dict[str, str] = {}
    if args.expand_neighbors:
        neighbor_map, chunk_texts = _load_neighbor_index()

    records: list[dict] = []
    new_calls = 0
    for index, item in enumerate(items, 1):
        t0 = time.perf_counter()
        try:
            hits = retriever.search(item.question, top_k=top_k)
        except Exception as exc:
            hits = []
            print(f"  retrieval failed {item.id}: {exc}", flush=True)
        contexts = [(h.chunk.chunk_id, " ".join(h.chunk.text.split())) for h in hits]
        if args.expand_neighbors:
            seen = {cid for cid, _ in contexts}
            extra: list[tuple[str, str]] = []
            for cid, _ in contexts:
                prev_id, next_id = neighbor_map.get(cid, (None, None))
                for nid in (prev_id, next_id):
                    if nid and nid not in seen and nid in chunk_texts:
                        seen.add(nid)
                        extra.append((nid, chunk_texts[nid]))
            contexts = contexts + extra
        key = _cache_key(item.question, item.reference, contexts)
        cached = None if args.refresh else cache.get(key)
        if cached is not None:
            facts, error = cached.get("facts"), cached.get("error")
        else:
            facts, error = judge_item(llm, item, contexts)
            new_calls += 1
            cache[key] = {
                "question": item.question,
                "reference": item.reference,
                "context_ids": [cid for cid, _ in contexts],
                "facts": facts,
                "error": error,
            }
            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        if facts:
            supported = sum(1 for f in facts if f["supported"])
            score = supported / len(facts)
        else:
            supported, score = 0, None
        records.append(
            {
                "id": item.id,
                "question": item.question,
                "category": item.category,
                "topic": item.topic,
                "reference": item.reference,
                "context_ids": [cid for cid, _ in contexts],
                "facts": facts or [],
                "supported": supported,
                "fact_total": len(facts or []),
                "context_recall": score,
                "error": error,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        )
        if index % 10 == 0 or index == len(items):
            print(f"  judged {index}/{len(items)} (new calls {new_calls})", flush=True)

    ok_records = [r for r in records if r["context_recall"] is not None]
    overall = macro_mean([r["context_recall"] for r in ok_records])
    errors = [r for r in records if r["context_recall"] is None]

    by_category: dict[str, list[float]] = {}
    for r in ok_records:
        by_category.setdefault(r["category"], []).append(r["context_recall"])

    full = [r for r in ok_records if r["context_recall"] == 1.0]
    partial = [r for r in ok_records if 0 < r["context_recall"] < 1.0]
    zero = [r for r in ok_records if r["context_recall"] == 0.0]

    lines = [
        f"# 第二层评测：Context Recall（LLM Judge，黄金集 {golden.dataset_version}）",
        "",
        f"- 裁判模型：{settings.llm_model}（temperature=0，max_tokens=1024）",
        f"- 检索上下文：线上配置 min_score={settings.retrieval_min_score}、lexical_rerank={settings.retrieval_lexical_rerank}、"
        f"top_k={top_k}（与喂给大模型的条数一致）",
        f"- 邻块扩展：{'开（每个命中块附带阅读序前后各一块，去重）' if args.expand_neighbors else '关'}",
        f"- 题数：{len(records)}（可答题），成功判分 {len(ok_records)}，失败 {len(errors)}；本次新调用裁判 {new_calls} 次",
        "",
        "## 总体",
        "",
        f"- **Context Recall（宏平均）：{_pct(overall)}**",
        f"- 全量覆盖（全部事实被支持）：{len(full)} 题",
        f"- 部分覆盖：{len(partial)} 题；零覆盖：{len(zero)} 题",
        "- 口径：裁判把参考答案拆成原子事实，逐条判是否被检索上下文直接支持（同义改写算支持，常识推断不算）；"
        "得分 = 被支持事实数 / 事实总数。",
        "",
        "## 按题型",
        "",
        "| 题型 | 题数 | Context Recall | 全量覆盖 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cat in sorted(by_category):
        vals = by_category[cat]
        lines.append(
            f"| {cat} | {len(vals)} | {_pct(macro_mean(vals))} | "
            f"{sum(1 for v in vals if v == 1.0)}/{len(vals)} |"
        )

    lines += ["", "## 未完全覆盖的问题（Context Recall = 1 除外）", ""]
    incomplete = sorted(
        [r for r in ok_records if r["context_recall"] < 1.0],
        key=lambda r: (r["context_recall"], r["id"]),
    )
    for r in incomplete:
        missing = [f["fact"] for f in r["facts"] if not f["supported"]]
        lines.append(
            f"- **{r['id']}**　{r['question']}　—　Context Recall {_pct(r['context_recall'])}"
            f"（{r['supported']}/{r['fact_total']}）"
        )
        lines.append(f"  - 未被上下文支持：{'；'.join(missing)}")
    if errors:
        lines += ["", "## 判分失败", ""]
        for r in errors:
            lines.append(f"- {r['id']}: {r['error']}")

    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    detail_path.write_text(
        json.dumps(
            {
                "config": {
                    "llm_model": settings.llm_model,
                    "min_score": settings.retrieval_min_score,
                    "lexical_rerank": settings.retrieval_lexical_rerank,
                    "top_k": top_k,
                    "expand_neighbors": bool(args.expand_neighbors),
                    "dataset_version": golden.dataset_version,
                },
                "overall": {
                    "context_recall": overall,
                    "count": len(ok_records),
                    "errors": len(errors),
                    "full": len(full),
                    "partial": len(partial),
                    "zero": len(zero),
                },
                "by_category": {k: macro_mean(v) for k, v in by_category.items()},
                "records": records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\n".join(lines))
    print(f"\nwritten: {out_path}")

    summary_payload = {
        "dataset_version": golden.dataset_version,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "note": "Context Recall 基线（LLM Judge）：由 rag-eval experiments.context_recall 生成；"
        "对比命令见 docs/13 §8",
        "llm_model": settings.llm_model,
        "min_score": settings.retrieval_min_score,
        "lexical_rerank": settings.retrieval_lexical_rerank,
        "top_k": top_k,
        "expand_neighbors": bool(args.expand_neighbors),
        "overall": {
            "context_recall": overall,
            "count": len(ok_records),
            "errors": len(errors),
            "full": len(full),
            "partial": len(partial),
            "zero": len(zero),
        },
        "by_category": {k: macro_mean(v) for k, v in by_category.items()},
    }
    gate_failed = False
    if args.save_baseline:
        baseline_path = Path(args.save_baseline)
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(
            json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Context Recall 基线已保存：{baseline_path}")
    if args.baseline:
        try:
            baseline_payload = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"错误：无法读取基线文件：{exc}", file=sys.stderr)
            return 2
        violations: list[str] = []
        base_version = str(baseline_payload.get("dataset_version") or "")
        if base_version and base_version != golden.dataset_version:
            violations.append(f"dataset_version 不一致：基线 {base_version}，当前 {golden.dataset_version}")
        if bool(baseline_payload.get("expand_neighbors")) != bool(args.expand_neighbors):
            violations.append(
                f"expand_neighbors 不一致：基线 {baseline_payload.get('expand_neighbors')}，当前 {bool(args.expand_neighbors)}"
            )
        base_top_k = int(baseline_payload.get("top_k") or top_k)
        if base_top_k != top_k:
            violations.append(f"top_k 不一致：基线 {base_top_k}，当前 {top_k}")
        base_cr = (baseline_payload.get("overall") or {}).get("context_recall")
        print(f"Context Recall 基线对比（容差 ±{args.max_drop * 100:.1f}pp）：")
        if base_cr is None:
            violations.append("基线缺少 overall.context_recall")
        else:
            diff = None if overall is None else overall - float(base_cr)
            ok = overall is not None and overall >= float(base_cr) - args.max_drop
            diff_text = "—" if diff is None else f"{diff * 100:+.1f}pp"
            print(
                f"  [{'OK  ' if ok else 'FAIL'}] overall.context_recall: 基线 {_pct(base_cr)} → "
                f"当前 {_pct(overall)} （{diff_text}）"
            )
            if not ok:
                violations.append(f"context_recall 退化：{_pct(base_cr)} → {_pct(overall)}")
        if violations:
            gate_failed = True
            print(f"门禁结果：失败（{len(violations)} 项）", file=sys.stderr)
            for item in violations:
                print(f"  - {item}", file=sys.stderr)
        else:
            print("门禁结果：通过")
    try:
        if getattr(vector, "_client", None) is not None:
            vector._client.close()  # noqa: SLF001
    except Exception:
        pass
    return 1 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
