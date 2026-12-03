"""路由探针：打印问句在 v0 / v1 两套路由表下的走向。

职责：
- 只走「实体链接 → 意图分类 → 路由」，不碰向量库、不调 LLM，毫秒级出结果。
- 用于判断 `AUTO_STRATEGY` 是否值得从 v0 切到 v1：先看哪些句子真的会变。

用法：
    python scripts/probe_routing.py --preset
    python scripts/probe_routing.py "高血压吃什么药有副作用吗" "糖尿病并发症有哪些"

输出列为：问句 / 意图 / 信号 / v0 路由 / v1 路由 / 是否变化。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contexts.medical_qa.application.linker import LazyEntityLinker  # noqa: E402
from contexts.medical_qa.application.router import QuestionRouter  # noqa: E402
from contexts.medical_qa.domain.intent.classifier import IntentClassifier  # noqa: E402
from contexts.medical_qa.domain.model import Question  # noqa: E402
from contexts.medical_qa.infrastructure.aliases import load_aliases  # noqa: E402
from contexts.medical_qa.infrastructure.config import get_settings  # noqa: E402
from contexts.medical_qa.infrastructure.neo4j_graph import (  # noqa: E402
    Neo4jEntityCatalog,
    Neo4jGraph,
)

PROBE_PATH = ROOT / "data" / "eval" / "routing_probe.json"


def load_probe() -> list[dict]:
    """读取题单。

    Returns:
        题单条目列表，含 id / group / changed / question。
    """
    return json.loads(PROBE_PATH.read_text(encoding="utf-8"))["items"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="打印问句在 v0 / v1 下的路由")
    parser.add_argument("questions", nargs="*", help="待探测的问句；缺省跑 data/eval/routing_probe.json 题单")
    args = parser.parse_args(argv)

    settings = get_settings()
    graph = Neo4jGraph(settings)
    linker = LazyEntityLinker(
        Neo4jEntityCatalog(graph), aliases=load_aliases(settings.resolve("dict") / "entity_aliases.json")
    )
    classifier = IntentClassifier()
    v0 = QuestionRouter(agent_available=True, strategy="v0", hybrid_available=True)
    v1 = QuestionRouter(agent_available=True, strategy="v1", hybrid_available=True)

    if args.questions:
        cases = [{"id": "-", "group": "-", "question": q} for q in args.questions]
    else:
        cases = load_probe()

    header = f"{'id':<5} {'类别':<12} {'问句':<28} {'意图':<22} {'信号':<26} {'v0':<8} {'v1':<8}"
    print(header)
    print("-" * 122)
    changed = 0
    for case in cases:
        text = case["question"]
        question = Question(original=text)
        question = question.with_entities(linker.link(question.normalized))
        classification = classifier.classify(question)
        d0 = v0.decide(classification)
        d1 = v1.decide(classification)
        signals = ",".join(sorted(classification.signals)) or "-"
        mark = ""
        if d0.route is not d1.route:
            changed += 1
            mark = "  <-- 变化"
        print(
            f"{case['id']:<5} {case['group']:<12} {text:<28} {classification.intent.value:<22} "
            f"{signals:<26} {d0.route.value:<8} {d1.route.value:<8}{mark}"
        )
    print("-" * 122)
    print(f"共 {len(cases)} 句，v1 改变路由的有 {changed} 句")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
