"""意图识别子包。

职责：
- 汇总意图表、规则分类器与实体链接器的公共导出，方便其他层按包导入。

主要导出：
- 意图元数据：Intent / IntentSpec / SPECS / FIXED_INTENTS / GRAPH_INTENTS / INTENT_LABELS_CN
- 实体链接：EntityLinker
- 意图分类：IntentClassifier / Classification / Rule
"""

from __future__ import annotations

from contexts.medical_qa.domain.intent.taxonomy import (
    FIXED_INTENTS,
    GRAPH_INTENTS,
    INTENT_LABELS_CN,
    Intent,
    IntentSpec,
    SPECS,
)
from contexts.medical_qa.domain.intent.entity_linker import EntityLinker
from contexts.medical_qa.domain.intent.classifier import (
    Classification,
    IntentClassifier,
    Rule,
)

__all__ = [
    "FIXED_INTENTS",
    "GRAPH_INTENTS",
    "INTENT_LABELS_CN",
    "Intent",
    "IntentSpec",
    "SPECS",
    "EntityLinker",
    "Classification",
    "IntentClassifier",
    "Rule",
]
