"""意图分类表：18 类固定问答 + 扩展意图 + 非图谱意图。

职责：
- 定义 Intent 枚举与每个意图对应的图谱元数据（主体/客体标签、关系名或属性名、方向）。
- 作为分类器、Cypher 生成、回答格式化的共同数据源。

主要定义：
- Intent：全部意图枚举。
- FIXED_INTENTS / EXTRA_INTENTS / GRAPH_INTENTS：意图分组。
- IntentSpec / SPECS：意图 → 图谱查询的元数据。
- INTENT_LABELS_CN：意图值 → 中文标签。

这里只描述「意图长什么样、对应图谱哪个关系/属性」，不含任何查询实现。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

from contexts.medical_qa.domain.model import EntityLabel


class Intent(str, Enum):
    """问答意图枚举。

    18 类固定问答与需求第 9 章一一对应；扩展意图利用图谱已有但需求未单列的关系；
    非图谱意图由路由分发到文献检索或直接回答。
    """

    # --- 18 类固定问答（需求第 9 章）---
    DISEASE_SYMPTOM = "DISEASE_SYMPTOM"                # 1 疾病—症状
    SYMPTOM_DISEASE = "SYMPTOM_DISEASE"                # 2 症状—疾病
    DISEASE_CAUSE = "DISEASE_CAUSE"                    # 3 疾病—病因
    DISEASE_PREVENT = "DISEASE_PREVENT"                # 4 疾病—预防
    DISEASE_CURE_LASTTIME = "DISEASE_CURE_LASTTIME"    # 5 疾病—治疗周期
    DISEASE_CURE_WAY = "DISEASE_CURE_WAY"              # 6 疾病—治疗方式
    DISEASE_CURE_PROB = "DISEASE_CURE_PROB"            # 7 疾病—治愈相关
    DISEASE_EASY_GET = "DISEASE_EASY_GET"              # 8 疾病—易感人群
    DISEASE_DESC = "DISEASE_DESC"                      # 9 疾病—描述
    DISEASE_COMPLICATION = "DISEASE_COMPLICATION"      # 10 疾病—并发症
    DISEASE_NO_EAT = "DISEASE_NO_EAT"                  # 11 疾病—忌吃
    DISEASE_DO_EAT = "DISEASE_DO_EAT"                  # 12 疾病—宜吃
    FOOD_NO_EAT_DISEASE = "FOOD_NO_EAT_DISEASE"        # 13 食品—疾病（限制）
    FOOD_DO_EAT_DISEASE = "FOOD_DO_EAT_DISEASE"        # 14 食品—疾病（推荐）
    DISEASE_DRUG = "DISEASE_DRUG"                      # 15 疾病—药品
    DRUG_DISEASE = "DRUG_DISEASE"                      # 16 药品—疾病
    DISEASE_CHECK = "DISEASE_CHECK"                    # 17 疾病—检查
    CHECK_DISEASE = "CHECK_DISEASE"                    # 18 检查—疾病

    # --- 扩展（需求 14.6/14.7 数据要求，图谱已具备）---
    DISEASE_DEPARTMENT = "DISEASE_DEPARTMENT"
    DEPARTMENT_DISEASE = "DEPARTMENT_DISEASE"
    DRUG_PRODUCER = "DRUG_PRODUCER"

    # --- 非图谱 ---
    OPEN_QUESTION = "OPEN_QUESTION"
    SMALLTALK = "SMALLTALK"
    UNSAFE = "UNSAFE"
    UNKNOWN = "UNKNOWN"


FIXED_INTENTS: tuple[Intent, ...] = (
    Intent.DISEASE_SYMPTOM,
    Intent.SYMPTOM_DISEASE,
    Intent.DISEASE_CAUSE,
    Intent.DISEASE_PREVENT,
    Intent.DISEASE_CURE_LASTTIME,
    Intent.DISEASE_CURE_WAY,
    Intent.DISEASE_CURE_PROB,
    Intent.DISEASE_EASY_GET,
    Intent.DISEASE_DESC,
    Intent.DISEASE_COMPLICATION,
    Intent.DISEASE_NO_EAT,
    Intent.DISEASE_DO_EAT,
    Intent.FOOD_NO_EAT_DISEASE,
    Intent.FOOD_DO_EAT_DISEASE,
    Intent.DISEASE_DRUG,
    Intent.DRUG_DISEASE,
    Intent.DISEASE_CHECK,
    Intent.CHECK_DISEASE,
)

EXTRA_INTENTS: tuple[Intent, ...] = (
    Intent.DISEASE_DEPARTMENT,
    Intent.DEPARTMENT_DISEASE,
    Intent.DRUG_PRODUCER,
)

GRAPH_INTENTS: tuple[Intent, ...] = FIXED_INTENTS + EXTRA_INTENTS


@dataclass(frozen=True, slots=True)
class IntentSpec:
    """单个意图的图谱查询元数据。

    Attributes:
        intent: 意图枚举。
        label_cn: 中文标签，用于回答文案与日志。
        subject: 主体实体标签（问题中被告知的那个实体）；非图谱意图为 None。
        obj: 结果实体标签（关系查询的目标节点）；属性意图为 None。
        kind: 查询类型，relation 关系查询 / property 属性查询 / none 不走图谱。
        relations: 关系名列表，多个时用 | 连接查询（如药品的两种关系）。
        properties: 属性名列表，属性查询时使用。
        reverse: 关系方向是否反向（True 表示从 obj 指向 subject）。
    """

    intent: Intent
    label_cn: str
    subject: EntityLabel | None
    obj: EntityLabel | None = None
    kind: Literal["relation", "property", "none"] = "none"
    relations: tuple[str, ...] = field(default_factory=tuple)
    properties: tuple[str, ...] = field(default_factory=tuple)
    reverse: bool = False


_D = EntityLabel.DISEASE
_S = EntityLabel.SYMPTOM
_F = EntityLabel.FOOD
_R = EntityLabel.DRUG
_C = EntityLabel.CHECK
_DEPT = EntityLabel.DEPARTMENT
_P = EntityLabel.PRODUCER

# 意图 → 图谱元数据；键为 Intent 枚举，供 cypher / formatter / router 查询
SPECS: dict[Intent, IntentSpec] = {
    spec.intent: spec
    for spec in (
        IntentSpec(Intent.DISEASE_SYMPTOM, "疾病-症状", _D, _S, "relation", relations=("has_symptom",)),
        IntentSpec(Intent.SYMPTOM_DISEASE, "症状-疾病", _S, _D, "relation", relations=("has_symptom",), reverse=True),
        IntentSpec(Intent.DISEASE_CAUSE, "疾病-病因", _D, kind="property", properties=("cause",)),
        IntentSpec(Intent.DISEASE_PREVENT, "疾病-预防", _D, kind="property", properties=("prevent",)),
        IntentSpec(Intent.DISEASE_CURE_LASTTIME, "疾病-治疗周期", _D, kind="property", properties=("cure_lasttime",)),
        IntentSpec(Intent.DISEASE_CURE_WAY, "疾病-治疗方式", _D, kind="property", properties=("cure_way",)),
        IntentSpec(Intent.DISEASE_CURE_PROB, "疾病-治愈相关", _D, kind="property", properties=("cure_prob",)),
        IntentSpec(Intent.DISEASE_EASY_GET, "疾病-易感人群", _D, kind="property", properties=("easy_get",)),
        IntentSpec(Intent.DISEASE_DESC, "疾病-描述", _D, kind="property", properties=("desc",)),
        IntentSpec(Intent.DISEASE_COMPLICATION, "疾病-并发症", _D, _D, "relation", relations=("acompany_with",)),
        IntentSpec(Intent.DISEASE_NO_EAT, "疾病-忌吃", _D, _F, "relation", relations=("no_eat",)),
        IntentSpec(Intent.DISEASE_DO_EAT, "疾病-宜吃", _D, _F, "relation", relations=("do_eat",)),
        IntentSpec(Intent.FOOD_NO_EAT_DISEASE, "食品-疾病(限制)", _F, _D, "relation", relations=("no_eat",), reverse=True),
        IntentSpec(Intent.FOOD_DO_EAT_DISEASE, "食品-疾病(推荐)", _F, _D, "relation", relations=("do_eat",), reverse=True),
        IntentSpec(Intent.DISEASE_DRUG, "疾病-药品", _D, _R, "relation", relations=("recommand_drug", "command_drug")),
        IntentSpec(Intent.DRUG_DISEASE, "药品-疾病", _R, _D, "relation", relations=("recommand_drug", "command_drug"), reverse=True),
        IntentSpec(Intent.DISEASE_CHECK, "疾病-检查", _D, _C, "relation", relations=("need_check",)),
        IntentSpec(Intent.CHECK_DISEASE, "检查-疾病", _C, _D, "relation", relations=("need_check",), reverse=True),
        IntentSpec(Intent.DISEASE_DEPARTMENT, "疾病-科室", _D, _DEPT, "relation", relations=("belongs_to",)),
        IntentSpec(Intent.DEPARTMENT_DISEASE, "科室-疾病", _DEPT, _D, "relation", relations=("belongs_to",), reverse=True),
        IntentSpec(Intent.DRUG_PRODUCER, "药品-厂商", _R, _P, "relation", relations=("drugs_of",)),
        IntentSpec(Intent.OPEN_QUESTION, "开放式问题", None),
        IntentSpec(Intent.SMALLTALK, "寒暄", None),
        IntentSpec(Intent.UNSAFE, "非法请求", None),
        IntentSpec(Intent.UNKNOWN, "未知", None),
    )
}

INTENT_LABELS_CN: dict[str, str] = {s.intent.value: s.label_cn for s in SPECS.values()}
