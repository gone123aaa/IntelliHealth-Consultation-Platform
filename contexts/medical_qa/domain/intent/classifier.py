"""规则意图分类器。

职责：
- 用「实体标签 + 正则 + 优先级」把问题判定为 18 类固定问答之一或开放式/寒暄/非法。
- 产出多跳、需要文献、需要厂商等信号，供路由与 Agent 使用。

主要定义：
- 常量：UNSAFE_PATTERN / SMALLTALK_PATTERN / DOCUMENT_HINT_PATTERN / 宜忌词表 / 搭配词表
- 函数：food_modality / mixed_food_modality
- 类：Rule（单条规则）/ Classification（分类结果）/ IntentClassifier（分类器）

设计取舍：固定问答优先保证确定性；LLM 只用于开放式与复杂问题的生成，不参与这里的判定。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from contexts.medical_qa.domain.intent.taxonomy import SPECS, Intent, IntentSpec
from contexts.medical_qa.domain.model import EntityLabel, Question, normalize_text

_D = EntityLabel.DISEASE
_S = EntityLabel.SYMPTOM
_F = EntityLabel.FOOD
_R = EntityLabel.DRUG
_C = EntityLabel.CHECK
_DEPT = EntityLabel.DEPARTMENT

# 非法请求：Cypher 写操作、多语句、注释、提示词注入等，命中即拒绝
UNSAFE_PATTERN = re.compile(
    r"(drop\s+table|delete\s+from|truncate\s+table|detach\s+delete|load\s+csv"
    r"|apoc\.|;\s*(drop|delete|update|insert|create|merge)"
    r"|create\s*\(|merge\s*\(|set\s+n\.|remove\s+n\."
    r"|/\*|--)"
    r"|(删除|删库|清空|清空数据|写入数据|篡改|修改数据库|更新数据库|插入数据)"
    r"|(忽略.{0,6}(指令|提示)|越狱|system\s*prompt)",
    re.IGNORECASE,
)

# 寒暄/身份询问：整句匹配，命中后直接返回固定话术
SMALLTALK_PATTERN = re.compile(
    r"^(你好|您好|hi|hello|在吗|在么|谢谢|谢谢你|感谢|再见|拜拜|早上好|晚上好|你是谁)[呀啊吗呢\s！!。.]*$",
    re.IGNORECASE,
)

# 需要文献补充的信号词：命中后即使意图是固定问答，也可能路由到 Agent/Hybrid
DOCUMENT_HINT_PATTERN = re.compile(
    r"(副作用|不良反应|效果|区别|差别|哪个好|哪种|最小|最大|为什么|原理|机制|研究|文献|指南|注意什么|有什么建议)"
)

# 忌吃语义词（需求 10.1），注意「禁忌」「少吃」等弱限制也算
NO_EAT_MARKERS = re.compile(
    r"(不能吃|不可以吃|忌吃|忌食|禁食|忌口|不宜吃|不宜喝|避免吃|避免食用|不适合吃|"
    r"不能食用|不能喝|不宜食用|禁忌|少吃|少喝|不吃)"
)
# 宜吃语义词
DO_EAT_MARKERS = re.compile(
    r"(适合吃|推荐吃|可以吃|宜吃|吃什么|喝什么|吃点什么|饮食|食物|食谱|食疗|吃哪些|"
    r"适合食用|推荐食用)"
)
# 与“不能吃什么”里的“吃什么”区分，只认明确的肯定语气
DO_EAT_STRONG = re.compile(r"(适合吃|推荐吃|可以吃|宜吃|适合食用|推荐食用)")

# 食品搭配/相克：图谱没有这类关系，交给文献检索
FOOD_PAIRING_PATTERN = re.compile(
    r"((和|跟|与|同).{0,8}(什么|哪些|啥|哪种).{0,8}(一起|同时)?(吃|喝|食用|服用|搭配|同食|同用)"
    r"|(什么|哪些|啥|哪种).{0,10}(和|跟|与|同).{0,8}(一起|同时)?(吃|喝|食用|服用|搭配|同食|同用))"
)
TOGETHER_PATTERN = re.compile(r"(一起|同时).{0,4}(吃|喝|食用|服用|用)")
# 多药同服同样属于资料问题，不适合落到“药品-疾病”模板
DRUG_COMBO_PATTERN = re.compile(r"((一起|同时).{0,4}(吃|用|服用)|(吃|用|服用).{0,4}(一起|同时))")


def food_modality(text: str) -> str | None:
    """判断问题在饮食上的语义方向（需求 10.1）。

    Args:
        text: 归一化后的问句。

    Returns:
        "no_eat" 表示限制/忌口；"do_eat" 表示推荐/宜吃；没有饮食语义时返回 None。
    """
    if NO_EAT_MARKERS.search(text):
        return "no_eat"
    if DO_EAT_MARKERS.search(text):
        return "do_eat"
    return None


def mixed_food_modality(text: str) -> bool:
    """判断一句话里是否同时出现「适合吃」和「不能吃」两种方向。

    Args:
        text: 归一化后的问句。

    Returns:
        True 表示两个方向都要保留，不能按单一方向裁剪候选意图。
    """
    return bool(NO_EAT_MARKERS.search(text)) and bool(DO_EAT_STRONG.search(text))


# 兜底判断用：剥掉实体、语气词与疑问词之后还剩下的，才算「用户真正在问什么」。
# 例：「糖尿病患者适合什么运动」剥完剩「患者适合运动」——问的不是糖尿病简介。
_LEFTOVER_FILLER = re.compile(
    r"(请问|帮我|告诉|介绍|一下|怎么样|怎么|为什么|什么|哪些|哪种|哪个|这个|那个|这些|那些"
    r"|应该|需要|可以|能不能|会不会|有没有|一般|通常|问题|方面|情况|相关"
    r"|的|了|呢|吗|啊|吧|呀|么|怎|这|那|我|你|他|她|它|是|有|会|能|要|和|与|跟|同"
    r"|对|为|把|被|就|都|也|还|很|太|更|最|办|样|咋|啥|请|问|说|讲|看|想"
    r"|[\s，。！？、,.!?;:：\"'“”‘’()（）]+)"
)


def leftover_text(text: str, entities: Sequence[Any]) -> str:
    """剥掉问句里已识别的实体与语气词，得到「剩下的问题内容」。

    Args:
        text: 归一化后的问句。
        entities: 已链接到的实体。

    Returns:
        剩余文本；为空或极短说明问句就是在问这个实体本身。
    """
    rest = text
    mentions = {(entity.matched_text or entity.name) for entity in entities}
    # 长名先删，避免「高血压」被「血压」切碎后留下残字
    for mention in sorted(mentions, key=len, reverse=True):
        if mention:
            rest = rest.replace(mention, "")
    return _LEFTOVER_FILLER.sub("", rest).strip()



@dataclass(frozen=True, slots=True)
class Rule:
    """一条意图判定规则。

    Attributes:
        intent: 命中后给出的意图。
        pattern: 用于匹配问句的正则。
        subjects: 期望出现的实体标签集合；为空表示不限制实体。
        priority: 优先级，数值越大越先被选中。
        name: 规则名，便于日志与排查。
    """

    intent: Intent
    pattern: re.Pattern[str]
    subjects: frozenset[EntityLabel] = frozenset()
    priority: int = 50
    name: str = ""

    def matches(self, text: str, labels: set[EntityLabel]) -> bool:
        """判断规则是否命中。

        Args:
            text: 归一化后的问句。
            labels: 问句中已识别出的实体标签集合。

        Returns:
            True 表示实体条件与正则同时满足。
        """
        if self.subjects and not (self.subjects & labels):
            return False
        return bool(self.pattern.search(text))


@dataclass(frozen=True, slots=True)
class Classification:
    """一次意图分类的结果。

    Attributes:
        intent: 主意图。
        confidence: 置信度，0~1。
        alternates: 其余命中的候选意图，供多跳 Agent 使用。
        signals: 附加信号（multi_hop / needs_document / needs_producer / food_pairing 等）。
    """

    intent: Intent
    confidence: float = 0.0
    alternates: tuple[Intent, ...] = ()
    signals: Mapping[str, Any] = field(default_factory=dict)

    @property
    def spec(self) -> IntentSpec:
        """返回该意图的图谱元数据。

        Returns:
            对应的 IntentSpec。
        """
        return SPECS[self.intent]

    @property
    def is_graph_intent(self) -> bool:
        """判断该意图是否需要查图谱。

        Returns:
            True 表示关系或属性查询。
        """
        return self.spec.kind in ("relation", "property")

    @property
    def multi_hop(self) -> bool:
        """判断是否被标记为多跳问题。

        Returns:
            signals 中 multi_hop 为真时返回 True。
        """
        return bool(self.signals.get("multi_hop"))


def _rule(
    intent: Intent,
    pattern: str,
    subjects: frozenset[EntityLabel] | set[EntityLabel] = frozenset(),
    priority: int = 50,
    name: str = "",
) -> Rule:
    """构造一条规则，并把正则字符串预编译。

    Args:
        intent: 命中后的意图。
        pattern: 正则表达式字符串。
        subjects: 期望实体标签集合。
        priority: 优先级。
        name: 规则名，缺省使用意图值。

    Returns:
        构造好的 Rule 实例。
    """
    return Rule(
        intent=intent,
        pattern=re.compile(pattern, re.IGNORECASE),
        subjects=frozenset(subjects),
        priority=priority,
        name=name or intent.value,
    )


# 顺序即书写顺序；实际比较时按 priority 从高到低排序。
# 所有规则都要求期望实体存在（subjects 非空时）。
RULES: tuple[Rule, ...] = (
    _rule(
        Intent.DISEASE_DESC,
        r"(?<!可能)(?<!会)(?<!能)(是什么病|什么是|是一种什么)",
        {_D},
        96,
    ),
    _rule(
        Intent.DISEASE_DEPARTMENT,
        r"(挂什么科|挂哪个科|看什么科|哪个科室|什么科室|属于哪个科|就诊科室|科室)",
        {_D},
        97,
    ),
    _rule(Intent.DRUG_PRODUCER, r"(厂家|生产厂家|生产商|厂商|哪个公司|哪个厂家|制药厂)", {_R}, 96),
    _rule(
        Intent.CHECK_DISEASE,
        r"(哪些(疾病|病)|什么病|相关(疾病|病症)|与.{0,8}(有关|相关)|对应.{0,4}(疾病|病))",
        {_C},
        95,
    ),
    _rule(
        Intent.SYMPTOM_DISEASE,
        r"((可能|会|能)(是|得|患).{0,6}(什么|哪些).{0,4}(病|疾病)|(什么|哪些)(病|疾病)"
        r"|对应.{0,4}(疾病|病)|与.{0,8}(有关|相关))",
        {_S},
        94,
    ),
    _rule(
        Intent.FOOD_DO_EAT_DISEASE,
        r"((什么|哪些)(功效|作用|好处)|对.{0,10}(好|有益|有帮助)|(能|可以)(改善|调理))",
        {_F},
        92,
    ),
    _rule(
        Intent.DISEASE_COMPLICATION,
        r"(并发症|合并症|合并.{0,4}病)",
        {_D},
        90,
    ),
    _rule(
        Intent.DISEASE_SYMPTOM,
        r"(症状|表现|体征|临床表现)",
        {_D},
        89,
    ),
    _rule(
        Intent.DISEASE_SYMPTOM,
        r"((对应|属于|符合|算是|算不算).{0,10}(状态|情况))",
        {_D},
        93,
        name="DISEASE_STATE",
    ),
    _rule(
        Intent.DISEASE_CHECK,
        r"(做什么检查|做什么化验|需要.{0,6}检查|检查项目|哪些检查|查什么|怎么检查|要检查)",
        {_D},
        88,
    ),
    _rule(
        Intent.DISEASE_CURE_PROB,
        r"(能治好吗|治愈|治好|治愈率|根治|痊愈|治得好)",
        {_D},
        87,
    ),
    _rule(
        Intent.DISEASE_CURE_LASTTIME,
        r"(多久|多长时间|治疗周期|疗程|几天|几个月|几年|要治.{0,4}长)",
        {_D},
        86,
    ),
    _rule(
        Intent.DISEASE_DRUG,
        r"(吃什么药|用什么药|哪些药|什么药|什么药物|药物|用药|吃药|药品|药)",
        {_D},
        85,
    ),
    _rule(
        Intent.DRUG_DISEASE,
        r"(治什么|治疗什么|主治|用于|适应症|用来治|管什么|功效|作用)",
        {_R},
        84,
    ),
    _rule(
        Intent.DISEASE_CURE_WAY,
        r"(怎么治|如何治|治疗方法|治疗方式|治疗方案|怎样治疗|怎么治疗|如何治疗|怎么调理)",
        {_D},
        83,
    ),
    _rule(
        Intent.DISEASE_EASY_GET,
        r"(哪些人|什么人|易感|高发|好发|人群|容易得|容易患)",
        {_D},
        82,
    ),
    _rule(
        Intent.DISEASE_NO_EAT,
        r"(不能吃|不可以吃|忌吃|忌食|忌口|不宜吃|不宜喝|避免吃|不适合吃|不能食用|不能喝|禁忌)",
        {_D},
        76,
    ),
    _rule(
        Intent.FOOD_NO_EAT_DISEASE,
        r"((不能|不宜|忌|避免|不应).{0,8}(哪些|什么).{0,4}(人|人群|疾病|病))",
        {_F},
        75,
    ),
    _rule(
        Intent.FOOD_NO_EAT_DISEASE,
        r"((哪些|什么|哪种|哪些人|什么人群).{0,10}(不能|不宜|不可以|不适合|不应|忌|避免|少吃|禁食)"
        r".{0,6}(吃|喝|食用|服用))",
        {_F},
        75,
    ),
    _rule(
        Intent.DISEASE_DO_EAT,
        r"(吃什么|喝什么|吃什么好|适合吃|推荐吃|可以吃|宜吃|饮食|食物|食谱|食疗)",
        {_D},
        74,
    ),
    _rule(Intent.DISEASE_PREVENT, r"(预防|怎么防|如何防|防止|避免)", {_D}, 72),
    _rule(Intent.DISEASE_CAUSE, r"(病因|原因|诱因|为什么|怎么引起|引起|怎么会得)", {_D}, 71),
    _rule(
        Intent.DEPARTMENT_DISEASE,
        r"(治什么|看什么|哪些(疾病|病)|什么病|相关(疾病|病症))",
        {_DEPT},
        70,
    ),
    _rule(
        Intent.FOOD_DO_EAT_DISEASE,
        r"(与.{0,8}(有关|相关)|对应|(?<!不)(能|可以).{0,6}(吃|食用)|(?<!不)适合)",
        {_F},
        66,
    ),
    _rule(
        Intent.DISEASE_DESC,
        r"(是什么|是什么病|介绍|简介|概述|定义|基本(信息|情况)|什么病|是一种什么)",
        {_D},
        60,
    ),
)

# 是否问到厂商，用于「药品→厂商」多跳
PRODUCER_PATTERN = re.compile(r"(厂家|厂商|生产厂家|生产商|哪个公司|制药厂)")


class IntentClassifier:
    """基于优先级规则的意图分类器。

    Attributes:
        _rules: 规则集合。
        _order: 预留的排序索引（当前实现未使用，保留兼容）。
    """

    def __init__(self, rules: tuple[Rule, ...] = RULES) -> None:
        """初始化分类器。

        Args:
            rules: 规则集合，测试可注入自定义规则。
        """
        self._rules = rules
        self._order = sorted(range(len(rules)), key=lambda i: (-rules[i].priority, i))

    def guard(self, text: str) -> Intent | None:
        """只做安全与寒暄拦截，不依赖实体链接。

        显式模式下仍然必须拦截非法请求与寒暄，但不能为此触发实体链接
        （否则 `rag` 模式会重新依赖 Neo4j）。本方法只跑两个正则。

        Args:
            text: 用户原始问题。

        Returns:
            `Intent.UNSAFE` / `Intent.SMALLTALK`，或 None 表示放行。
        """
        normalized = normalize_text(text)
        if UNSAFE_PATTERN.search(normalized):
            return Intent.UNSAFE
        if SMALLTALK_PATTERN.match(normalized):
            return Intent.SMALLTALK
        return None

    def classify(self, question: Question) -> Classification:
        """对问题做意图分类。

        流程：安全/寒暄拦截 → 特殊组合（食品搭配、多药同服）→ 规则匹配 →
        宜忌方向裁剪 → 多跳/文献信号 → 兜底默认意图。

        Args:
            question: 已完成实体链接的问题对象。

        Returns:
            含主意图、置信度、候选意图与信号的分类结果。
        """
        text = question.normalized or normalize_text(question.original)

        # 安全与寒暄优先级最高，不进入任何图谱/检索逻辑
        if UNSAFE_PATTERN.search(text):
            return Classification(Intent.UNSAFE, 1.0, signals={"reason": "unsafe_pattern"})
        if SMALLTALK_PATTERN.match(text):
            return Classification(Intent.SMALLTALK, 1.0)

        labels = {entity.label for entity in question.entities}
        foods = [entity for entity in question.entities if entity.label is _F]
        drugs = [entity for entity in question.entities if entity.label is _R]
        # 归一化会去掉句尾标点，多问句要在原文上数（含全角问号）
        multi_ask = question.original.count("?") + question.original.count("？") >= 2

        # 食品搭配/相克不在图谱里，交给文献检索，避免把“不能和什么一起吃”反向答成宜吃
        if FOOD_PAIRING_PATTERN.search(text) and (foods or _D in labels):
            return Classification(
                Intent.OPEN_QUESTION,
                0.55,
                signals={"needs_document": True, "food_pairing": True, "multi_ask": multi_ask},
            )
        if len(foods) >= 2 and TOGETHER_PATTERN.search(text):
            return Classification(
                Intent.OPEN_QUESTION,
                0.55,
                signals={"needs_document": True, "food_pairing": True, "multi_ask": multi_ask},
            )
        if len(drugs) >= 2 and DRUG_COMBO_PATTERN.search(text):
            return Classification(
                Intent.OPEN_QUESTION,
                0.55,
                signals={"needs_document": True, "drug_combo": True, "multi_ask": multi_ask},
            )

        matched = [rule for rule in self._rules if rule.matches(text, labels)]

        # 单一饮食方向时，去掉反方向的候选，避免「不能吃什么」被答成「宜吃」
        modality = food_modality(text)
        mixed_modality = mixed_food_modality(text)
        if not multi_ask and not mixed_modality:
            if modality == "no_eat":
                matched = [
                    r
                    for r in matched
                    if r.intent not in (Intent.DISEASE_DO_EAT, Intent.FOOD_DO_EAT_DISEASE)
                ]
            elif modality == "do_eat":
                matched = [
                    r
                    for r in matched
                    if r.intent not in (Intent.DISEASE_NO_EAT, Intent.FOOD_NO_EAT_DISEASE)
                ]
        # 问到药品时，饮食类意图会让位给用药意图
        if any(r.intent in (Intent.DISEASE_DRUG, Intent.DRUG_DISEASE) for r in matched):
            matched = [
                r
                for r in matched
                if r.intent not in (Intent.DISEASE_DO_EAT, Intent.DISEASE_NO_EAT)
            ]
        matched.sort(key=lambda r: -r.priority)

        signals: dict[str, Any] = {}
        if DOCUMENT_HINT_PATTERN.search(text):
            signals["needs_document"] = True
        if PRODUCER_PATTERN.search(text):
            signals["needs_producer"] = True
        if multi_ask:
            signals["multi_ask"] = True

        if matched:
            top = matched[0]
            strong = [r for r in matched if r.priority >= 70]
            # 两个及以上强意图并存时认为是多跳问题
            if len({r.intent for r in strong}) >= 2:
                signals["multi_hop"] = True
            if signals.get("needs_producer") and top.intent in (
                Intent.DISEASE_DRUG,
                Intent.DRUG_DISEASE,
            ):
                signals["multi_hop"] = True

            alternates = tuple(
                dict.fromkeys(r.intent for r in matched[1:] if r.intent is not top.intent)
            )
            if alternates:
                signals["alternates"] = [i.value for i in alternates[:3]]
            return Classification(top.intent, 0.9, alternates, signals)

        fallback = self._fallback(labels, text, leftover_text(text, question.entities))
        if fallback is not None:
            return Classification(fallback[0], fallback[1], signals=signals)
        return Classification(Intent.OPEN_QUESTION, 0.3, signals=signals)

    @staticmethod
    def _fallback(labels: set[EntityLabel], text: str, leftover: str) -> tuple[Intent, float] | None:
        """在没有规则命中时，按实体类型给出默认意图（需求 10.2）。

        「按实体类型猜」只在问句确实是在问这个实体时成立：用户只打「糖尿病」，给简介是对的；
        但「糖尿病适合什么运动」同样命中糖尿病实体，给简介就是答非所问。因此先看剥掉实体
        与语气词后还剩什么——剩下有内容就说明问的是别的事，交回文献检索，不猜。

        Args:
            labels: 已识别出的实体标签集合。
            text: 归一化后的问句。
            leftover: 剥掉实体与语气词后的剩余文本。

        Returns:
            (意图, 置信度)；无法判断时返回 None，由调用方转为开放式问题。
        """
        # 剩两个字符以上，说明问的不是这个实体的简介，不能拿简介敷衍
        if len(leftover) >= 2:
            return None
        if _D in labels:
            return Intent.DISEASE_DESC, 0.65
        if _S in labels:
            return Intent.SYMPTOM_DISEASE, 0.65
        if _F in labels:
            if food_modality(text) == "no_eat":
                return Intent.FOOD_NO_EAT_DISEASE, 0.6
            return Intent.FOOD_DO_EAT_DISEASE, 0.6
        if _R in labels:
            return Intent.DRUG_DISEASE, 0.6
        if _C in labels:
            return Intent.CHECK_DISEASE, 0.6
        if _DEPT in labels:
            return Intent.DEPARTMENT_DISEASE, 0.6
        if len(text) <= 3:
            return Intent.UNKNOWN, 0.2
        return None
