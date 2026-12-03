"""图谱结构声明：标签、关系与属性的单一真源。

职责：
- 声明当前医疗图谱的结构（7 类节点 / 10 类关系 / Disease 的 9 个属性）。
- 生成 NL2Cypher 的 system prompt（`prompt()`）。
- 与运行时自省结果比对，报告漂移（`drift()`）。

主要定义：
- 数据类：GraphSchemaSpec。
- 常量：MEDICAL_GRAPH_SCHEMA。

设计取舍（docs/08 §5.3、§13.6）：
- 以静态声明为准：提示词必须稳定，否则同一个问题每次生成的查询形态都不一样，
  评测与灰度样本都不可比。
- 运行时自省只用于「漂移告警」：库结构变了就记一行日志，不阻断问答。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from contexts.medical_qa.domain.model import GraphSchema

# NL2Cypher 的行为约束：只读、参数化、必须带 LIMIT 与 AS name
_RULES = """规则：
1. 只允许 MATCH / OPTIONAL MATCH / WHERE / WITH / RETURN / ORDER BY / LIMIT，禁止任何写操作。
2. 用户提到的实体名用参数 $name 传入，不要拼字符串。
3. 必须包含 LIMIT，最多 20。
4. RETURN 里返回的名称统一写成 `AS name`，便于程序读取。
5. 只输出一段 Cypher，不要解释，不要 Markdown。"""


@dataclass(frozen=True, slots=True)
class GraphSchemaSpec:
    """图谱结构声明。

    Attributes:
        node_properties: 节点标签 → 可查询属性（含展示用的「(列表)」标注）。
        relation_edges: (主体标签, 关系, 客体标签)，顺序即提示词顺序。
    """

    node_properties: Mapping[str, tuple[str, ...]]
    relation_edges: tuple[tuple[str, str, str], ...]

    @property
    def labels(self) -> tuple[str, ...]:
        """返回全部节点标签。

        Returns:
            标签元组，顺序与声明一致。
        """
        return tuple(self.node_properties)

    @property
    def relations(self) -> tuple[str, ...]:
        """返回全部关系类型（去重、保序）。

        Returns:
            关系名元组。
        """
        return tuple(dict.fromkeys(relation for _, relation, _ in self.relation_edges))

    def prompt(self) -> str:
        """生成 NL2Cypher 的 system prompt。

        Returns:
            含节点属性、关系方向与输出规则的中文提示词。
        """
        nodes = "\n".join(
            f"- {label}: {', '.join(properties)}" for label, properties in self.node_properties.items()
        )
        edges = "\n".join(
            f"- ({subject})-[:{relation}]->({obj})" for subject, relation, obj in self.relation_edges
        )
        return (
            "你是 Neo4j Cypher 专家。数据库是医疗健康知识图谱，只读。\n\n"
            f"节点标签与属性：\n{nodes}\n\n"
            f"关系（箭头方向固定）：\n{edges}\n\n"
            f"{_RULES}\n"
        )

    def drift(self, actual: GraphSchema) -> tuple[str, ...]:
        """比对声明与运行时自省结果。

        Args:
            actual: 运行时读到的结构快照；标签为空表示结构未知，此时不报漂移。

        Returns:
            缺失的标签/关系描述列表，形如 ``label:Producer``、``relation:drugs_of``。
        """
        if not actual.labels:
            return ()
        problems: list[str] = []
        problems.extend(
            f"label:{label}" for label in self.labels if label not in actual.labels
        )
        problems.extend(
            f"relation:{relation}"
            for relation in self.relations
            if relation not in actual.relations
        )
        return tuple(problems)


MEDICAL_GRAPH_SCHEMA = GraphSchemaSpec(
    node_properties={
        "Disease": (
            "name",
            "desc",
            "cause",
            "prevent",
            "cure_lasttime",
            "cure_way(列表)",
            "cure_prob",
            "easy_get",
            "cure_department(列表)",
        ),
        "Symptom": ("name",),
        "Drug": ("name",),
        "Food": ("name",),
        "Check": ("name",),
        "Department": ("name",),
        "Producer": ("name",),
    },
    relation_edges=(
        ("Disease", "has_symptom", "Symptom"),
        ("Disease", "acompany_with", "Disease"),
        ("Disease", "do_eat", "Food"),
        ("Disease", "no_eat", "Food"),
        ("Disease", "recommand_eat", "Food"),
        ("Disease", "recommand_drug", "Drug"),
        ("Disease", "command_drug", "Drug"),
        ("Disease", "need_check", "Check"),
        ("Disease", "belongs_to", "Department"),
        ("Drug", "drugs_of", "Producer"),
    ),
)
