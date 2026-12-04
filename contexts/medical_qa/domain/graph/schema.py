"""图谱结构声明：标签、关系与属性的单一真源。

职责：
- 声明当前医疗图谱的结构（7 类节点 / 10 类关系 / Disease 的 9 个属性）。
- 生成 NL2Cypher 的 system prompt（`prompt()`）。
- 与运行时自省结果比对，报告漂移（`drift()`）。

主要定义：
- 数据类：GraphSchemaSpec。
- 类：DriftTracker（只报新出现的漂移）。
- 常量：MEDICAL_GRAPH_SCHEMA。

设计取舍（docs/08 §5.3、§13.6）：
- 以静态声明为准：提示词必须稳定，否则同一个问题每次生成的查询形态都不一样，
  评测与灰度样本都不可比。
- 运行时自省只用于「漂移告警」：库结构变了就记一行日志，不阻断问答。
- 标签、关系、属性名三类都比，属性只到「全局属性键」级别：`db.propertyKeys`
  不区分标签，能发现改名与删除，不能证明某个属性仍挂在某个标签上。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from contexts.medical_qa.domain.model import GraphSchema

# NL2Cypher 的行为约束：只读、字面量、必须带 LIMIT 与 AS name
_RULES = """规则：
1. 只允许 MATCH / OPTIONAL MATCH / WHERE / WITH / RETURN / ORDER BY / LIMIT，禁止任何写操作。
2. 实体名直接写成字符串字面量，用单引号、写在节点的大括号里：`(s:Symptom {{name:'腹痛'}})`。不要用 $ 参数，不要拼接字符串。
3. 必须包含 LIMIT，最多 {limit} 条。
4. RETURN 里返回的名称统一写成 `AS name`，便于程序读取。
5. 只输出一段 Cypher，不要解释，不要 Markdown。
6. 问题里有两个实体要求「同时满足」时，把它们写成同一个 MATCH 里的两个模式、共享同一个变量（交集）：
   MATCH (d:Disease)-[:has_symptom]->(s1:Symptom {{name:'腹痛'}}), (d)-[:has_symptom]->(s2:Symptom {{name:'发烧'}})
   RETURN DISTINCT d.name AS name LIMIT 30
   不要写成两个互不相干的 MATCH（那是在罗列，不是交集）。"""

# 声明里给模型看的「(列表)」标注，比对属性名时要剥掉
_LIST_SUFFIX = "(列表)"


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

    @property
    def properties(self) -> tuple[str, ...]:
        """返回全部属性名（去重、保序、去掉「(列表)」标注）。

        Returns:
            属性名元组。
        """
        names: list[str] = []
        for declared in self.node_properties.values():
            for name in declared:
                bare = name.replace(_LIST_SUFFIX, "")
                if bare not in names:
                    names.append(bare)
        return tuple(names)

    @property
    def property_map(self) -> Mapping[str, tuple[str, ...]]:
        """按标签返回允许的属性名（已去掉「(列表)」标注）。

        执行前验证要用它判断 `d.xxx` 里的属性是否属于 Disease。

        Returns:
            标签 → 属性名元组。
        """
        return {
            label: tuple(name.replace(_LIST_SUFFIX, "") for name in names)
            for label, names in self.node_properties.items()
        }

    def prompt(self, limit: int = 20) -> str:
        """生成 NL2Cypher 的 system prompt。

        Args:
            limit: 提示词里允许的行数上限，与调用方的取数上限保持一致。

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
            f"{_RULES.format(limit=max(1, int(limit)))}\n"
        )

    def drift(self, actual: GraphSchema) -> tuple[str, ...]:
        """比对声明与运行时自省结果。

        三类都比：标签、关系、属性名。属性是「全局属性键」级别的比对——库里
        `db.propertyKeys` 不区分标签，只能证明这个键还存在，不能证明它仍挂在
        `Disease` 上；够用来发现改名与删除。

        Args:
            actual: 运行时读到的结构快照。标签为空表示结构未知；属性为空表示
                「不校验属性」（`GraphSchema` 的既有语义），两种都跳过对应比对。

        Returns:
            缺失项描述，形如 ``label:Producer``、``relation:drugs_of``、
            ``property:cure_prob``。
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
        if actual.properties:
            problems.extend(
                f"property:{name}"
                for name in self.properties
                if name not in actual.properties
            )
        return tuple(problems)


class DriftTracker:
    """记录上一次报告的漂移，只把「这一轮新出现的」交出来。

    用替换语义而不是累加：漂移消失后再次出现时应该重新报警（比如图谱重建
    后又丢了一次 `Producer`），累加集合会把第二次吞掉。
    """

    def __init__(self) -> None:
        """初始状态下没有任何已报告的漂移。"""
        self._seen: frozenset[str] = frozenset()

    def fresh(self, drift: tuple[str, ...]) -> tuple[str, ...]:
        """更新已报告集合并返回新出现的漂移项。

        Args:
            drift: 本轮比对结果。

        Returns:
            上一轮没有、这一轮出现的项，已排序。
        """
        current = frozenset(drift)
        fresh = tuple(sorted(current - self._seen))
        self._seen = current
        return fresh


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
