"""维护脚本：用 ``medical.json`` 的 ``drug_detail`` 重建「药品-厂商」数据。

职责：
- 读取 medical.json 的 drug_detail 与图谱中已有 Drug 名称，解析出 (药品, 厂商)。
- 幂等地重建 Producer 节点与 drugs_of 关系，并给出修复前后统计。
- 支持 dry-run：只解析与统计，不写图谱。

主要定义：
- 常量：RELATION_NAME / SAMPLE_DRUGS。
- 数据类：RepairReport。
- 函数：iter_drug_details / repair_producers 及若干 Cypher 助手。

修复背景：原始导入脚本把 ``drug_detail`` 里括号前的字符串当成了厂商、括号内
当成了药品，导致 ``drugs_of`` 关系全部是 ``Drug -> 同名 Producer`` 的自引用。
本模块按真实数据格式重新解析，并重建关系::

    Drug-[:drugs_of {name: '药品厂商'}]->Producer

只写入图谱中已存在的 Drug 名称，不新增药品节点。运行前可加 ``--dry-run``
先看统计；重复运行会先清空旧的 Producer/drugs_of 再重建，因此是幂等的。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from contexts.medical_qa.domain.graph.producers import (
    ProducerParseResult,
    parse_drug_details,
)
from contexts.medical_qa.infrastructure.config import Settings

logger = logging.getLogger(__name__)

RELATION_NAME = "药品厂商"
SAMPLE_DRUGS = (
    "阿莫西林胶囊",
    "感冒灵颗粒",
    "黄连上清丸",
    "布洛芬缓释胶囊",
    "藿香正气水",
)


@dataclass(slots=True)
class RepairReport:
    """一次厂商数据修复的统计报告。

    Attributes:
        medical_json: 数据源路径。
        dry_run: 是否为试运行。
        total_entries: drug_detail 条目总数。
        matched_entries: 成功解析条目数。
        skipped_entries: 跳过条目数。
        pairs: 解析出的关系条数。
        producers: 去重厂商数。
        drugs: 解析出的药品数。
        before_relations: 修复前 drugs_of 关系数。
        before_self_relations: 修复前自引用关系数。
        before_producer_nodes: 修复前 Producer 节点数。
        before_orphan_producers: 修复前孤儿 Producer 数。
        after_relations: 修复后关系数（dry-run 为 None）。
        after_self_relations: 修复后自引用数。
        after_producer_nodes: 修复后 Producer 节点数。
        after_orphan_producers: 修复后孤儿数。
        samples: 抽样药品的厂商列表。
    """

    medical_json: str
    dry_run: bool
    total_entries: int = 0
    matched_entries: int = 0
    skipped_entries: int = 0
    pairs: int = 0
    producers: int = 0
    drugs: int = 0
    # 修复前
    before_relations: int = 0
    before_self_relations: int = 0
    before_producer_nodes: int = 0
    before_orphan_producers: int = 0
    # 修复后（dry-run 时为空）
    after_relations: int | None = None
    after_self_relations: int | None = None
    after_producer_nodes: int | None = None
    after_orphan_producers: int | None = None
    samples: dict[str, list[str]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """转换为可序列化字典（不含报告时省略 after 段）。

        Returns:
            含解析统计、修复前后统计与抽样结果的字典。
        """
        data = {
            "medical_json": self.medical_json,
            "dry_run": self.dry_run,
            "total_entries": self.total_entries,
            "matched_entries": self.matched_entries,
            "skipped_entries": self.skipped_entries,
            "pairs": self.pairs,
            "producers": self.producers,
            "drugs": self.drugs,
            "before": {
                "relations": self.before_relations,
                "self_relations": self.before_self_relations,
                "producer_nodes": self.before_producer_nodes,
                "orphan_producers": self.before_orphan_producers,
            },
            "samples": self.samples,
        }
        if self.after_relations is not None:
            data["after"] = {
                "relations": self.after_relations,
                "self_relations": self.after_self_relations,
                "producer_nodes": self.after_producer_nodes,
                "orphan_producers": self.after_orphan_producers,
            }
        return data

    def as_text(self) -> str:
        """转换为适合终端阅读的多行文本。

        Returns:
            含解析与修复前后统计的文本报告。
        """
        lines = [
            f"厂商数据修复（{'dry-run，未写入' if self.dry_run else '已写入'}）",
            f"来源：{self.medical_json}",
            (
                f"drug_detail 条目：{self.total_entries}，成功解析：{self.matched_entries}，"
                f"跳过：{self.skipped_entries}"
            ),
            f"解析结果：{self.drugs} 个药品 / {self.producers} 个厂商 / {self.pairs} 条关系",
            (
                "修复前：drugs_of 关系 "
                f"{self.before_relations}（自引用 {self.before_self_relations}），"
                f"Producer 节点 {self.before_producer_nodes}（孤儿 {self.before_orphan_producers}）"
            ),
        ]
        if self.after_relations is not None:
            lines.append(
                "修复后：drugs_of 关系 "
                f"{self.after_relations}（自引用 {self.after_self_relations}），"
                f"Producer 节点 {self.after_producer_nodes}（孤儿 {self.after_orphan_producers}）"
            )
        if self.samples:
            lines.append("样例：")
            for drug, producers in self.samples.items():
                lines.append(f"  {drug}：{'、'.join(producers) if producers else '（无）'}")
        return "\n".join(lines)


def iter_drug_details(path: str | Path) -> Iterable[str]:
    """逐行读取 medical.json，产出所有 drug_detail 记录。

    Args:
        path: medical.json 路径（每行一个 JSON 对象）。

    Yields:
        每条 drug_detail 字符串。

    Raises:
        ValueError: 某行不是合法 JSON。
    """
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"medical.json 第 {line_no} 行不是合法 JSON") from exc
            details = data.get("drug_detail") if isinstance(data, dict) else None
            if not details:
                continue
            for item in details:
                if isinstance(item, str) and item.strip():
                    yield item


def _make_driver(settings: Settings):
    """创建 Neo4j 驱动（本脚本需要写权限）。

    Args:
        settings: 运行配置。

    Returns:
        Neo4j Driver。
    """
    from neo4j import GraphDatabase

    return GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(
            settings.neo4j_user,
            settings.neo4j_password.get_secret_value(),
        ),
        connection_timeout=settings.neo4j_timeout_s,
    )


def _scalar(session, cypher: str, **params: Any) -> int:
    """执行只返回单个整数的 Cypher。

    Args:
        session: Neo4j 会话。
        cypher: 查询语句。
        **params: 查询参数。

    Returns:
        第一行第一列的整数；无结果返回 0。
    """
    record = session.run(cypher, **params).single()
    return int(record[0]) if record else 0


def _read_before(session) -> tuple[int, int, int, int]:
    """统计修复前的数据形态。

    Args:
        session: Neo4j 会话。

    Returns:
        (关系数, 自引用数, Producer 节点数, 孤儿 Producer 数)。
    """
    return (
        _scalar(session, "MATCH ()-[r:drugs_of]->() RETURN count(r)"),
        _scalar(
            session,
            "MATCH (d:Drug)-[:drugs_of]->(p:Producer) WHERE d.name = p.name RETURN count(*)",
        ),
        _scalar(session, "MATCH (p:Producer) RETURN count(p)"),
        _scalar(
            session,
            "MATCH (p:Producer) WHERE NOT (p)<-[:drugs_of]-() RETURN count(p)",
        ),
    )


def _clear_old(session, batch_size: int) -> None:
    """分批删除旧的 drugs_of 关系与 Producer 节点。

    Args:
        session: Neo4j 会话。
        batch_size: 单批删除条数。
    """
    while True:
        deleted = _scalar(
            session,
            "MATCH ()-[r:drugs_of]->() WITH r LIMIT $batch DELETE r RETURN count(*)",
            batch=max(1, batch_size),
        )
        if deleted == 0:
            break
    while True:
        deleted = _scalar(
            session,
            "MATCH (p:Producer) WITH p LIMIT $batch DETACH DELETE p RETURN count(*)",
            batch=max(1, batch_size),
        )
        if deleted == 0:
            break


def _ensure_schema(session) -> None:
    """创建唯一约束与索引，加速后续 MERGE。

    Args:
        session: Neo4j 会话。
    """
    # MERGE 大(约 1.7 万条关系)时，唯一约束能避免逐条全表扫描
    session.run(
        "CREATE CONSTRAINT xinglin_producer_name IF NOT EXISTS "
        "FOR (p:Producer) REQUIRE p.name IS UNIQUE"
    ).consume()
    session.run(
        "CREATE INDEX xinglin_drug_name IF NOT EXISTS FOR (d:Drug) ON (d.name)"
    ).consume()


def _load_rows(session, rows: list[dict[str, str]], batch_size: int) -> None:
    """分批写入「药品-厂商」关系。

    Args:
        session: Neo4j 会话。
        rows: [{drug, producer}] 列表。
        batch_size: 单批写入条数。
    """
    batch = max(1, batch_size)
    for start in range(0, len(rows), batch):
        chunk = rows[start : start + batch]
        session.run(
            "UNWIND $rows AS row "
            "MATCH (d:Drug {name: row.drug}) "
            "MERGE (p:Producer {name: row.producer}) "
            "MERGE (d)-[r:drugs_of]->(p) "
            "SET r.name = $relation_name",
            rows=chunk,
            relation_name=RELATION_NAME,
        ).consume()


def _sample_producers(session, drug: str, limit: int = 10) -> list[str]:
    """读取某个药品的厂商样例。

    Args:
        session: Neo4j 会话。
        drug: 药品名。
        limit: 最多返回条数。

    Returns:
        厂商名列表（按名称排序）。
    """
    records = session.run(
        "MATCH (d:Drug {name: $name})-[:drugs_of]->(p:Producer) "
        "RETURN p.name AS name ORDER BY name LIMIT $limit",
        name=drug,
        limit=limit,
    )
    return [str(record["name"]) for record in records]


def repair_producers(
    settings: Settings,
    medical_json: str | Path,
    *,
    dry_run: bool = False,
    batch_size: int = 1000,
) -> RepairReport:
    """解析 drug_detail 并重建「药品-厂商」数据。

    Args:
        settings: 运行配置。
        medical_json: medical.json 路径。
        dry_run: 为 True 时只解析与统计，不写图谱。
        batch_size: 写入/删除批大小。

    Returns:
        修复报告。

    Raises:
        FileNotFoundError: medical.json 不存在。
    """
    path = Path(medical_json)
    if not path.exists():
        raise FileNotFoundError(f"medical.json 不存在：{path}")

    driver = _make_driver(settings)
    try:
        with driver.session(database=settings.neo4j_database) as session:
            # 只用图谱里已有的药品名做匹配，避免新增药品节点
            drug_names = [
                str(record["name"]).strip()
                for record in session.run("MATCH (d:Drug) RETURN d.name AS name")
                if record["name"] is not None and str(record["name"]).strip()
            ]
            before = _read_before(session)

        parsed: ProducerParseResult = parse_drug_details(
            iter_drug_details(path), drug_names
        )
        rows = [
            {"drug": drug, "producer": producer}
            for drug in sorted(parsed.mapping)
            for producer in sorted(parsed.mapping[drug])
        ]
        report = RepairReport(
            medical_json=str(path),
            dry_run=dry_run,
            total_entries=parsed.total_entries,
            matched_entries=parsed.matched_entries,
            skipped_entries=parsed.skipped_entries,
            pairs=parsed.pair_count,
            producers=parsed.producer_count,
            drugs=parsed.drug_count,
            before_relations=before[0],
            before_self_relations=before[1],
            before_producer_nodes=before[2],
            before_orphan_producers=before[3],
            samples={
                drug: sorted(parsed.mapping.get(drug, ()))[:10]
                for drug in SAMPLE_DRUGS
            },
        )

        if dry_run:
            return report

        logger.info("rebuilding producers: %s rows", len(rows))
        with driver.session(database=settings.neo4j_database) as session:
            _clear_old(session, batch_size)
            _ensure_schema(session)
            _load_rows(session, rows, batch_size)

        with driver.session(database=settings.neo4j_database) as session:
            after = _read_before(session)
            report.after_relations = after[0]
            report.after_self_relations = after[1]
            report.after_producer_nodes = after[2]
            report.after_orphan_producers = after[3]
            report.samples = {
                drug: _sample_producers(session, drug)
                for drug in SAMPLE_DRUGS
            }
        return report
    finally:
        driver.close()
