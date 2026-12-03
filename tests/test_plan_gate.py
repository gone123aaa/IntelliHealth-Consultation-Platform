"""EXPLAIN 计划检查：只验语法不够，漏标签的语句也要拦。

`EXPLAIN` 会返回执行计划但不执行语句，计划里出现 `AllNodesScan` /
`CartesianProduct` 说明这条只读查询会先把整个标签扫一遍或做笛卡尔积。
服务端返回的算子名带数据库后缀（`AllNodesScan@test`），必须先剥掉再比对。
"""

from __future__ import annotations

from contexts.medical_qa.infrastructure.neo4j_graph import (
    FORBIDDEN_PLAN_OPERATORS,
    plan_operators,
)


def test_plan_operators_collects_nested_nodes():
    plan = {
        "operatorType": "ProduceResults@test",
        "children": [
            {
                "operatorType": "Filter@test",
                "children": [
                    {
                        "operatorType": "Expand(All)@test",
                        "children": [{"operatorType": "AllNodesScan@test"}],
                    }
                ],
            }
        ],
    }
    assert plan_operators(plan) == {
        "ProduceResults",
        "Filter",
        "Expand(All)",
        "AllNodesScan",
    }


def test_database_suffix_is_stripped():
    # 真实服务端返回的就是带 @库名 的形式，不剥后缀白名单永远匹配不上
    assert plan_operators({"operatorType": "CartesianProduct@test"}) == {"CartesianProduct"}


def test_missing_plan_returns_empty_set():
    assert plan_operators(None) == set()


def test_all_nodes_scan_is_forbidden():
    plan = {
        "operatorType": "ProduceResults@test",
        "children": [{"operatorType": "AllNodesScan@test"}],
    }
    assert plan_operators(plan) & FORBIDDEN_PLAN_OPERATORS == {"AllNodesScan"}


def test_cartesian_product_is_forbidden():
    plan = {
        "operatorType": "ProduceResults@test",
        "children": [
            {"operatorType": "CartesianProduct@test", "children": [{"operatorType": "NodeByLabelScan@test"}]}
        ],
    }
    assert plan_operators(plan) & FORBIDDEN_PLAN_OPERATORS == {"CartesianProduct"}


def test_indexed_plan_is_allowed():
    plan = {
        "operatorType": "ProduceResults@test",
        "children": [
            {
                "operatorType": "Expand(All)@test",
                "children": [{"operatorType": "NodeIndexSeek@test"}],
            }
        ],
    }
    assert plan_operators(plan) & FORBIDDEN_PLAN_OPERATORS == set()

