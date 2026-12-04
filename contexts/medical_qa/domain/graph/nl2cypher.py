"""NL2Cypher：把开放式/复杂问题转成只读 Cypher。

职责：
- 从 LLM 输出中提取 Cypher 文本，并强制通过只读校验与 LIMIT 约束。
- 校验失败即视为不可用，由调用方降级，绝不执行未校验语句。

主要定义：
- 常量：SCHEMA_PROMPT / 两条提取正则。
- 函数：extract_cypher（从自由文本提取语句）。
- 类：NL2Cypher（生成器）。
"""

from __future__ import annotations

import re
from typing import Sequence

from contexts.medical_qa.domain.errors import InvalidQueryError, LLMUnavailableError
from contexts.medical_qa.domain.graph.schema import MEDICAL_GRAPH_SCHEMA
from contexts.medical_qa.domain.graph.validator import prepare
from contexts.medical_qa.domain.model import GraphQuery
from contexts.medical_qa.domain.ports import LLMPort

# 提示词由结构声明生成：schema 只有一份真相（docs/08 §13.6）
SCHEMA_PROMPT = MEDICAL_GRAPH_SCHEMA.prompt()

_CODE_BLOCK = re.compile(r"```(?:cypher)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_CYPHER_START = re.compile(r"\b(MATCH|OPTIONAL\s+MATCH|WITH|RETURN|UNWIND)\b", re.IGNORECASE)
# 实体参数：$name（旧的单个）与 $name1…$nameK（多实体）
_ENTITY_PARAM = re.compile(r"\$name(\d*)")

# 一次最多注入几个实体参数：两个够做交集，三个够做「A 和 B 都伴 C」这类
MAX_ENTITIES = 3


def bind_entity_params(cypher: str, pool: Sequence[str]) -> dict[str, str]:
    """把语句里的 `$nameK` 绑定到本轮链接到的实体名。

    这同时就是参数白名单：模型写了没注入过的 `$name3` 会在这里被拒，
    不会带着空参数进数据库。

    Args:
        cypher: 已通过只读校验的语句。
        pool: 本轮可用的实体名，按链接顺序。

    Returns:
        参数名 → 实体名；兼容旧的单个 `$name`（取第一个实体）。

    Raises:
        InvalidQueryError: 用了实体参数但没有实体，或下标超出可用个数。
    """
    bound: dict[str, str] = {}
    for suffix in _ENTITY_PARAM.findall(cypher):
        key = f"name{suffix}"
        if not pool:
            raise InvalidQueryError(f"cypher uses ${key} but no entity was resolved")
        if suffix:
            index = int(suffix)
            if not 1 <= index <= len(pool):
                raise InvalidQueryError(
                    f"cypher uses ${key} but only {len(pool)} entities were resolved"
                )
            bound[key] = pool[index - 1]
        else:
            bound[key] = pool[0]
    return bound


def extract_cypher(text: str) -> str:
    """从 LLM 输出中提取 Cypher 语句。

    依次处理：Markdown 代码块 → 去掉「cypher」前缀 → 定位第一个 Cypher 子句 →
    只保留第一条语句。

    Args:
        text: LLM 原始输出。

    Returns:
        提取出的 Cypher 文本。

    Raises:
        InvalidQueryError: 输出为空。
    """
    if not text or not text.strip():
        raise InvalidQueryError("LLM returned empty cypher")
    match = _CODE_BLOCK.search(text)
    body = match.group(1) if match else text
    body = body.strip()
    if body.lower().startswith("cypher"):
        body = body[6:].strip()
    # 去掉“好的，查询如下：”之类的引导语，从第一个 Cypher 子句开始
    start = _CYPHER_START.search(body)
    if start:
        body = body[start.start() :]
    # 只取第一段语句，避免解释文字混入
    if ";" in body:
        body = body.split(";")[0]
    return body.strip()


class NL2Cypher:
    """基于 LLM 的只读 Cypher 生成器。

    Attributes:
        _llm: 大模型端口。
        _limit: 生成语句的行数上限。
        _timeout_s: 单次生成调用的超时（秒）。
    """

    def __init__(self, llm: LLMPort, limit: int = 20, timeout_s: float = 8.0) -> None:
        """初始化生成器。

        Args:
            llm: 大模型端口。
            limit: LIMIT 上限。
            timeout_s: 单次生成调用的超时秒数；超时即视为生成失败，由调用方降级。
        """
        self._llm = llm
        self._limit = limit
        self._timeout_s = timeout_s
        # 提示词里的行数上限跟着取数上限走，否则模型会自己写 LIMIT 20，
        # 把「取 30 条」白白缩成 20 条
        self._system = MEDICAL_GRAPH_SCHEMA.prompt(limit=limit)

    def generate(
        self,
        question: str,
        *,
        name: str | None = None,
        names: Sequence[str] = (),
        hint: str | None = None,
    ) -> GraphQuery:
        """为问题生成一条已校验的只读查询。

        Args:
            question: 用户问题。
            name: 单个实体名（旧调用方用），注入为 `$name`。
            names: 本轮链接到的全部实体名，注入为 `$name1…$nameK`（最多 3 个）。
            hint: 上一次失败的报错原文；重试时拼进提示词帮助模型自我修正。

        Returns:
            通过校验的 GraphQuery。

        Raises:
            LLMUnavailableError: 模型调用失败。
            InvalidQueryError: 输出无法解析、校验失败，或用了没注入过的实体参数。
        """
        pool = [item for item in names if item] if names else ([name] if name else [])
        user = f"问题：{question}"
        if pool:
            listed = "；".join(
                f"$name{index + 1} = {value}" for index, value in enumerate(pool[:MAX_ENTITIES])
            )
            user += f"\n可用的实体名参数：{listed}"
        if hint:
            user += f"\n\n上一次生成的查询被拒绝，原因：{hint}\n请修正后重新只输出一段 Cypher。"
        try:
            raw = self._llm.complete(
                self._system, user, temperature=0.0, timeout_s=self._timeout_s
            )
        except Exception as exc:  # LLM 适配器应抛 LLMUnavailable，这里兜底
            raise LLMUnavailableError("nl2cypher llm call failed", cause=exc) from exc

        cypher = prepare(extract_cypher(raw), limit=self._limit)
        params: dict[str, object] = {"limit": self._limit}
        params.update(bind_entity_params(cypher, pool))
        return GraphQuery(cypher=cypher, params=params, intent="NL2CYPHER")
