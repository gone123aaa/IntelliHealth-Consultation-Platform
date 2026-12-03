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

from contexts.medical_qa.domain.errors import InvalidQueryError, LLMUnavailableError
from contexts.medical_qa.domain.graph.validator import prepare
from contexts.medical_qa.domain.model import GraphQuery
from contexts.medical_qa.domain.ports import LLMPort

# 提示词包含完整图谱 schema，并要求只输出 MATCH...RETURN
SCHEMA_PROMPT = """你是 Neo4j Cypher 专家。数据库是医疗健康知识图谱，只读。

节点标签与属性：
- Disease: name, desc, cause, prevent, cure_lasttime, cure_way(列表), cure_prob, easy_get, cure_department(列表)
- Symptom: name
- Drug: name
- Food: name
- Check: name
- Department: name
- Producer: name

关系（箭头方向固定）：
- (Disease)-[:has_symptom]->(Symptom)
- (Disease)-[:acompany_with]->(Disease)
- (Disease)-[:do_eat]->(Food)
- (Disease)-[:no_eat]->(Food)
- (Disease)-[:recommand_eat]->(Food)
- (Disease)-[:recommand_drug]->(Drug)
- (Disease)-[:command_drug]->(Drug)
- (Disease)-[:need_check]->(Check)
- (Disease)-[:belongs_to]->(Department)
- (Drug)-[:drugs_of]->(Producer)

规则：
1. 只允许 MATCH / OPTIONAL MATCH / WHERE / WITH / RETURN / ORDER BY / LIMIT，禁止任何写操作。
2. 用户提到的实体名用参数 $name 传入，不要拼字符串。
3. 必须包含 LIMIT，最多 20。
4. RETURN 里返回的名称统一写成 `AS name`，便于程序读取。
5. 只输出一段 Cypher，不要解释，不要 Markdown。
"""

_CODE_BLOCK = re.compile(r"```(?:cypher)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_CYPHER_START = re.compile(r"\b(MATCH|OPTIONAL\s+MATCH|WITH|RETURN|UNWIND)\b", re.IGNORECASE)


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
    """

    def __init__(self, llm: LLMPort, limit: int = 20) -> None:
        """初始化生成器。

        Args:
            llm: 大模型端口。
            limit: LIMIT 上限。
        """
        self._llm = llm
        self._limit = limit

    def generate(
        self,
        question: str,
        *,
        name: str | None = None,
        hint: str | None = None,
    ) -> GraphQuery:
        """为问题生成一条已校验的只读查询。

        Args:
            question: 用户问题。
            name: 可选的实体名，注入为 $name 参数。
            hint: 上一次失败的报错原文；重试时拼进提示词帮助模型自我修正。

        Returns:
            通过校验的 GraphQuery。

        Raises:
            LLMUnavailableError: 模型调用失败。
            InvalidQueryError: 输出无法解析、校验失败，或使用了 $name 却未提供实体名。
        """
        user = f"问题：{question}"
        if name:
            user += f"\n可用的实体名参数 $name = {name}"
        if hint:
            user += f"\n\n上一次生成的查询被拒绝，原因：{hint}\n请修正后重新只输出一段 Cypher。"
        try:
            raw = self._llm.complete(SCHEMA_PROMPT, user, temperature=0.0)
        except Exception as exc:  # LLM 适配器应抛 LLMUnavailable，这里兜底
            raise LLMUnavailableError("nl2cypher llm call failed", cause=exc) from exc

        cypher = prepare(extract_cypher(raw), limit=self._limit)
        params: dict[str, object] = {"limit": self._limit}
        if "$name" in cypher:
            if not name:
                raise InvalidQueryError("cypher uses $name but no entity was resolved")
            params["name"] = name
        return GraphQuery(cypher=cypher, params=params, intent="NL2CYPHER")
