"""事实护栏（按《大健康项目开发指导（第 2 版）》§13.1 实现）。

职责：
- 答案输出前，用**另一次模型调用**核查「关键医学陈述是否都能在参考上下文中找到依据」。
- 只降级、不阻塞：没有上下文、模型不可用、JSON 解析失败一律放行。

主要定义：
- 常量：FACT_CHECK_SYSTEM / FACT_CHECK_USER / UNSUPPORTED_NOTE。
- 数据类：GuardrailVerdict。
- 类：FactGuardrail。

为什么单独再调一次模型（指导 §13.1 的思考 2）：
模型在同一轮里既当答题者又当裁判，会给自己刚写的内容找理由（self-verification
bias）。拆成第二次调用，它面对的是「一段声明 + 一段证据」，没有维护己方答案的包袱。

与旧实现的关系：原来的 `fact_guard.check_grounding` 用中文二元组覆盖率判断，
改写成「换个说法」就会漏判；这里按指导的版本换成模型核查，二元组那一套已删除。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from contexts.medical_qa.domain.ports import LLMPort

FACT_CHECK_SYSTEM = (
    "你是一个严格的医学事实核查员。你的唯一任务是判断「待核查答案」中的关键医学陈述"
    "是否都能在「参考上下文」中找到依据，从而防止模型编造不真实的信息。"
)

FACT_CHECK_USER = """请核查下面答案的事实性。
<参考上下文>
{context}
</参考上下文>

<待核查答案>
{answer}
</待核查答案>

要求：
1. 提取答案中所有关键的事实性陈述（疾病名称、症状、病因、治疗方式、药品、就诊科室、检查项目、预防措施等）。
2. 逐条判断是否能在参考上下文中找到依据。
3. 只输出一个 JSON 对象，不要输出任何多余文字，格式如下：
{{"grounded": true 或 false, "unsupported": ["无依据的陈述1", "无依据的陈述2"], "reason": "一句话说明"}}
"""

UNSUPPORTED_NOTE = "回答中有部分内容未能在现有资料中直接核实，请谨慎参考。"

_FENCE = re.compile(r"^```(?:json)?|```$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class GuardrailVerdict:
    """一次事实核查的结论。

    Attributes:
        grounded: 是否全部有依据；核查失败时按「放行」处理，为 True。
        unsupported: 判定为无依据的陈述。
        reason: 一句话说明，可直接进 notes。
        raw: 模型原始输出，排查用。
    """

    grounded: bool = True
    unsupported: tuple[str, ...] = ()
    reason: str = ""
    raw: str = ""

    @property
    def note(self) -> str | None:
        """需要提示用户时返回一句中文，否则 None。

        Returns:
            未通过核查时返回标准提示话术。
        """
        return None if self.grounded else UNSUPPORTED_NOTE

    @property
    def covered_ratio(self) -> float:
        """与旧接口对齐的覆盖率占位（1.0 表示未发现无依据陈述）。

        Returns:
            0.0 或 1.0。
        """
        return 1.0 if self.grounded else 0.0


class FactGuardrail:
    """基于上下文核查答案是否可被支持。

    Attributes:
        _llm: 大模型端口；None 时不做核查（直接放行）。
    """

    def __init__(self, llm: LLMPort | None = None) -> None:
        """保存模型端口。

        Args:
            llm: 大模型端口；None 表示未配置模型，核查直接放行。
        """
        self._llm = llm

    def check(self, answer: str, context: str) -> GuardrailVerdict:
        """核查答案是否有据可依。

        Args:
            answer: 待核查的回答正文。
            context: 参考上下文（图谱事实或文献原文，多段用换行拼接）。

        Returns:
            核查结论；任何失败都降级为「放行」，从不抛异常。
        """
        if not context or not answer or self._llm is None:
            return GuardrailVerdict(reason="无参考上下文或未配置模型，跳过核查")

        raw = ""
        try:
            raw = self._llm.complete(
                FACT_CHECK_SYSTEM,
                FACT_CHECK_USER.format(context=context, answer=answer),
                temperature=0.0,
            )
            parsed = _parse_verdict(raw)
            return GuardrailVerdict(
                grounded=bool(parsed.get("grounded", True)),
                unsupported=tuple(str(item) for item in (parsed.get("unsupported") or [])),
                reason=str(parsed.get("reason", "")),
                raw=raw,
            )
        except Exception as exc:  # 护栏只降级、不阻塞
            return GuardrailVerdict(reason=f"核查解析失败，跳过（{type(exc).__name__}）", raw=raw)


def _parse_verdict(raw: str) -> dict[str, Any]:
    """从模型输出里解析 JSON 结论。

    Args:
        raw: 模型原始输出，可能带 markdown 代码块。

    Returns:
        解析出的字典。

    Raises:
        ValueError: 输出不是合法 JSON 对象。
    """
    text = _FENCE.sub("", (raw or "").strip()).strip()
    if not text:
        raise ValueError("empty verdict")
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("verdict must be an object")
    return parsed
