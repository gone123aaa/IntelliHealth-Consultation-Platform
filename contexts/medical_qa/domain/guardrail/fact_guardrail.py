"""事实护栏（按《大健康项目开发指导（第 2 版）》§13.1 实现）。

职责：
- 答案输出前，用**另一次模型调用**核查「需要有资料依据的具体医学事实」能否在参考上下文中找到依据。
- 判据：模型列出的「无依据陈述」非空，**或**它把结论直接判成 false，任一成立就拦。
  两个信号取「或」，是为了不给「只改布尔」「只给列表」这两种偷懒输出留漏网。
- 三种结局分开处理：**拦**（有编造，答案不予展示）、**放行**（没有编造）、
  **核查失败**（放行，但必须让上层把「本次未完成核对」写进 notes，不许静默）。

主要定义：
- 常量：FACT_CHECK_SYSTEM / FACT_CHECK_USER / BLOCKED_TEXT / FAILURE_NOTE。
- 数据类：GuardrailVerdict。
- 类：FactGuardrail。

为什么单独再调一次模型（指导 §13.1 的思考 2）：
模型在同一轮里既当答题者又当裁判，会给自己刚写的内容找理由（self-verification
bias）。拆成第二次调用，它面对的是「一段声明 + 一段证据」，没有维护己方答案的包袱。

为什么不核「不需要举证的话」：
实测（2026-12-04，20 题）里，护栏曾把「成人用药需结合血压水平…请遵医嘱」这类
免责话术列成「无依据」——任何上下文都不可能给这句话提供依据，因为它本来就不需要。
把这类句子算进判据会稳定误伤，所以 `FACT_CHECK_USER` 第 3 条明确把它们排除在外：
只核药名、剂量、疗程、给药途径、诊断结论、手术、禁忌、数值阈值与疾病关系。

处置权不在这一层：本模块只给结论（`blocked` / `failure_note`），
「拦了之后给用户看什么」由各用例决定（见 `rag_service` / `hybrid_executor` / `agent`）。
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from contexts.medical_qa.domain.ports import LLMPort

logger = logging.getLogger(__name__)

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
1. 只提取「需要有资料依据的具体医学事实」：药品名称、剂量、疗程、给药途径、诊断结论、
   手术、禁忌、数值阈值，以及疾病与症状／病因／检查／并发症的对应关系。
2. 逐条判断这些陈述能否在参考上下文中找到依据，把找不到依据的原句列进 unsupported。
3. 以下内容**不算**无依据，不要列进 unsupported：免责声明与就医建议（如「具体请遵医嘱」
   「建议到医疗机构评估」）、对资料本身的描述（如「现有资料未提及……」，
   「资料[3]只提到……」）、引用编号，以及「因此」「综上」这类连接语。
4. 只输出一个 JSON 对象，不要输出任何多余文字，格式如下：
   {{"grounded": true 或 false, "unsupported": ["无依据的具体陈述1", "无依据的具体陈述2"], "reason": "一句话说明"}}
"""

# 拦截后正文只有这一句说明（不展示模型原文，也不贴资料摘录）
BLOCKED_TEXT = "本次生成的回答有 {count} 处内容无法在资料中核实，已不予展示。"
BLOCKED_TEXT_NO_ITEMS = "本次生成的回答未通过资料核实，已不予展示。"
BLOCKED_EXAMPLES = "未通过核实的具体陈述包括：{examples}{more}。"
# 核查本身失败（超时／非 JSON）时的提示：放行，但不许静默
FAILURE_NOTE = "本次未完成回答依据核对，请谨慎参考。"
UNSUPPORTED_NOTE = BLOCKED_TEXT_NO_ITEMS

_FENCE = re.compile(r"^```(?:json)?|```$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class GuardrailVerdict:
    """一次事实核查的结论。

    Attributes:
        grounded: 是否全部有依据。两个信号取「或」：`unsupported` 非空，或模型把结论判成
            false，任一成立即为 False。
        unsupported: 判定为无依据的具体陈述。
        reason: 模型给出的一句话说明。
        raw: 模型原始输出，排查用。
        checked: 是否真的问过模型（无上下文／无模型时直接放行，为 False）。
        failed: 问过但失败了（超时、非 JSON、调用异常），已按放行处理。
    """

    grounded: bool = True
    unsupported: tuple[str, ...] = ()
    reason: str = ""
    raw: str = ""
    checked: bool = False
    failed: bool = False

    @property
    def blocked(self) -> bool:
        """是否需要拦截这份回答。

        只有「真的核过、没失败、且判定没有依据」才拦。

        Returns:
            True 表示这份回答不应展示给用户。
        """
        return self.checked and not self.failed and not self.grounded

    @property
    def failed_to_check(self) -> bool:
        """是否发生了「问了但没问成」。

        Returns:
            True 表示核查失败，调用方应把失败提示写进 notes。
        """
        return self.failed

    @property
    def block_text(self) -> str | None:
        """拦截后直接给用户看的那句说明（带被拦的具体陈述）。

        Returns:
            未拦截时返回 None。
        """
        if not self.blocked:
            return None
        if not self.unsupported:
            return BLOCKED_TEXT_NO_ITEMS
        examples = "、".join(f"「{item}」" for item in self.unsupported[:2])
        more = f" 等 {len(self.unsupported)} 处" if len(self.unsupported) > 2 else ""
        return BLOCKED_TEXT.format(count=len(self.unsupported)) + BLOCKED_EXAMPLES.format(
            examples=examples, more=more
        )

    @property
    def failure_note(self) -> str | None:
        """核查失败时给 notes 用的一句话。

        Returns:
            没失败时返回 None。
        """
        return FAILURE_NOTE if self.failed else None

    @property
    def note(self) -> str | None:
        """需要提示用户时的兜底话术（拦截与失败各一句）。

        Returns:
            既没拦也没失败时返回 None。
        """
        if self.blocked:
            return UNSUPPORTED_NOTE
        return self.failure_note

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

        任何失败都**不抛异常**，而是返回 `failed=True` 的放行结论——
        拦不拦由上层决定，但失败这件事本身必须被上层看见。

        Args:
            answer: 待核查的回答正文。
            context: 参考上下文（图谱事实或文献原文，多段用换行拼接）。

        Returns:
            核查结论；没上下文或没模型时 `checked=False`。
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
        except Exception as exc:  # 护栏只降级、不阻塞
            logger.warning("guardrail check failed: %s", type(exc).__name__)
            return GuardrailVerdict(
                reason=f"核查失败，已放行（{type(exc).__name__}）",
                raw=raw,
                checked=True,
                failed=True,
            )

        listed = parsed.get("unsupported")
        unsupported = (
            tuple(str(item).strip() for item in listed if str(item).strip())
            if isinstance(listed, list)
            else ()
        )
        # 两个信号取「或」：列了没依据的句子，或结论直接是 false，都算没过
        grounded = bool(parsed.get("grounded", True)) and not unsupported
        return GuardrailVerdict(
            grounded=grounded,
            unsupported=unsupported,
            reason=str(parsed.get("reason", "")),
            raw=raw,
            checked=True,
        )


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
