"""健康咨询边界与风险提示文案。

职责：
- 提供统一的免责声明、依据不足提示与风险话术判定。
- 对涉及用药/诊疗决策的问题，在免责之外再给一句就诊指引。

主要定义：
- 常量：DISCLAIMER / RISK_DISCLAIMER / VISIT_HINT / RISK_PATTERN / INSUFFICIENT_NOTE /
  CYPHER_INPUT_PATTERN / CYPHER_INPUT_REPLY。
- 函数：needs_boundary_note / boundary_note / disclaimer_for / looks_like_cypher。

需求 10.4/15：系统是健康信息咨询工具，不得表现为诊断结论或处方。
"""

from __future__ import annotations

import re

DISCLAIMER = "以上信息仅供健康咨询参考，不构成诊断或处方建议；如有明显不适，请及时就医。"

# 一旦问题落在用药/诊疗决策上，只写「仅供参考」不够，得说清楚下一步该找谁
VISIT_HINT = "涉及具体用药或治疗方案，请携带近期检查结果到相应科室面诊，不要自行加减药量。"
RISK_DISCLAIMER = f"{DISCLAIMER}{VISIT_HINT}"

# 命中这些词说明用户问题涉及诊疗/用药决策，需要额外的边界提示
RISK_PATTERN = re.compile(
    r"(诊断|确诊|处方|开药|吃什么药|用药|剂量|手术|治疗方案|能治好吗|是不是得|严重吗)"
)

INSUFFICIENT_NOTE = "当前可查到的资料不足以完整回答该问题，以下内容仅供参考。"

# 「什么都没检索到」时追加的知识边界说明：用户得知道为什么没有，而不是以为系统坏了。
# 只按**文献类型**说，不宣称主题（语料里既有临床研究、指南解读，也有大量动物/细胞实验，
# 还有医学教育、法医案件分析这类杂项，写「聚焦慢病」是不实的）。
SCOPE_NOTE = (
    "本平台的资料是中文医学期刊文献（临床研究、指南解读与基础实验研究），"
    "不含药品说明书、中药方剂与药典资料。"
)

# 用户把 Cypher 直接打进输入框（2026-12-03 实际遇到一次）：平台不执行手写语句，
# 要把这话说明白，而不是当成开放问题回一句「没找到」
CYPHER_INPUT_PATTERN = re.compile(
    r"\b(?:MATCH|OPTIONAL\s+MATCH)\b[\s\S]*\b(?:RETURN|DELETE|DETACH|SET|CREATE|MERGE|CALL)\b",
    re.IGNORECASE,
)
CYPHER_INPUT_REPLY = (
    "这里不执行手写 Cypher。请用自然语言描述要查什么，例如「哪些病的症状是腹痛」。"
)


def looks_like_cypher(text: str) -> bool:
    """判断输入像不像一段 Cypher 语句。

    Args:
        text: 用户原始输入。

    Returns:
        True 表示像手写查询，应直接提示改用自然语言。
    """
    return bool(CYPHER_INPUT_PATTERN.search(text or ""))


def needs_boundary_note(text: str) -> bool:
    """判断问题是否涉及诊疗/用药风险。

    Args:
        text: 用户问题或回答文本。

    Returns:
        True 表示应追加健康边界提示。
    """
    return bool(RISK_PATTERN.search(text or ""))


def boundary_note() -> str:
    """返回标准边界提示文案。

    Returns:
        一句可直接展示给用户的健康咨询边界说明。
    """
    return "本回答为健康信息参考，不能替代医生的诊断和处方建议。"


def disclaimer_for(text: str) -> str:
    """按问题风险等级选择免责声明。

    Args:
        text: 用户原始问题。

    Returns:
        普通问题返回 `DISCLAIMER`；涉及用药/诊疗决策时返回带就诊指引的版本。
    """
    return RISK_DISCLAIMER if needs_boundary_note(text) else DISCLAIMER
