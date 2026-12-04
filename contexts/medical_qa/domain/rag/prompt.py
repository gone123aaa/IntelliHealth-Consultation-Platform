"""RAG 提示词与上下文拼装（大健康口径，要求可追溯）。

职责：
- 定义开放式问答的系统提示词与「无资料」兜底文案。
- 把召回结果拼成带编号、来源与页码的参考资料，供 LLM 引用。

主要定义：
- 常量：RAG_SYSTEM / INSUFFICIENT_ANSWER。
- 函数：build_context（拼参考资料）、build_user_prompt（拼完整用户提示词）。
"""

from __future__ import annotations

from typing import Sequence

from contexts.medical_qa.domain.model import DocumentHit

# 系统提示词：限定只依据资料、必须带 [n] 引用、不得下诊断结论
RAG_SYSTEM = """你是大健康知识问答助手，服务对象是健康咨询人员。请严格依据【参考资料】回答。

要求：
1. 用中文自然口语回答，3-6 句，总长不超过 300 字；
2. 每个关键结论后用 [编号] 标注来源，编号必须来自参考资料；
3. 资料没有覆盖的内容，直接说“现有资料未提及”，绝不编造；
4. 用大健康口径表达（健康问题、调理建议、膳食参考），不要下诊断结论、不要开处方；
5. 涉及用药时只做信息整理，并提示“具体请遵医嘱”；
6. 直接输出回答正文，不要输出“根据资料”之外的解释，不要使用 Markdown。
"""

INSUFFICIENT_ANSWER = (
    "现有资料中没有找到与该问题直接相关的内容。"
    "建议补充更具体的健康问题名称，或咨询专业健康管理人员。"
    "本平台的资料是中文医学期刊文献（临床研究、指南解读与基础实验研究），"
    "不含药品说明书、中药方剂与药典资料。"
)


def build_context(hits: Sequence[DocumentHit], *, max_chars: int = 300) -> str:
    """把召回结果拼成带编号的参考资料。

    Args:
        hits: 召回结果，顺序决定编号 [1]、[2]…
        max_chars: 每条资料保留的最大字符数，超出部分以「…」结尾。

    Returns:
        多行参考资料文本；hits 为空时返回空串。
    """
    lines: list[str] = []
    for index, hit in enumerate(hits, start=1):
        text = hit.chunk.text.strip().replace("\n", " ")
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + "…"
        source = hit.chunk.title or hit.chunk.source
        lines.append(f"[{index}]（{source}，第{hit.chunk.page}页）{text}")
    return "\n".join(lines)


def build_user_prompt(
    question: str,
    hits: Sequence[DocumentHit],
    *,
    history: str = "",
) -> str:
    """拼装完整的用户提示词。

    Args:
        question: 用户原始问题（有上文时是改写后的版本）。
        hits: 召回结果。
        history: 最近几轮对话的紧凑文本；空串表示单轮。

    Returns:
        含【对话上文】【参考资料】与【问题】的提示词文本。
    """
    context = f"【对话上文】\n{history}\n\n" if history else ""
    return f"{context}【参考资料】\n{build_context(hits)}\n\n【问题】{question}\n\n请给出回答："
