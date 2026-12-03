"""异构融合：图谱事实 + 文献摘录。

职责：
- 从图谱事实里抽出可用的检索词（实体名、列表项），用于扩展第二段检索。
- 生成融合提示词：图谱事实定骨架、文献补细节，且**事实不带编号**。
- 只做纯字符串与纯函数，不碰任何端口或 SDK。

主要定义：
- 常量：FUSION_SYSTEM / MAX_TERMS。
- 函数：entity_terms / build_followup_query / build_fusion_prompt。

为什么需要这一层：图谱返回的是"关系名列表"，文献返回的是"段落"，两者不可比，
不能像 dense+BM25 那样用 RRF 融合。融合在这里靠**提示词分区 + 证据分段**完成。
"""

from __future__ import annotations

import re
from typing import Sequence

# 融合提示词：图谱事实优先，文献只补细节，且不得推翻事实
FUSION_SYSTEM = """你是大健康知识助手。请把【图谱事实】与【文献摘录】综合成一段中文回答。

要求：
1. 先用图谱事实回答"是什么/有哪些"，事实里的名称必须原样使用，不得改写或替换；
2. 再用文献补充机制、注意事项、生活方式等细节；
3. 文献不得推翻图谱事实；两者冲突时以图谱事实为准；
4. 引用文献时用 [n] 标注，编号只对应【文献摘录】，不要给图谱事实编号；
5. 不编造，资料没有的内容不写；
6. 3-6 句，不超过 300 字；大健康口径，不做诊断/处方结论；
7. 只输出回答正文，不要使用 Markdown。
"""

# 扩展检索词上限：太多会稀释 query，BGE-M3 对长 query 不敏感但不等于越长越好
MAX_TERMS = 12

# 「……包括：A、B、C。」「根据知识图谱：A、B、C。」这类列表尾巴
_LIST_TAIL = re.compile(r"[：:]\s*([^。；\n]+)")


def entity_terms(
    fact_text: str,
    titles: Sequence[str] = (),
    *,
    limit: int = MAX_TERMS,
) -> tuple[str, ...]:
    """从图谱事实中抽取检索扩展词。

    取两类：证据标题（本次查询的主体实体名）与事实文本里「：」之后的列表项
    （模板格式化为「X 的…包括：a、b、c。」，NL2Cypher 格式化为「根据知识图谱：a、b、c。」）。

    Args:
        fact_text: 图谱事实文本，可为空。
        titles: 证据标题，通常是主体实体名。
        limit: 最多返回多少个词。

    Returns:
        去重后的词元组，保持出现顺序。
    """
    terms: list[str] = []

    def push(token: str) -> None:
        token = token.strip().strip("。.，,；;、")
        if not token or len(token) > 12 or token in terms:
            return
        terms.append(token)

    for title in titles:
        push(title)

    if fact_text:
        for match in _LIST_TAIL.finditer(fact_text):
            for token in match.group(1).split("、"):
                push(token)

    return tuple(terms[:limit])


def build_followup_query(question: str, terms: Sequence[str]) -> str:
    """构造第二段检索的 query。

    **保留原问题**并追加扩展词：原问题带意图词，扩展词带实体锚点，两者互补。
    不替换原问题，避免丢掉"吃什么药""注意什么"这类意图信号。

    Args:
        question: 用户原始问题。
        terms: 扩展词（通常来自图谱事实）。

    Returns:
        形如 `高血压吃什么药 高血压 硝苯地平` 的查询串；无扩展词时退回原问题。
    """
    trimmed = [term for term in terms if term and term not in question]
    if not trimmed:
        return question
    return f"{question} {' '.join(trimmed)}"


def build_fusion_prompt(
    question: str,
    fact_text: str,
    doc_lines: Sequence[str],
    *,
    history: str = "",
) -> str:
    """拼装融合提示词的用户部分。

    Args:
        question: 用户问题（有上文时是改写后的版本）。
        fact_text: 图谱事实文本（可为空）。
        doc_lines: 已带编号的文献摘录行，如 `[1] 高血压患者应限盐……`。
        history: 最近几轮对话的紧凑文本；空串表示单轮。

    Returns:
        供 LLM 使用的用户提示词。
    """
    facts = fact_text.strip() or "（无）"
    docs = "\n".join(doc_lines).strip() or "（无）"
    context = f"【对话上文】\n{history}\n\n" if history else ""
    return f"{context}【图谱事实】\n{facts}\n\n【文献摘录】\n{docs}\n\n【问题】{question}"
