"""从 ``medical.json`` 的 ``drug_detail`` 字段解析「药品-厂商」。

职责：
- 在不依赖 Neo4j 的前提下，把「品牌/厂商 + 药品名」形式的原始记录解析成 (药品, 厂商)。
- 处理药品名带括号、厂商名带括号、药品名被截断等脏数据。

主要定义：
- 常量：MIN_PRODUCER_LEN 与噪声字符集。
- 数据类：ProducerRecord / ProducerParseResult。
- 类：DrugNameIndex（药品名前缀树）。
- 函数：parse_drug_detail / parse_drug_details 及若干清洗助手。

真实数据形如（括号内是药品标准名，括号前是「厂商/品牌 + 药品名」）::

    惠普森穿心莲内酯片(穿心莲内酯片)      -> 药品：穿心莲内酯片，厂商：惠普森
    999感冒灵颗粒(感冒灵颗粒)             -> 药品：感冒灵颗粒，厂商：999
    达发新(环酯红霉素片)                  -> 药品：环酯红霉素片，厂商：达发新
    绿十字(中国)生物制品人血(人血白蛋白)  -> 药品：人血白蛋白，厂商：绿十字(中国)生物制品

不能直接按 ``(`` 切分：药品名本身可能带括号（如
``阿莫西林克拉维酸钾(4:1)分散片``），厂家里也可能带括号（如
``绿十字(中国)``）。这里用图谱已有的 Drug 名称建 trie，在整条记录里找最长命中，
命中前的部分再去掉药品名后缀，从而得到厂商。

本模块是纯函数，不依赖 Neo4j / SDK，便于单测。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

_END = "\x00"
_CJK = re.compile(r"[㐀-鿿]")
_TRAILING_NOISE = set("(（「『【[《 \t\r\n\"'“”‘’，,、;；:：")
_LEADING_NOISE = " \t\r\n\"'“”‘’，,、;；:："
MIN_PRODUCER_LEN = 2


@dataclass(frozen=True, slots=True)
class ProducerRecord:
    """一条解析成功的「药品-厂商」记录。

    Attributes:
        drug: 图谱中已存在的药品标准名。
        producer: 解析出的厂商/品牌名。
    """

    drug: str
    producer: str


@dataclass(frozen=True, slots=True)
class ProducerParseResult:
    """批量解析的汇总结果。

    Attributes:
        mapping: 药品 → 厂商集合。
        total_entries: 输入条目总数。
        matched_entries: 成功解析的条目数。
        skipped_entries: 跳过的条目数。
    """

    mapping: Mapping[str, frozenset[str]]
    total_entries: int
    matched_entries: int
    skipped_entries: int

    @property
    def pair_count(self) -> int:
        """返回「药品-厂商」关系总条数。

        Returns:
            所有药品的厂商数量之和。
        """
        return sum(len(producers) for producers in self.mapping.values())

    @property
    def producer_count(self) -> int:
        """返回去重后的厂商数量。

        Returns:
            不同厂商名的个数。
        """
        return len({p for producers in self.mapping.values() for p in producers})

    @property
    def drug_count(self) -> int:
        """返回解析出的药品数量。

        Returns:
            mapping 的键数量。
        """
        return len(self.mapping)


class DrugNameIndex:
    """Drug 名称前缀树：在任意文本中找最长的已知药品名。

    Attributes:
        _trie: 字符前缀树，节点用 _END 键存放完整名称。
        _size: 收录的药品名数量。
    """

    def __init__(self, names: Iterable[str]) -> None:
        """构建前缀树。

        Args:
            names: 图谱中全部 Drug 名称。
        """
        self._trie: dict[str, dict] = {}
        self._size = 0
        for raw in names:
            name = str(raw or "").strip()
            # 目录里混有 "125Ala"、"C14～24" 这类噪音节点，不参与匹配
            if len(name) < 2 or not _CJK.search(name):
                continue
            node = self._trie
            for char in name:
                node = node.setdefault(char, {})
            if _END not in node:
                node[_END] = name
                self._size += 1

    def __len__(self) -> int:
        """返回收录的药品名数量。

        Returns:
            药品名个数。
        """
        return self._size

    def _matches(self, text: str) -> list[tuple[int, int, str]]:
        """枚举文本中所有命中的药品名。

        Args:
            text: 待扫描文本。

        Returns:
            (起始下标, 结束下标, 药品名) 列表。
        """
        found: list[tuple[int, int, str]] = []
        for start in range(len(text)):
            node = self._trie
            cursor = start
            while cursor < len(text):
                node = node.get(text[cursor])
                if node is None:
                    break
                cursor += 1
                name = node.get(_END)
                if name is not None:
                    found.append((start, cursor, name))
        return found

    def best(self, text: str) -> tuple[int, int, str] | None:
        """最长命中；同样长时取更靠后的，优先括号内的标准名。

        Args:
            text: 待扫描文本。

        Returns:
            (起始下标, 结束下标, 药品名)；无命中返回 None。
        """
        matches = self._matches(text)
        if not matches:
            return None
        return max(matches, key=lambda item: (item[1] - item[0], item[0]))

    def longest_suffix_drug(self, text: str) -> str | None:
        """返回恰好结束于 text 末尾的最长药品名。

        Args:
            text: 待扫描文本。

        Returns:
            命中的药品名；没有则返回 None。
        """
        matches = [item for item in self._matches(text) if item[1] == len(text)]
        if not matches:
            return None
        return max(matches, key=lambda item: item[1] - item[0])[2]

    def longest_suffix_drug_prefix(self, text: str) -> str | None:
        """返回 text 末尾最长的、同时是某个药品名前缀的片段（至少 2 字）。

        用于 ``国瑞脂肪乳注射液`` -> ``脂肪乳注射液``（目录里是
        ``脂肪乳注射液[C14-24]``）这类截断写法。

        Args:
            text: 待扫描文本。

        Returns:
            末尾片段；找不到则返回 None。
        """
        for start in range(len(text) - 1):
            node = self._trie
            cursor = start
            while cursor < len(text):
                node = node.get(text[cursor])
                if node is None:
                    break
                cursor += 1
            if cursor == len(text) and len(text) - start >= MIN_PRODUCER_LEN:
                return text[start:]
        return None


def _strip_truncated_drug(prefix: str, drug: str) -> str:
    """去掉括号前被截断的药品名后缀，如 ``华瑞联合制药头孢氨苄甲氧``。

    Args:
        prefix: 药品名之前的文本。
        drug: 标准药品名。

    Returns:
        去掉尾部长度的药品名前缀后的文本。
    """
    for size in range(min(len(prefix), len(drug)), 1, -1):
        if prefix.endswith(drug[:size]):
            return prefix[: -size].rstrip()
    return prefix


def _first_unmatched_open(text: str) -> int | None:
    """返回第一个未闭合左括号的位置；厂商名里的成对括号不会被拆开。

    Args:
        text: 待检查文本。

    Returns:
        未闭合左括号的下标；全部闭合时返回 None。
    """
    stack: list[int] = []
    for index, char in enumerate(text):
        if char in "(（":
            stack.append(index)
        elif char in ")）" and stack:
            stack.pop()
    return stack[0] if stack else None


def _clean_trailing(text: str) -> str:
    """清除文本尾部的空白与噪声符号。

    Args:
        text: 待清洗文本。

    Returns:
        清洗后的文本。
    """
    cleaned = text.rstrip()
    while cleaned and cleaned[-1] in _TRAILING_NOISE:
        cleaned = cleaned[:-1].rstrip()
    return cleaned


def parse_drug_detail(entry: str, index: DrugNameIndex) -> ProducerRecord | None:
    """解析一条 drug_detail；找不到已知药品名或推导不出厂商时返回 None。

    Args:
        entry: 原始记录，如「惠普森穿心莲内酯片(穿心莲内酯片)」。
        index: 药品名索引。

    Returns:
        解析成功的 ProducerRecord；无法解析时返回 None。
    """
    text = str(entry or "").strip()
    if not text:
        return None

    best = index.best(text)
    if best is None:
        return None
    start, _, drug = best

    prefix = _clean_trailing(text[:start])
    prefix = _strip_truncated_drug(prefix, drug)

    # 括号未闭合说明药品名被截断，括号内可能是另一段药品名，需要再剥离
    unmatched = _first_unmatched_open(prefix)
    if unmatched is not None:
        prefix = _clean_trailing(prefix[:unmatched])
        suffix = (
            index.longest_suffix_drug(prefix)
            or index.longest_suffix_drug_prefix(prefix)
        )
        if suffix:
            prefix = _clean_trailing(prefix[: -len(suffix)])

    prefix = prefix.strip(_LEADING_NOISE)
    if len(prefix) < MIN_PRODUCER_LEN or prefix == drug:
        return None
    return ProducerRecord(drug=drug, producer=prefix)


def parse_drug_details(
    entries: Iterable[str], drug_names: Sequence[str]
) -> ProducerParseResult:
    """批量解析并聚合为 ``{药品: {厂商, ...}}``。

    Args:
        entries: drug_detail 记录迭代器。
        drug_names: 图谱中全部 Drug 名称。

    Returns:
        含映射与统计信息的 ProducerParseResult。
    """
    index = DrugNameIndex(drug_names)
    mapping: dict[str, set[str]] = {}
    total = 0
    matched = 0
    for entry in entries:
        total += 1
        record = parse_drug_detail(entry, index)
        if record is None:
            continue
        matched += 1
        mapping.setdefault(record.drug, set()).add(record.producer)

    frozen = {drug: frozenset(producers) for drug, producers in mapping.items()}
    return ProducerParseResult(
        mapping=frozen,
        total_entries=total,
        matched_entries=matched,
        skipped_entries=total - matched,
    )
