"""按句过滤护栏未核实陈述：删句、相似度兜底与不可用判定。"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from contexts.medical_qa.domain.guardrail.filter import (
    FilterResult,
    _matches,
    filter_unsupported,
    note_for,
)


# --- 空断言与无匹配：整段保留但结果仍不可用 ---


def test_blocked_verdict_without_claims_cannot_be_partially_filtered():
    # 护栏只给 grounded=false、没列原句（fact_guardrail 的 bare-false）时，
    # 没有可删的句子，必须整段放弃，不能把原答案放出去
    result = filter_unsupported("甲乙丙丁戊己庚辛壬癸子丑寅卯。", ())
    assert result.text == ""
    assert result.removed == 0
    assert result.unmatched == ()
    assert result.usable is False


def test_whitespace_only_text_without_claims_is_unusable():
    result = filter_unsupported("   ", ())
    assert result.text == ""
    assert result.removed == 0
    assert result.unmatched == ()
    assert result.usable is False


def test_claims_that_normalize_to_empty_leave_nothing_to_delete():
    # 断言只剩标点/[n]/空白 → 没有可定位的句子，与空清单一样整段放弃
    result = filter_unsupported("保留内容足够长真的够长。", ("。", "[1]", "  "))
    assert result.text == ""
    assert result.removed == 0
    assert result.unmatched == ("。", "[1]", "  ")
    assert result.usable is False


def test_unmatched_claim_keeps_raw_text_and_marks_result_unusable():
    # unmatched 保留护栏原句（含空格与标点），不做归一化
    result = filter_unsupported("保留内容足够长真的够长。", (" 甲 乙 ", "丙。"))
    assert result.text == "保留内容足够长真的够长。"
    assert result.removed == 0
    assert result.unmatched == (" 甲 乙 ", "丙。")
    assert result.usable is False


def test_empty_claim_is_dropped_from_unmatched_when_others_remain():
    # 归一化为空的断言被丢弃，unmatched 只收非空的原句
    result = filter_unsupported("保留内容足够长真的够长。", ("。", "不存在"))
    assert result.text == "保留内容足够长真的够长。"
    assert result.removed == 0
    assert result.unmatched == ("不存在",)
    assert result.usable is False


def test_none_claim_is_treated_as_no_actionable_claim():
    # str(item or "") 把 None 归一化为空串；没有可定位断言 → 整段放弃
    result = filter_unsupported("保留内容足够长真的够长。", (None,))  # type: ignore[arg-type]
    assert result.text == ""
    assert result.removed == 0
    assert result.unmatched == ()
    assert result.usable is False


def test_non_string_claims_are_coerced_and_falsy_values_dropped():
    # 真值非字符串走 str() 强转；0 这类假值被 `or ""` 丢弃而非转成 "0"
    coerced = filter_unsupported("保留内容足够长真的够长了。", (123,))
    assert coerced.text == "保留内容足够长真的够长了。"
    assert coerced.removed == 0
    assert coerced.unmatched == ("123",)
    assert coerced.usable is False

    dropped = filter_unsupported("保留内容足够长真的够长了。", (0,))
    assert dropped.text == ""
    assert dropped.removed == 0
    assert dropped.unmatched == ()
    assert dropped.usable is False


def test_unmatched_claims_with_no_cleanable_body_are_unusable():
    empty = filter_unsupported("", ("某断言",))
    assert empty.text == ""
    assert empty.removed == 0
    assert empty.unmatched == ("某断言",)
    assert empty.usable is False

    # 纯标点正文没有可切分的句子，保留原文（标点本身），仍因 unmatched 不可用
    punct = filter_unsupported("。", ("某断言",))
    assert punct.text == "。"
    assert punct.removed == 0
    assert punct.unmatched == ("某断言",)
    assert punct.usable is False


def test_unmatched_claim_still_returns_cleaned_text():
    # 没有命中断言时也走 _clean：unmatched 路径的正文不是原样返回
    result = filter_unsupported("- \n保留内容", ("不存在",))
    assert result.text == "保留内容"
    assert result.removed == 0
    assert result.unmatched == ("不存在",)
    assert result.usable is False


# --- 按句删除：命中断言时只删对应句子 ---


def test_single_claim_deletes_only_its_sentence():
    # 被删句尾的 [1] 属于该句，跟着一起删掉；下一句不受影响
    result = filter_unsupported(
        "第一句要删除。[1]第二句保留的内容足够长可以展示。", ("第一句要删除",)
    )
    assert result.text == "第二句保留的内容足够长可以展示。"
    assert result.removed == 1
    assert result.unmatched == ()


def test_multiple_claims_delete_multiple_sentences():
    result = filter_unsupported(
        "第一句要删除。第二句也不对。[1]第三句保留的内容足够长可以展示。",
        ("第一句要删除", "第二句也不对"),
    )
    assert result.text == "第三句保留的内容足够长可以展示。"
    assert result.removed == 2
    assert result.unmatched == ()


def test_citation_stays_with_its_sentence_and_neighbors_survive():
    # [3] 在句中，随句删除，不应影响相邻句子
    result = filter_unsupported(
        "第三句[3]继续。第二句保留的内容足够长可以展示。", ("第三句继续",)
    )
    assert result.text == "第二句保留的内容足够长可以展示。"
    assert result.removed == 1
    assert result.unmatched == ()


def test_citation_in_kept_sentence_is_preserved():
    # 删除侧之外，存活句上的 [n] 必须原样保留（_norm 去引用只用于长度判断）
    result = filter_unsupported(
        "第一句[1]要删除。第二句保留的内容足够长可以展示[2]。", ("第一句要删除",)
    )
    assert result.text == "第二句保留的内容足够长可以展示[2]。"
    assert result.removed == 1
    assert result.unmatched == ()


def test_claim_with_citation_marker_is_normalized_before_matching():
    # 断言侧的 [n] 也要在 _norm 里剥掉，否则 4 字断言过不了 MIN_SIMILARITY_CHARS
    result = filter_unsupported(
        "甲乙丙丁。保留足够长的内容在这里真的够长了。", ("甲乙丙丁[9]",)
    )
    assert result.text == "保留足够长的内容在这里真的够长了。"
    assert result.removed == 1
    assert result.unmatched == ()
    assert result.usable is True


def test_one_claim_spanning_two_adjacent_sentences_removes_both():
    # 护栏偶尔把相邻两句合并成一条断言；两句都要删，removed 按句计
    result = filter_unsupported(
        "第一句在这里出现了。第二句在这里出现了。最后保留的内容足够长可以展示。",
        ("第一句在这里出现了第二句在这里出现了",),
    )
    assert result.text == "最后保留的内容足够长可以展示。"
    assert result.removed == 2
    assert result.unmatched == ()


def test_two_claims_matching_the_same_sentence_remove_it_once():
    # removed 是删掉的句子数，不是命中的断言数
    result = filter_unsupported(
        "可以手术根治。第二句保留的内容足够长可以展示。",
        ("可以手术根治", "手术根治"),
    )
    assert result.text == "第二句保留的内容足够长可以展示。"
    assert result.removed == 1
    assert result.unmatched == ()


def test_claim_matching_newline_terminated_line_deletes_only_that_line():
    # 换行结束的句子也会生成 span；多行答案（文献列表）依赖这个分支
    result = filter_unsupported(
        "第一句要删除\n保留足够长的内容在这里真的够长了。", ("第一句要删除",)
    )
    assert result.text == "保留足够长的内容在这里真的够长了。"
    assert result.removed == 1
    assert result.unmatched == ()


def test_claim_matching_unterminated_final_sentence_deletes_it():
    # 正文末尾可能没有句末标点；_SENTENCE 的 (?=\n|$) 要覆盖 $ 这一臂
    result = filter_unsupported(
        "保留足够长的内容在这里真的够长了。第一句要删除", ("第一句要删除",)
    )
    assert result.text == "保留足够长的内容在这里真的够长了。"
    assert result.removed == 1
    assert result.unmatched == ()
    assert result.usable is True


# --- 改写复述：反向包含与相似度兜底 ---


def test_reverse_containment_matches_claim_that_expands_sentence():
    # 模型把整句扩写成更长的断言：正文句被断言包含，
    # 句长达到 MIN_SIMILARITY_CHARS 即命中
    result = filter_unsupported(
        "高血压可以手术根治。第二句保留的内容足够长可以展示。",
        ("医生说高血压可以手术根治是一个错误说法",),
    )
    assert result.text == "第二句保留的内容足够长可以展示。"
    assert result.removed == 1
    assert result.unmatched == ()
    assert result.usable is True


def test_six_char_sentence_is_matched_by_reverse_containment():
    # 句长恰好等于 MIN_SIMILARITY_CHARS 的下界：>= 而不是 >
    result = filter_unsupported(
        "甲乙丙丁戊己。后面保留的内容足够长可以展示。", ("前缀甲乙丙丁戊己后缀",)
    )
    assert result.text == "后面保留的内容足够长可以展示。"
    assert result.removed == 1
    assert result.unmatched == ()
    assert result.usable is True


def test_short_sentence_is_not_matched_by_reverse_containment():
    # 归一化后只有 5 字，低于 MIN_SIMILARITY_CHARS，只认包含关系
    result = filter_unsupported(
        "甲乙丙丁戊。第二句保留的内容足够长可以展示。", ("前缀甲乙丙丁戊后缀",)
    )
    assert result.text == "甲乙丙丁戊。第二句保留的内容足够长可以展示。"
    assert result.removed == 0
    assert result.unmatched == ("前缀甲乙丙丁戊后缀",)
    assert result.usable is False


def test_rewritten_paraphrase_is_matched_by_similarity():
    # 7 字对 7 字、6 字相同：ratio = 6/7 ≈ 0.857 >= SIMILARITY
    result = filter_unsupported(
        "甲乙丙丁戊己庚。后面保留的内容足够长可以展示。", ("甲乙丙丁戊己辛",)
    )
    assert result.text == "后面保留的内容足够长可以展示。"
    assert result.removed == 1
    assert result.unmatched == ()
    assert result.usable is True


def test_dissimilar_claim_is_not_matched_by_similarity():
    # 6 字对 6 字、5 字相同：ratio = 5/6 ≈ 0.833 < SIMILARITY
    result = filter_unsupported(
        "甲乙丙丁戊己。后面保留的内容足够长可以展示。", ("甲乙丙丁戊庚",)
    )
    assert result.text == "甲乙丙丁戊己。后面保留的内容足够长可以展示。"
    assert result.removed == 0
    assert result.unmatched == ("甲乙丙丁戊庚",)
    assert result.usable is False


def test_similarity_just_below_threshold_is_not_matched():
    # 13 字对 13 字、11 字相同：ratio = 22/26 ≈ 0.846，低于 SIMILARITY
    # 该点专门钉住阈值下界，防止阈值被调低后仍全绿
    result = filter_unsupported(
        "甲乙丙丁戊己庚辛壬癸子丑寅。后面保留的内容足够长可以展示。",
        ("甲乙丙丁戊己庚辛壬癸子XX",),
    )
    assert result.text == "甲乙丙丁戊己庚辛壬癸子丑寅。后面保留的内容足够长可以展示。"
    assert result.removed == 0
    assert result.unmatched == ("甲乙丙丁戊己庚辛壬癸子XX",)
    assert result.usable is False


def test_similarity_exactly_at_threshold_is_matched():
    # 20 字对 20 字、17 字相同：ratio = 34/40 = SIMILARITY
    # 该点专门钉住 >= 与 > 的分界，防止把 >= 改成 > 后仍全绿
    result = filter_unsupported(
        "一二三四五六七八九十甲乙丙丁戊己庚辛壬癸。后面保留的内容足够长可以展示。",
        ("一二三四五六七八九十甲乙丙丁戊己庚XYZ",),
    )
    assert result.text == "后面保留的内容足够长可以展示。"
    assert result.removed == 1
    assert result.unmatched == ()
    assert result.usable is True


def test_similarity_fallback_respects_min_similarity_chars():
    # 5 字对 4 字，ratio ≈ 0.889 已过 SIMILARITY，但 min 低于
    # MIN_SIMILARITY_CHARS 时应直接判否，不能走 difflib
    result = filter_unsupported(
        "甲乙丙丁戊。后面保留的内容足够长可以展示。", ("甲乙丙戊",)
    )
    assert result.text == "甲乙丙丁戊。后面保留的内容足够长可以展示。"
    assert result.removed == 0
    assert result.unmatched == ("甲乙丙戊",)
    assert result.usable is False


def test_norm_is_case_insensitive_for_ascii_claims():
    # _norm 末尾的 .lower() 让大小写不同的英文断言仍能命中
    result = filter_unsupported(
        "ABCDEFGHIJ。保留内容足够长真的够长了。", ("abcdefghij",)
    )
    assert result.text == "保留内容足够长真的够长了。"
    assert result.removed == 1
    assert result.unmatched == ()
    assert result.usable is True


def test_matches_rejects_empty_sentence_or_claim():
    # 这两个输入去掉空串守卫后都会翻成 True（"" in "" 与 "" in 非空串），
    # 因此能真正钉住该防御。
    assert _matches("", "") is False
    assert _matches("甲乙丙", "") is False
    # 注：空句 + 非空断言即便去掉守卫也会被 min(...) < MIN_SIMILARITY_CHARS
    # 判否，没有区分度，故不在此断言。


# --- 删完剩余太短 / 部分命中 ---


def test_deletion_leaving_too_little_text_returns_empty():
    result = filter_unsupported("高血压可以手术根治[1]。", ("可以手术根治",))
    assert result.text == ""
    assert result.removed == 1
    assert result.unmatched == ()
    assert result.usable is False


def test_twelve_normalized_characters_is_enough_to_keep():
    result = filter_unsupported("删掉这句。一二三四五六七八九十十一", ("删掉这句",))
    assert result.text == "一二三四五六七八九十十一"
    assert result.removed == 1
    assert result.unmatched == ()
    assert result.usable is True


def test_eleven_normalized_characters_is_too_short():
    result = filter_unsupported("删掉这句。一二三四五六七八九十十", ("删掉这句",))
    assert result.text == ""
    assert result.removed == 1
    assert result.unmatched == ()
    assert result.usable is False


def test_matched_and_unmatched_claims_keep_text_but_result_is_unusable():
    # 正文够长会返回，但只要还有没删掉的断言就不可用
    result = filter_unsupported(
        "删掉这句。保留足够长的内容在这里真的够长了。", ("删掉这句", "不存在")
    )
    assert result.text == "保留足够长的内容在这里真的够长了。"
    assert result.removed == 1
    assert result.unmatched == ("不存在",)
    assert result.usable is False


def test_too_short_result_still_reports_unmatched_claims():
    # 太短分支不能把未匹配断言一起吞掉：text="" 时仍需报告 unmatched
    result = filter_unsupported("删掉这句。", ("删掉这句", "不存在"))
    assert result.text == ""
    assert result.removed == 1
    assert result.unmatched == ("不存在",)
    assert result.usable is False


# --- 清理与切句细节 ---


def test_orphan_bullet_and_number_lines_are_removed_and_blanks_collapsed():
    result = filter_unsupported("- \n1. \n- 内容\n\n\n\n尾部  ", ("不存在",))
    assert result.text == "- 内容\n\n尾部"
    assert result.removed == 0
    assert result.unmatched == ("不存在",)
    assert result.usable is False


@pytest.mark.parametrize(
    "mark", ["* ", "• ", "1、", "2)", "  - ", "10. ", "12、", "100) "]
)
def test_all_orphan_mark_variants_are_cleaned(mark):
    # _ORPHAN_MARK 的符号类与编号类都要覆盖，含带缩进与多位数编号
    result = filter_unsupported(mark + "\n保留内容足够长真的够长。", ("不存在",))
    assert result.text == "保留内容足够长真的够长。"
    assert result.removed == 0
    assert result.unmatched == ("不存在",)
    assert result.usable is False


def test_three_consecutive_newlines_collapse_to_two():
    # _MANY_BLANKS 的边界是 3 个换行；恰好 3 个要归并成 2 个
    result = filter_unsupported("- 内容\n\n\n尾部", ("不存在",))
    assert result.text == "- 内容\n\n尾部"
    assert result.removed == 0

    # 2 个换行原样保留
    two = filter_unsupported("- 内容\n\n尾部", ("不存在",))
    assert two.text == "- 内容\n\n尾部"


def test_deleting_sentence_leaves_no_orphan_mark_line():
    # 原输出里已有的孤儿项目符号行，删句后仍要在 _clean 里清掉
    result = filter_unsupported(
        "- \n第一句要删除。\n保留足够长的内容在这里真的够长了。", ("第一句要删除",)
    )
    assert result.text == "保留足够长的内容在这里真的够长了。"
    assert result.removed == 1


def test_citation_only_sentence_is_not_matched_and_kept():
    # 只含引用/标点的句子归一化后为空，不应被任何断言命中，原样留在正文里
    result = filter_unsupported(
        " [1]。保留足够长的内容在这里真的够长了。", ("不存在",)
    )
    assert result.text == "[1]。保留足够长的内容在这里真的够长了。"
    assert result.removed == 0
    assert result.unmatched == ("不存在",)
    assert result.usable is False


def test_ascii_period_does_not_split_sentences():
    # ASCII '.' 不是切句点，整段被当成一句，删这句就连带前面的英文一起删
    result = filter_unsupported("First sentence. 第二句。", ("第二句",))
    assert result.text == ""
    assert result.removed == 1
    assert result.unmatched == ()


@pytest.mark.parametrize("term", ["！", "？", "!", "?", "；", ";"])
def test_all_declared_terminators_split_sentences(term):
    # _SENTENCE 声明的 6 个终止符都要能切句
    result = filter_unsupported(
        f"第一句要删除{term}保留足够长的内容在这里真的够长了。", ("第一句要删除",)
    )
    assert result.text == "保留足够长的内容在这里真的够长了。"
    assert result.removed == 1
    assert result.unmatched == ()


def test_citation_follows_terminator_with_space():
    # 终止符与引用之间允许空格，整组随被删句一起走
    result = filter_unsupported(
        "第一句要删除。 [1]\n保留足够长的内容在这里真的够长了。", ("第一句要删除",)
    )
    assert result.text == "保留足够长的内容在这里真的够长了。"
    assert result.removed == 1
    assert result.unmatched == ()


def test_multiple_citations_after_terminator_follow_deleted_sentence():
    # 终止符后可跟多个 [n]，量词是 *；只挂一个会把 [2] 留给下一句
    result = filter_unsupported(
        "第一句要删除。[1][2]保留足够长的内容在这里真的够长了。", ("第一句要删除",)
    )
    assert result.text == "保留足够长的内容在这里真的够长了。"
    assert result.removed == 1
    assert result.unmatched == ()
    assert result.usable is True


# --- 说明文案与结果对象 ---


@pytest.mark.parametrize("count", [0, 3])
def test_note_for_formats_removed_count(count):
    expected = f"已隐藏 {count} 处无法在资料中核实的内容。"
    assert note_for(count) == expected


def test_filter_result_is_frozen():
    result = FilterResult("x", 0, ())
    with pytest.raises(FrozenInstanceError):
        result.text = "y"


def test_filter_result_usable_depends_on_text_and_unmatched():
    assert FilterResult("x", 0, ()).usable is True
    # removed 不参与可用性判断
    assert FilterResult("x", 2, ()).usable is True
    assert FilterResult("", 0, ()).usable is False
    assert FilterResult("x", 1, ("c",)).usable is False
