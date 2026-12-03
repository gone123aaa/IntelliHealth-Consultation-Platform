from __future__ import annotations

from contexts.medical_qa.domain.graph.summarize import (
    SUMMARY_THRESHOLD,
    should_summarize,
    summarize_or_truncate,
    truncate,
)
from tests.fake_ports import FakeLLM

LONG = "高血压的预防包括合理膳食、控制体重、限制饮酒、规律运动等。" * 30


def test_short_text_is_unchanged():
    assert summarize_or_truncate(FakeLLM("摘要"), "问题", "短文本") == "短文本"


def test_long_text_uses_llm_summary():
    out = summarize_or_truncate(FakeLLM("这是模型生成的概括，共三句话。"), "问题", LONG)
    assert out == "这是模型生成的概括，共三句话。"


def test_llm_unavailable_falls_back_to_truncate():
    out = summarize_or_truncate(FakeLLM("摘要", available=False), "问题", LONG)
    assert out.endswith("（内容较长，已截取关键部分）")
    assert len(out) <= SUMMARY_THRESHOLD + 20


def test_llm_failure_falls_back_to_truncate():
    out = summarize_or_truncate(FakeLLM(raises=RuntimeError("boom")), "问题", LONG)
    assert out.endswith("（内容较长，已截取关键部分）")


def test_too_short_summary_falls_back():
    out = summarize_or_truncate(FakeLLM("短"), "问题", LONG)
    assert out.endswith("（内容较长，已截取关键部分）")


def test_summary_longer_than_original_falls_back():
    out = summarize_or_truncate(FakeLLM("啊" * (len(LONG) + 10)), "问题", LONG)
    assert out.endswith("（内容较长，已截取关键部分）")


def test_threshold():
    assert should_summarize("x" * (SUMMARY_THRESHOLD + 1)) is True
    assert should_summarize("x" * SUMMARY_THRESHOLD) is False


def test_truncate_keeps_short_text():
    assert truncate("短", 10) == "短"
