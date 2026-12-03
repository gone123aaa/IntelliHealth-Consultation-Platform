"""多轮上下文的纯函数测试。"""

from __future__ import annotations

from contexts.medical_qa.application.context import (
    REWRITE_SYSTEM,
    needs_rewrite,
    rewrite_question,
    transcript,
)
from tests.fake_ports import FakeLLM


def test_needs_rewrite_requires_history():
    assert needs_rewrite("它有什么副作用", []) is False


def test_needs_rewrite_on_vague_or_short_question():
    history = [("user", "二甲双胍"), ("assistant", "……")]
    assert needs_rewrite("它有什么副作用", history) is True
    assert needs_rewrite("还有呢", history) is True
    # 完整问句且不含承接词：不改写
    assert needs_rewrite("二甲双胍常见的不良反应有哪些", history) is False


def test_transcript_keeps_previous_question_and_clips_answer():
    # 2026-12-03 实况：回答被压成 160 字病名墙，改写器只看见一堆名词
    history = [
        ("user", "哪些病的症状是腹痛"),
        (
            "assistant",
            "出现「腹痛」时，可能与以下健康问题相关：汞中毒、咖啡因与氨茶碱中毒、老年肺炎",
        ),
    ]
    text = transcript(history)
    assert "上一轮问题：哪些病的症状是腹痛" in text
    assert "上一轮结论：出现「腹痛」时，可能与以下健康问题相关" in text
    assert "汞中毒" not in text


def test_transcript_compresses_older_turns():
    history = [
        ("user", "二甲双胍是什么"),
        ("assistant", "答" * 400),
        ("user", "哪些病的症状是腹痛"),
        ("assistant", "出现「腹痛」时，可能与以下健康问题相关：汞中毒"),
    ]
    text = transcript(history)
    assert "用户：二甲双胍是什么" in text
    assert len(text) < 400


def test_rewrite_prompt_forbids_direction_change():
    assert "不得改变提问方向" in REWRITE_SYSTEM


def test_rewrite_returns_model_output():
    llm = FakeLLM("二甲双胍有什么副作用")
    assert rewrite_question(llm, "它有什么副作用", [("user", "二甲双胍")]) == "二甲双胍有什么副作用"


def test_rewrite_falls_back_on_error():
    llm = FakeLLM(raises=RuntimeError("boom"))
    assert rewrite_question(llm, "它有什么副作用", [("user", "二甲双胍")]) == "它有什么副作用"


def test_rewrite_without_llm_is_passthrough():
    assert rewrite_question(None, "它呢", [("user", "二甲双胍")]) == "它呢"
