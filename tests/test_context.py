"""多轮上下文的纯函数测试。"""

from __future__ import annotations

from contexts.medical_qa.application.context import needs_rewrite, rewrite_question, transcript
from tests.fake_ports import FakeLLM


def test_needs_rewrite_requires_history():
    assert needs_rewrite("它有什么副作用", []) is False


def test_needs_rewrite_on_vague_or_short_question():
    history = [("user", "二甲双胍"), ("assistant", "……")]
    assert needs_rewrite("它有什么副作用", history) is True
    assert needs_rewrite("还有呢", history) is True
    # 完整问句且不含承接词：不改写
    assert needs_rewrite("二甲双胍常见的不良反应有哪些", history) is False


def test_transcript_is_compact():
    history = [("user", "二甲双胍是什么"), ("assistant", "答" * 400)]
    text = transcript(history)
    assert "用户：二甲双胍是什么" in text
    assert "助手：" in text
    assert len(text) < 260  # 长回答被截断


def test_rewrite_returns_model_output():
    llm = FakeLLM("二甲双胍有什么副作用")
    assert rewrite_question(llm, "它有什么副作用", [("user", "二甲双胍")]) == "二甲双胍有什么副作用"


def test_rewrite_falls_back_on_error():
    llm = FakeLLM(raises=RuntimeError("boom"))
    assert rewrite_question(llm, "它有什么副作用", [("user", "二甲双胍")]) == "它有什么副作用"


def test_rewrite_without_llm_is_passthrough():
    assert rewrite_question(None, "它呢", [("user", "二甲双胍")]) == "它呢"
