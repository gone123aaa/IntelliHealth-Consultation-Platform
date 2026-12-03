"""容器装配的预热逻辑：逐项执行、失败不阻断。"""

from __future__ import annotations

from contexts.medical_qa.interfaces.container import run_warmup


def test_runs_every_task_in_order():
    calls: list[str] = []
    done = run_warmup(
        {
            "a": lambda: calls.append("a"),
            "b": lambda: calls.append("b"),
        }
    )
    assert calls == ["a", "b"]
    assert done == ["a", "b"]


def test_failing_task_does_not_stop_the_rest():
    calls: list[str] = []

    def boom() -> None:
        raise RuntimeError("model missing")

    done = run_warmup(
        {
            "broken": boom,
            "ok": lambda: calls.append("ok"),
        }
    )
    # 预热是加速手段，不是启动条件：坏一项不能拖垮其它项
    assert calls == ["ok"]
    assert done == ["ok"]
