from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from contexts.medical_qa.domain.model import Answer, AnswerStatus, Route
from contexts.medical_qa.infrastructure.config import Settings
from contexts.medical_qa.infrastructure.health import HealthReport, ProbeResult


class FakeQA:
    def __init__(self, answer: Answer | None = None, raises: Exception | None = None) -> None:
        self.answer_value = answer or Answer(
            text="默认回答", status=AnswerStatus.OK, intent="DISEASE_DESC", route=Route.GRAPH
        )
        self.raises = raises
        self.questions: list[str] = []
        self.modes: list[str] = []
        self.histories: list[list[tuple[str, str]]] = []
        self.previous_cyphers: list[str | None] = []

    def answer(
        self,
        question: str,
        mode: str = "auto",
        history: tuple = (),
        previous_cypher: str | None = None,
    ) -> Answer:
        self.questions.append(question)
        self.modes.append(mode)
        self.histories.append(list(history))
        self.previous_cyphers.append(previous_cypher)
        if self.raises:
            raise self.raises
        # 与真实用例一致：未显式指定 mode 的回答会被打上本次请求的模式
        return replace(self.answer_value, mode=self.answer_value.mode or mode)


class FakeHealthChecker:
    def __init__(
        self,
        report: HealthReport | None = None,
        raises: Exception | None = None,
        deep_report: HealthReport | None = None,
    ) -> None:
        self.report = report or HealthReport(status="ok", ready=True, components={}, version="test")
        self.deep_report = deep_report
        self.raises = raises
        self.calls = 0
        self.deep_calls = 0

    def check(self, force: bool = False, deep: bool = False) -> HealthReport:
        if deep:
            self.deep_calls += 1
        else:
            self.calls += 1
        if self.raises:
            raise self.raises
        if deep and self.deep_report is not None:
            return self.deep_report
        return self.report


def make_settings(**overrides) -> Settings:
    base = dict(
        deepseek_api_key="",
        neo4j_password="secret",
        # 测试默认两个账号，接口用例可以直接登录
        auth_users="consultant:pw-user:user,admin:pw-admin:admin",
        auth_jwt_secret="test-secret-not-for-production",
        # 每个客户端一个独立临时库，避免用例之间通过异常日志互相污染
        app_db_path=str(Path(tempfile.gettempdir()) / f"medical_qa_test_{uuid4().hex}.db"),
        _env_file=None,
    )
    base.update(overrides)
    return Settings(**base)


def ok_probe(detail: str = "ok"):
    return lambda: ProbeResult(ok=True, detail=detail)


def bad_probe(detail: str = "down"):
    return lambda: ProbeResult(ok=False, detail=detail)
