from __future__ import annotations

import pytest

from contexts.medical_qa.domain import errors
from contexts.medical_qa.domain.ports import (
    CachePort,
    EmbeddingPort,
    EntityCatalogPort,
    GraphPort,
    LexicalPort,
    LLMPort,
    VectorPort,
)
from tests.fake_ports import (
    FakeCache,
    FakeCatalog,
    FakeEmbedding,
    FakeGraph,
    FakeLexical,
    FakeLLM,
    FakeVector,
    assert_ports_conform,
)


def test_fakes_satisfy_ports():
    assert_ports_conform()


@pytest.mark.parametrize(
    "protocol,fake",
    [
        (GraphPort, FakeGraph),
        (EntityCatalogPort, FakeCatalog),
        (EmbeddingPort, FakeEmbedding),
        (VectorPort, FakeVector),
        (LexicalPort, FakeLexical),
        (LLMPort, FakeLLM),
        (CachePort, FakeCache),
    ],
)
def test_protocols_are_runtime_checkable(protocol, fake):
    assert isinstance(fake(), protocol)


def test_domain_errors_hide_internals():
    exc = errors.GraphUnavailableError("neo4j://user:pw@host refused")
    assert "neo4j://" in str(exc)
    assert "neo4j://" not in exc.user_message
    assert exc.code == "graph_unavailable"
    assert exc.__cause__ is None

    cause = TimeoutError("socket timeout")
    exc2 = errors.LLMUnavailableError("deepseek 500", cause=cause)
    assert exc2.__cause__ is cause
    assert "500" not in exc2.user_message


def test_every_error_has_safe_user_message_and_code():
    for name in dir(errors):
        obj = getattr(errors, name)
        if isinstance(obj, type) and issubclass(obj, errors.DomainError) and obj is not errors.DomainError:
            assert obj.code and obj.code != "domain_error", name
            assert obj.user_message and len(obj.user_message) > 4, name
