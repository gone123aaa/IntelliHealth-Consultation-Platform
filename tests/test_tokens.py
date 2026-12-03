from __future__ import annotations

import time

import pytest

from contexts.medical_qa.infrastructure.accounts import AccountBook, parse_accounts
from contexts.medical_qa.infrastructure.tokens import TokenError, issue_token, verify_token


def test_parse_accounts_skips_malformed_entries():
    book = AccountBook(parse_accounts("a:pw:user,broken,b:pw:admin,::admin,a:other:admin"))
    assert book.get("a") is not None
    assert book.get("b") is not None
    assert book.get("broken") is None


def test_authenticate_requires_exact_password():
    book = AccountBook(parse_accounts("a:pw:user"))
    assert book.authenticate("a", "pw") is not None
    assert book.authenticate("a", "pw ") is None
    assert book.authenticate("ghost", "pw") is None


def test_token_roundtrip():
    token = issue_token(username="alice", role="admin", secret="s", ttl_s=60)
    payload = verify_token(token, secret="s")
    assert payload.subject == "alice"
    assert payload.role == "admin"
    assert payload.expires_at > int(time.time())


def test_token_rejects_wrong_secret():
    token = issue_token(username="alice", role="user", secret="s", ttl_s=60)
    with pytest.raises(TokenError):
        verify_token(token, secret="other")


def test_token_rejects_expired():
    token = issue_token(username="alice", role="user", secret="s", ttl_s=1)
    with pytest.raises(TokenError):
        verify_token(token, secret="s", now=int(time.time()) + 10)


def test_token_rejects_tampered_payload():
    token = issue_token(username="alice", role="user", secret="s", ttl_s=60)
    header, payload, signature = token.split(".")
    tampered = f"{header}.{payload[:-2]}AA.{signature}"
    with pytest.raises(TokenError):
        verify_token(tampered, secret="s")
