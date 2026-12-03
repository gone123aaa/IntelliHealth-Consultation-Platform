from __future__ import annotations

from pathlib import Path

import pytest

from contexts.medical_qa.infrastructure.config import Settings
from tests.fakes import make_settings


@pytest.fixture()
def settings() -> Settings:
    return make_settings()


@pytest.fixture()
def tmp_env(tmp_path: Path):
    def _write(content: str) -> Path:
        path = tmp_path / ".env"
        path.write_text(content, encoding="utf-8")
        return path

    return _write
