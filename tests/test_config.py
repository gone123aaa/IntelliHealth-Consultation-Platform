from __future__ import annotations

from pathlib import Path

from contexts.medical_qa.infrastructure.config import PROJECT_ROOT, Settings
from tests.fakes import make_settings


def test_project_root_is_repo_root():
    assert (PROJECT_ROOT / "main.py").exists()


def test_defaults_point_at_local_assets():
    s = make_settings()
    assert s.app_version.startswith("1.")
    assert s.neo4j_database == "test"
    assert s.embedding_dim == 1024
    assert s.milvus_path.name.endswith(".db")
    assert s.embedding_path.name == "bge-m3"
    assert s.data_path.name == "大健康资料文档"


def test_env_file_accepts_spaces_and_quotes(tmp_env):
    path = tmp_env(
        '# comment\nDEEPSEEK_API_KEY = "sk-abc"\nNEO4J_PASSWORD = "p@ss"\nNEO4J_DATABASE = test\n'
    )
    s = Settings(_env_file=path)
    assert s.deepseek_api_key.get_secret_value() == "sk-abc"
    assert s.neo4j_password.get_secret_value() == "p@ss"
    assert s.neo4j_database == "test"


def test_secrets_are_masked_in_repr():
    s = make_settings(deepseek_api_key="sk-super-secret", neo4j_password="pw")
    text = repr(s)
    assert "sk-super-secret" not in text
    assert "pw" not in text


def test_llm_configured_flag():
    assert make_settings(deepseek_api_key=" ").llm_configured is False
    assert make_settings(deepseek_api_key="sk-x").llm_configured is True


def test_resolve_relative_paths():
    s = make_settings(embedding_model_path="models/bge-m3")
    assert s.embedding_path == Path(PROJECT_ROOT) / "models" / "bge-m3"
    s2 = make_settings(embedding_model_path="D:/tmp/x")
    assert s2.embedding_path.is_absolute()
