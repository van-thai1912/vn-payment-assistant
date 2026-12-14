"""LLM settings: defaults, blank values, the key, and .env.example. Never reads the real .env."""

import pytest

from generation.settings import ENV_EXAMPLE_PATH, ENV_VARS, Settings

ENV_NAMES = {name.lower() for name in ENV_VARS}


@pytest.fixture
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_defaults_without_env(clean_env):
    s = Settings(_env_file=None)
    assert s.llm_provider == "anthropic"
    assert s.llm_model == "claude-haiku-5-5"
    assert s.judge_model == "claude-haiku-5-5"
    assert s.calibration_model == "claude-sonnet-5-5"
    assert s.llm_base_url is None
    assert s.demo_spend_cap == 12.0
    assert not s.has_api_key


def test_the_demo_spend_cap_comes_from_the_environment(clean_env):
    clean_env.setenv("DEMO_SPEND_CAP", "2.5")
    assert Settings(_env_file=None).demo_spend_cap == 2.5


def test_never_reads_anthropic_api_key(clean_env, tmp_path):
    clean_env.setenv("ANTHROPIC_API_KEY", "env-key-that-must-not-be-used")
    dotenv = tmp_path / ".env"
    dotenv.write_text("ANTHROPIC_API_KEY=dotenv-key-that-must-not-be-used\n", encoding="utf-8")
    s = Settings(_env_file=dotenv)
    assert s.llm_api_key.get_secret_value() == ""
    assert not s.has_api_key
    assert not any("anthropic" in name for name in Settings.model_fields)


def test_reads_llm_api_key_from_dotenv_and_hides_it(clean_env, tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text("LLM_API_KEY=test-key-123\nLLM_MODEL=claude-sonnet-5-5\n", encoding="utf-8")
    s = Settings(_env_file=dotenv)
    assert s.llm_api_key.get_secret_value() == "test-key-123"
    assert s.llm_model == "claude-sonnet-5-5"
    assert "test-key-123" not in repr(s)
    described = s.describe()
    assert described["llm_api_key_set"] is True
    assert "test-key-123" not in str(described)


def test_blank_dotenv_values_use_the_defaults(clean_env, tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text("".join(f"{name}=\n" for name in ENV_VARS), encoding="utf-8")
    s = Settings(_env_file=dotenv)
    assert s.llm_provider == "anthropic"
    assert s.llm_model == "claude-haiku-5-5"
    assert s.llm_base_url is None
    assert not s.has_api_key


def test_environment_variables_win_over_dotenv(clean_env, tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text("JUDGE_MODEL=from-dotenv\n", encoding="utf-8")
    clean_env.setenv("JUDGE_MODEL", "from-env")
    assert Settings(_env_file=dotenv).judge_model == "from-env"


def test_unknown_provider_is_rejected(clean_env):
    clean_env.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(ValueError):
        Settings(_env_file=None)


def test_env_example_lists_every_variable_without_values():
    pairs = []
    for line in ENV_EXAMPLE_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            name, _, value = line.partition("=")
            pairs.append((name.strip(), value.strip()))
    assert [name for name, _ in pairs] == list(ENV_VARS)
    assert all(value == "" for _, value in pairs)
    assert {name.lower() for name, _ in pairs} == set(Settings.model_fields)
    assert set(Settings.model_fields) == ENV_NAMES
