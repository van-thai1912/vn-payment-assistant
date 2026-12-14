"""LLM settings, read from the environment and .env with pydantic-settings.

Variables (blank values in .env count as unset, so the defaults apply):
- LLM_PROVIDER: "anthropic" (default) or "openai_compat" (an OpenAI-compatible server such as
  vLLM, at LLM_BASE_URL).
- LLM_API_KEY: the key, passed explicitly to every client the model factory builds.
- LLM_MODEL: the query step and the answers (default claude-haiku-5-5).
- JUDGE_MODEL: the RAGAS judge (default claude-haiku-5-5).
- CALIBRATION_MODEL: judge calibration, a later phase (default claude-sonnet-5-5).
- LLM_BASE_URL: the server for openai_compat; not used for anthropic.
- DEMO_SPEND_CAP: the demo takes no new question once the usage ledger's total passes this many
  US dollars (default 12, of the $14 budget).

The settings never read ANTHROPIC_API_KEY (CLAUDE.md: Claude Code would then bill that key instead
of the subscription), and describe() never shows the key.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from retrieval.runtime import ROOT

ENV_PATH: Path = ROOT / ".env"
ENV_EXAMPLE_PATH: Path = ROOT / ".env.example"
PROVIDERS = ("anthropic", "openai_compat")
# The variables .env.example must list, in order.
ENV_VARS = (
    "LLM_PROVIDER",
    "LLM_API_KEY",
    "LLM_MODEL",
    "JUDGE_MODEL",
    "CALIBRATION_MODEL",
    "LLM_BASE_URL",
    "DEMO_SPEND_CAP",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_PATH,
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        case_sensitive=False,
    )

    llm_provider: Literal["anthropic", "openai_compat"] = "anthropic"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "claude-haiku-5-5"
    judge_model: str = "claude-haiku-5-5"
    calibration_model: str = "claude-sonnet-5-5"
    llm_base_url: str | None = None
    demo_spend_cap: float = 12.0

    @property
    def has_api_key(self) -> bool:
        return bool(self.llm_api_key.get_secret_value().strip())

    def describe(self) -> dict[str, Any]:
        """The settings for a report: everything except the key, which shows only as set or not."""
        return {
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "judge_model": self.judge_model,
            "calibration_model": self.calibration_model,
            "llm_base_url": self.llm_base_url,
            "llm_api_key_set": self.has_api_key,
            "demo_spend_cap": self.demo_spend_cap,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """The settings from the environment and ROOT/.env, read once per process."""
    return Settings()
