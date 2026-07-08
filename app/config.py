"""
Centralized application configuration.

All environment-dependent values are read once here via pydantic-settings
so the rest of the codebase never touches os.environ directly.
"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Grok (xAI) — OpenAI-compatible API
    grok_api_key: str = "MISSING_KEY"
    grok_base_url: str = "https://api.x.ai/v1"
    grok_model: str = "grok-2-latest"

    # App
    log_level: str = "INFO"
    cache_ttl_seconds: int = 3600
    llm_max_retries: int = 3
    llm_timeout_seconds: int = 60

    # RAG
    rag_top_k: int = 4


@lru_cache
def get_settings() -> Settings:
    return Settings()
