from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    mistral_api_key: str | None = None
    mistral_model: str = "mistral-large-latest"
    embeddings_provider: Literal["mistral", "hashing"] | None = None

    chroma_dir: Path | None = Path(".chroma")
    collection_name: str = "hr_documents"
    docs_dir: Path = Path("data/docs")
    hris_path: Path = Path("data/hris.json")

    n8n_webhook_url: str | None = None
    top_k: int = 4
    max_citation_retries: int = 1

    @property
    def resolved_embeddings_provider(self) -> str:
        if self.embeddings_provider:
            return self.embeddings_provider
        return "mistral" if self.mistral_api_key else "hashing"


@lru_cache
def get_settings() -> Settings:
    return Settings()
