from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["mistral", "anthropic", "openai", "groq"]

DEFAULT_MODELS: dict[str, str] = {
    "mistral": "mistral-large-latest",
    "anthropic": "claude-opus-5-5",
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Fournisseur du LLM de chat et modèle (vide = modèle par défaut du fournisseur).
    llm_provider: LLMProvider = "mistral"
    llm_model: str | None = None

    mistral_api_key: str | None = None
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    groq_api_key: str | None = None

    # Encodeur des documents (vide = Mistral ou OpenAI si une clé existe, sinon hashing local).
    embeddings_provider: Literal["mistral", "openai", "hashing"] | None = None

    chroma_dir: Path | None = Path(".chroma")
    collection_name: str = "hr_documents"
    docs_dir: Path = Path("data/docs")
    hris_path: Path = Path("data/hris.json")

    n8n_webhook_url: str | None = None
    top_k: int = 4
    max_citation_retries: int = 1

    @property
    def resolved_llm_model(self) -> str:
        return self.llm_model or DEFAULT_MODELS[self.llm_provider]

    @property
    def llm_api_key(self) -> str | None:
        return getattr(self, f"{self.llm_provider}_api_key")

    @property
    def resolved_collection_name(self) -> str:
        """Une collection par encodeur : changer d'encodeur ne mélange pas les dimensions."""
        return f"{self.collection_name}_{self.resolved_embeddings_provider}"

    @property
    def resolved_embeddings_provider(self) -> str:
        if self.embeddings_provider:
            return self.embeddings_provider
        if self.mistral_api_key:
            return "mistral"
        if self.openai_api_key:
            return "openai"
        return "hashing"


@lru_cache
def get_settings() -> Settings:
    return Settings()
