from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from hr_assistant.config import Settings


def build_llm(settings: Settings) -> BaseChatModel:
    if not settings.mistral_api_key:
        raise RuntimeError("MISTRAL_API_KEY manquante : renseignez-la dans .env.")
    from langchain_mistralai import ChatMistralAI

    return ChatMistralAI(
        model=settings.mistral_model,
        api_key=settings.mistral_api_key,
        temperature=0,
        max_retries=2,
    )
