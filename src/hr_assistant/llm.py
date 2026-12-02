"""LLM de chat interchangeable : Mistral (par défaut), Claude, OpenAI ou Groq."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from hr_assistant.config import Settings

_PACKAGES = {
    "mistral": "langchain-mistralai",
    "anthropic": "langchain-anthropic",
    "openai": "langchain-openai",
    "groq": "langchain-groq",
}


def build_llm(settings: Settings) -> BaseChatModel:
    provider, model, key = settings.llm_provider, settings.resolved_llm_model, settings.llm_api_key
    if not key:
        raise RuntimeError(
            f"Clé API manquante pour LLM_PROVIDER={provider} : renseignez "
            f"{provider.upper()}_API_KEY dans .env."
        )
    try:
        if provider == "mistral":
            from langchain_mistralai import ChatMistralAI

            return ChatMistralAI(model=model, api_key=key, temperature=0, max_retries=2)
        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic

            # Pas de temperature : non acceptée par les modèles Claude récents.
            return ChatAnthropic(model=model, api_key=key, max_tokens=16000, max_retries=2)
        if provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model=model, api_key=key, temperature=0, max_retries=2)
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, api_key=key, temperature=0, max_retries=2)
    except ImportError as exc:
        raise RuntimeError(
            f"Paquet manquant pour {provider} : pip install {_PACKAGES[provider]}"
        ) from exc
