import pytest

from hr_assistant.config import Settings
from hr_assistant.llm import build_llm


def make(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


@pytest.mark.parametrize(
    ("provider", "key_field", "cls_name", "model"),
    [
        ("mistral", "mistral_api_key", "ChatMistralAI", "mistral-large-latest"),
        ("anthropic", "anthropic_api_key", "ChatAnthropic", "claude-opus-5-5"),
        ("openai", "openai_api_key", "ChatOpenAI", "gpt-4o-mini"),
        ("groq", "groq_api_key", "ChatGroq", "llama-3.3-70b-versatile"),
    ],
)
def test_build_llm_per_provider(provider, key_field, cls_name, model):
    pytest.importorskip(
        {
            "mistral": "langchain_mistralai",
            "anthropic": "langchain_anthropic",
            "openai": "langchain_openai",
            "groq": "langchain_groq",
        }[provider]
    )
    settings = make(llm_provider=provider, **{key_field: "test-key"})
    llm = build_llm(settings)
    assert type(llm).__name__ == cls_name
    assert settings.resolved_llm_model == model


def test_custom_model():
    assert make(llm_provider="groq", llm_model="autre").resolved_llm_model == "autre"


def test_missing_key_message():
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        build_llm(make(llm_provider="anthropic"))


def test_embeddings_provider_resolution():
    assert make().resolved_embeddings_provider == "hashing"
    assert make(openai_api_key="k").resolved_embeddings_provider == "openai"
    assert make(mistral_api_key="k", openai_api_key="k").resolved_embeddings_provider == "mistral"
