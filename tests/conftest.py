from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from hr_assistant.config import Settings
from hr_assistant.notifier import N8nNotifier
from hr_assistant.service import HRAssistant

ROOT = Path(__file__).resolve().parents[1]
TODAY = date(2026, 12, 2)  # un mercredi


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        mistral_api_key=None,
        embeddings_provider="hashing",
        chroma_dir=None,
        docs_dir=ROOT / "data" / "docs",
        hris_path=ROOT / "data" / "hris.json",
        collection_name="test_hr_documents",
        n8n_webhook_url=None,
    )


@pytest.fixture
def make_assistant(settings):
    def _make(llm) -> HRAssistant:
        return HRAssistant(settings, llm=llm, notifier=N8nNotifier(None), today=lambda: TODAY)

    return _make
