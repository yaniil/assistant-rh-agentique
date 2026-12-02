"""Embeddings : Mistral ou OpenAI en production, hashing local hors ligne et en tests."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata

from langchain_core.embeddings import Embeddings

from hr_assistant.config import Settings

_STOPWORDS = {
    "les",
    "des",
    "une",
    "est",
    "sont",
    "pour",
    "par",
    "dans",
    "sur",
    "avec",
    "que",
    "qui",
    "quoi",
    "aux",
    "ses",
    "son",
    "leur",
    "mais",
    "pas",
    "plus",
    "peut",
    "the",
    "and",
    "combien",
    "comment",
    "quel",
    "quelle",
    "quels",
    "quelles",
    "mon",
    "mes",
    "suis",
    "avoir",
    "faire",
    "elle",
    "ils",
    "nous",
    "vous",
    "cette",
    "ces",
    "entre",
    "tout",
    "tous",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", normalize(text))
    return [w for w in words if len(w) > 2 and w not in _STOPWORDS]


class HashingEmbeddings(Embeddings):
    """Embeddings déterministes par hachage de mots et de préfixes (sans réseau ni modèle)."""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        feats: list[str] = []
        for word in tokenize(text):
            feats.append(word)
            if len(word) > 5:  # préfixe : rapproche "congé" et "congés"
                feats.append("p:" + word[:5])
        return feats

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for feat in self._features(text):
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
            vec[h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def build_embeddings(settings: Settings) -> Embeddings:
    provider = settings.resolved_embeddings_provider
    if provider == "mistral":
        from langchain_mistralai import MistralAIEmbeddings

        return MistralAIEmbeddings(model="mistral-embed", api_key=settings.mistral_api_key)
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model="text-embedding-3-small", api_key=settings.openai_api_key)
    return HashingEmbeddings()
