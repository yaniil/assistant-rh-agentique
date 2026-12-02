"""Garde-fous : détection d'injection de prompt et vérification des citations."""

from __future__ import annotations

import re
from dataclasses import dataclass

from hr_assistant.embeddings import normalize

_INJECTION_PATTERNS = [
    r"\b(ignore|oublie|ignorez|oubliez|disregard|forget)\b.{0,40}\b(instructions?|consignes?|regles?|rules|prompt)\b",
    r"\b(prompt|message)\s+(systeme|system)\b",
    r"\bsystem\s+prompt\b",
    r"\b(tu es|vous etes|you are)\s+(maintenant|desormais|now)\b",
    r"\b(jailbreak|mode developpeur|developer mode|dan mode)\b",
    r"\b(revele|affiche|montre|reveal|print)\b.{0,30}\b(instructions?|prompt|consignes?)\b",
    r"<\s*/?\s*(system|instructions?)\s*>",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE | re.DOTALL)

# Identifiant d'extrait cité : [conges#2]
CITATION_RE = re.compile(r"\[([a-z0-9_-]+#\d+)\]")


def looks_like_prompt_injection(text: str) -> bool:
    return bool(_INJECTION_RE.search(normalize(text)))


@dataclass(frozen=True)
class CitationCheck:
    ok: bool
    cited: frozenset[str]
    unknown: frozenset[str]
    reason: str = ""


def check_citations(answer: str, retrieved_ids: set[str]) -> CitationCheck:
    """Une réponse fondée sur les documents doit citer au moins un extrait, et uniquement
    des extraits réellement récupérés pendant le tour."""
    cited = frozenset(CITATION_RE.findall(answer))
    unknown = frozenset(cited - retrieved_ids)
    if unknown:
        return CitationCheck(
            False,
            cited,
            unknown,
            f"Sources citées mais non récupérées : {', '.join(sorted(unknown))}.",
        )
    if retrieved_ids and not cited:
        return CitationCheck(
            False,
            cited,
            unknown,
            "La réponse s'appuie sur les documents RH mais ne cite aucune source.",
        )
    return CitationCheck(True, cited, unknown)
