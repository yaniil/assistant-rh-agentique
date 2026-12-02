"""Chargement et découpage des documents RH (Markdown) en extraits citables."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str  # identifiant citable, ex. "conges#2"
    text: str
    title: str  # "Politique congés et absences — Altéa Conseil › RTT"
    source: str  # nom du fichier


def _slug(stem: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "-", stem.lower()).strip("-")


def split_markdown(text: str, source: str) -> list[Chunk]:
    """Découpe un document par section `##` ; l'introduction devient l'extrait #0."""
    doc_title = Path(source).stem
    sections: list[tuple[str, list[str]]] = [("Introduction", [])]
    for line in text.splitlines():
        if line.startswith("# ") and not line.startswith("## "):
            doc_title = line[2:].strip()
        elif line.startswith("## "):
            sections.append((line[3:].strip(), []))
        else:
            sections[-1][1].append(line)

    slug = _slug(Path(source).stem)
    chunks = []
    for i, (heading, lines) in enumerate(sections):
        body = "\n".join(lines).strip()
        if not body:
            continue
        title = f"{doc_title} › {heading}"
        chunks.append(Chunk(id=f"{slug}#{i}", text=f"{title}\n{body}", title=title, source=source))
    return chunks


def load_documents(docs_dir: Path) -> list[Chunk]:
    paths = sorted(p for p in Path(docs_dir).glob("**/*") if p.suffix.lower() in {".md", ".txt"})
    if not paths:
        raise FileNotFoundError(f"Aucun document .md/.txt trouvé dans {docs_dir}")
    chunks: list[Chunk] = []
    for path in paths:
        chunks.extend(split_markdown(path.read_text(encoding="utf-8"), path.name))
    return chunks
