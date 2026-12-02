from pathlib import Path

import pytest

from hr_assistant.embeddings import HashingEmbeddings
from hr_assistant.ingestion import load_documents, split_markdown
from hr_assistant.retriever import HRDocumentIndex

ROOT = Path(__file__).resolve().parents[1]


def test_split_markdown_ids_and_titles():
    text = "# Guide\n\nIntro.\n\n## Section A\n\nTexte A.\n\n## Vide\n\n## Section B\nTexte B."
    chunks = split_markdown(text, "Mon Guide.md")
    assert [c.id for c in chunks] == ["mon-guide#0", "mon-guide#1", "mon-guide#3"]
    assert chunks[1].title == "Guide › Section A"
    assert chunks[1].text.startswith("Guide › Section A\nTexte A.")


def test_load_documents_requires_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Combien de jours de télétravail par semaine ?", "teletravail#1"),
        ("Quel est le plafond pour un repas en déplacement ?", "notes_de_frais#2"),
        ("Combien de jours d'absence pour mon mariage ?", "conges#5"),
        ("Puis-je être dispensé de la mutuelle ?", "mutuelle_prevoyance#2"),
        ("Combien de RTT ai-je par an ?", "conges#4"),
    ],
)
def test_retrieval_top3(question, expected):
    index = HRDocumentIndex(HashingEmbeddings(), collection_name="test_retrieval")
    index.rebuild(load_documents(ROOT / "data" / "docs"))
    assert expected in [r.chunk.id for r in index.search(question, k=3)]


def test_rebuild_replaces_previous_index():
    index = HRDocumentIndex(HashingEmbeddings(), collection_name="test_rebuild")
    index.rebuild(load_documents(ROOT / "data" / "docs"))
    index.rebuild(split_markdown("# Doc\n\n## A\nContenu.", "doc.md"))
    assert index.count() == 1
