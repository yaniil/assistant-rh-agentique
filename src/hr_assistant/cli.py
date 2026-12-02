"""CLI : `assistant-rh ingest` et `assistant-rh chat --employee E001`."""

from __future__ import annotations

import argparse
import uuid

from hr_assistant.config import get_settings
from hr_assistant.ingestion import load_documents
from hr_assistant.service import HRAssistant


def main() -> None:
    parser = argparse.ArgumentParser(prog="assistant-rh")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="(Ré)indexer les documents RH dans ChromaDB")
    chat = sub.add_parser("chat", help="Discuter avec l'assistant dans le terminal")
    chat.add_argument("--employee", default="E001")
    args = parser.parse_args()

    settings = get_settings()
    if args.command == "ingest":
        from hr_assistant.embeddings import build_embeddings
        from hr_assistant.retriever import HRDocumentIndex

        index = HRDocumentIndex(
            build_embeddings(settings), str(settings.chroma_dir), settings.resolved_collection_name
        )
        n = index.rebuild(load_documents(settings.docs_dir))
        print(f"{n} extraits indexés depuis {settings.docs_dir}")
        return

    assistant = HRAssistant(settings)
    thread = uuid.uuid4().hex
    print("Assistant RH — tapez 'q' pour quitter.")
    while (question := input("\nVous > ").strip()) not in {"q", "quit", "exit"}:
        if not question:
            continue
        result = assistant.ask(args.employee, question, thread)
        print(f"\nAssistant > {result['answer']}")
        for src in result["sources"]:
            print(f"  · [{src['id']}] {src['title']}")
        for action in result["actions"]:
            print(f"  ✔ {action['type']} {action['id']} (n8n : {action['notification']})")


if __name__ == "__main__":
    main()
