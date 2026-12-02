"""Index vectoriel ChromaDB des documents RH."""

from __future__ import annotations

from dataclasses import dataclass

import chromadb
from langchain_core.embeddings import Embeddings

from hr_assistant.ingestion import Chunk


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float  # similarité cosinus (1 = identique)


class HRDocumentIndex:
    def __init__(
        self,
        embeddings: Embeddings,
        persist_dir: str | None = None,
        collection_name: str = "hr_documents",
    ) -> None:
        self.embeddings = embeddings
        settings = chromadb.Settings(anonymized_telemetry=False)
        self.client = (
            chromadb.PersistentClient(path=str(persist_dir), settings=settings)
            if persist_dir
            else chromadb.EphemeralClient(settings=settings)
        )
        self.collection_name = collection_name
        self.collection = self._get_collection()

    def _get_collection(self):
        # Les embeddings sont calculés par nous : aucune fonction d'embedding côté Chroma.
        return self.client.get_or_create_collection(
            self.collection_name, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def count(self) -> int:
        return self.collection.count()

    def rebuild(self, chunks: list[Chunk]) -> int:
        """Réindexe entièrement la base documentaire (supprime les extraits obsolètes)."""
        self.client.delete_collection(self.collection_name)
        self.collection = self._get_collection()
        if not chunks:
            return 0
        self.collection.add(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=self.embeddings.embed_documents([c.text for c in chunks]),
            metadatas=[{"title": c.title, "source": c.source} for c in chunks],
        )
        return len(chunks)

    def search(self, query: str, k: int = 4) -> list[SearchResult]:
        if self.count() == 0:
            return []
        res = self.collection.query(
            query_embeddings=[self.embeddings.embed_query(query)],
            n_results=min(k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        results = []
        for id_, doc, meta, dist in zip(
            res["ids"][0],
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
            strict=True,
        ):
            chunk = Chunk(id=id_, text=doc, title=meta["title"], source=meta["source"])
            results.append(SearchResult(chunk=chunk, score=1.0 - dist))
        return results
