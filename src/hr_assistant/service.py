"""Assemblage des composants : index ChromaDB, SIRH, notifier n8n, LLM et graphe LangGraph."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from hr_assistant.agent import build_agent, summarize_turn
from hr_assistant.config import Settings
from hr_assistant.embeddings import build_embeddings
from hr_assistant.hris import HRIS
from hr_assistant.ingestion import load_documents
from hr_assistant.llm import build_llm
from hr_assistant.notifier import N8nNotifier
from hr_assistant.retriever import HRDocumentIndex
from hr_assistant.tools import build_tools


class HRAssistant:
    def __init__(
        self,
        settings: Settings,
        llm: BaseChatModel | None = None,
        notifier: N8nNotifier | None = None,
        today: Callable[[], date] = date.today,
    ) -> None:
        self.settings = settings
        self.index = HRDocumentIndex(
            build_embeddings(settings),
            persist_dir=str(settings.chroma_dir) if settings.chroma_dir else None,
            collection_name=settings.resolved_collection_name,
        )
        if self.index.count() == 0:
            self.ingest()
        self.hris = HRIS.from_json(settings.hris_path)
        self.notifier = notifier or N8nNotifier(settings.n8n_webhook_url)
        tools = build_tools(self.index, self.hris, self.notifier, settings.top_k, today)
        self.graph = build_agent(
            llm or build_llm(settings),
            tools,
            checkpointer=InMemorySaver(),
            max_citation_retries=settings.max_citation_retries,
            today=today,
        )

    def ingest(self) -> int:
        return self.index.rebuild(load_documents(self.settings.docs_dir))

    def ask(self, employee_id: str, message: str, thread_id: str = "default") -> dict:
        self.hris.get_employee(employee_id)  # lève HRISError si inconnu
        config = {
            # Fil de conversation cloisonné par salarié.
            "configurable": {"employee_id": employee_id, "thread_id": f"{employee_id}:{thread_id}"},
            "recursion_limit": 20,
        }
        state = self.graph.invoke({"messages": [HumanMessage(message)]}, config)
        return summarize_turn(state["messages"])
