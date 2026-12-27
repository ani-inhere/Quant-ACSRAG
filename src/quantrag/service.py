from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from quantrag.agent.graph import CorrectiveRAG, summarize
from quantrag.agent.steps import QueryRewriter, Router
from quantrag.ingestion.pipeline import Ingestor, IngestResult
from quantrag.llm.clients import LLM, build_llm
from quantrag.observability import configure_logging
from quantrag.retrieval.docstore import DocumentStore
from quantrag.retrieval.encoders import build_encoders
from quantrag.retrieval.index import HybridIndex, connect
from quantrag.retrieval.rerankers import build_reranker
from quantrag.retrieval.retriever import Intent, Retriever
from quantrag.security import netguard
from quantrag.settings import Settings
from quantrag.verification.sandbox import Sandbox
from quantrag.verification.verifier import AnswerVerifier


class QuantRAG:
    def __init__(self, settings: Settings | None = None, *, llm: LLM | None = None) -> None:
        self.settings = settings = settings or Settings()
        configure_logging(settings.log_level, settings.json_logs)
        if settings.offline_guard:
            netguard.enable(settings.service_hosts())

        settings.storage_dir.mkdir(parents=True, exist_ok=True)
        dense, sparse = build_encoders(settings)
        location = settings.qdrant_location
        self.index = HybridIndex(
            connect(location, settings.storage_dir),
            settings.collection,
            is_server=bool(location and location.startswith("http")),
        )
        self.store = DocumentStore(settings.storage_dir / "quantrag.db")
        self.retriever = Retriever(settings, dense, sparse, self.index, self.store, build_reranker(settings))
        self.ingestor = Ingestor(settings, dense, sparse, self.index, self.store)
        self.llm = llm or build_llm(settings)

        sandbox = (
            Sandbox(settings.sandbox_timeout, settings.storage_dir / "sandbox") if settings.run_generated_code else None
        )
        self.agent = CorrectiveRAG(
            settings,
            self.retriever,
            self.llm,
            AnswerVerifier(sandbox),
            Router(self.llm if settings.use_llm_router else None),
            QueryRewriter(self.llm if settings.use_llm_rewriter else None),
        )

    def ingest(self, target: Path, force: bool = False) -> list[IngestResult]:
        return self.ingestor.ingest_all(Path(target), force=force)

    def ask(
        self,
        question: str,
        *,
        intent: Intent | None = None,
        interface: str | None = None,
        doc_id: str | None = None,
        smoke_data: str | None = None,
    ) -> dict:
        state = self.agent.run(question, intent=intent, interface=interface, doc_id=doc_id, smoke_data=smoke_data)
        return summarize(state)

    def stream(
        self,
        question: str,
        *,
        intent: Intent | None = None,
        interface: str | None = None,
        doc_id: str | None = None,
        smoke_data: str | None = None,
    ) -> Iterator[dict]:
        seen = 0
        state = None
        for state in self.agent.graph.stream(
            self.agent.initial_state(
                question, intent=intent, interface=interface, doc_id=doc_id, smoke_data=smoke_data
            ),
            stream_mode="values",
        ):
            trace = state.get("trace", [])
            for event in trace[seen:]:
                yield {"type": "step", **event}
            seen = len(trace)
        if state is not None:
            yield {"type": "result", **summarize(state)}

    def documents(self) -> list[dict]:
        return self.store.documents()

    def health(self) -> dict:
        return {
            "vector_index": self.index.is_healthy(),
            "llm": self.llm.is_available(),
            "llm_model": self.llm.model,
            "documents": len(self.store.documents()),
            "chunks": self.index.count(),
            "offline_guard": netguard.is_enabled(),
            "blocked_network_attempts": len(netguard.blocked_attempts),
        }

    def close(self) -> None:
        self.index.client.close()
