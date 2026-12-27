from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from quantrag.ingestion.chunking import Parent, equation_tags, states_parameters
from quantrag.retrieval.docstore import DocumentStore
from quantrag.retrieval.encoders import DenseEncoder, SparseEncoder
from quantrag.retrieval.index import HybridIndex, SearchMode
from quantrag.retrieval.rerankers import Reranker
from quantrag.settings import Settings
from quantrag.text import count_tokens

Intent = Literal["explain", "implement"]


@dataclass
class Evidence:
    chunk_id: str
    parent_id: str
    doc_id: str
    title: str
    section: str
    text: str
    equations: list[str]
    states_parameters: bool
    retrieval_score: float
    relevance: float = 0.0


@dataclass
class Source:
    label: str
    doc_id: str
    title: str
    section: str
    text: str
    equations: list[str] = field(default_factory=list)
    relevance: float = 0.0

    def citation(self) -> str:
        equations = f", Eq. ({', '.join(self.equations)})" if self.equations else ""
        return f"[{self.label}] {self.title} - {self.section}{equations}"

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "doc_id": self.doc_id,
            "title": self.title,
            "section": self.section,
            "equations": self.equations,
            "relevance": round(self.relevance, 3),
            "citation": self.citation(),
        }


def _source(label: int, parent: Parent, relevance: float) -> Source:
    return Source(
        f"S{label}", parent.doc_id, parent.title, parent.section, parent.text, equation_tags(parent.text), relevance
    )


class Retriever:
    def __init__(
        self,
        settings: Settings,
        dense: DenseEncoder,
        sparse: SparseEncoder,
        index: HybridIndex,
        store: DocumentStore,
        reranker: Reranker | None,
    ) -> None:
        self.settings = settings
        self.dense = dense
        self.sparse = sparse
        self.index = index
        self.store = store
        self.reranker = reranker

    def search(
        self, query: str, *, doc_id: str | None = None, mode: SearchMode = "hybrid", rerank: bool = True
    ) -> list[Evidence]:
        candidates = self.index.search(
            self.dense.embed_query(query),
            self.sparse.embed_query(query),
            limit=self.settings.fused_candidates,
            per_retriever=self.settings.candidates_per_retriever,
            doc_id=doc_id,
            mode=mode,
        )
        evidence = [
            Evidence(
                chunk_id=c.id,
                parent_id=c.payload["parent_id"],
                doc_id=c.payload["doc_id"],
                title=c.payload["title"],
                section=c.payload["section"],
                text=c.payload["text"],
                equations=list(c.payload.get("equations", [])),
                states_parameters=bool(c.payload.get("states_parameters")),
                retrieval_score=c.score,
            )
            for c in candidates
        ]
        if rerank and self.reranker is not None and evidence:
            for item, score in zip(evidence, self.reranker.score(query, [e.text for e in evidence])):
                item.relevance = score
            evidence.sort(key=lambda e: e.relevance, reverse=True)
        return evidence

    def build_context(self, evidence: list[Evidence], intent: Intent) -> list[Source]:
        if not evidence:
            return []
        if intent == "implement":
            return self._whole_method(evidence)
        return self._best_sections(evidence)

    def _best_sections(self, evidence: list[Evidence]) -> list[Source]:
        relevance = _best_relevance_per_parent(evidence)
        chosen = sorted(relevance, key=relevance.get, reverse=True)[: self.settings.explain_sections]
        parents = self.store.parents(chosen)
        return [_source(i, parents[pid], relevance[pid]) for i, pid in enumerate(chosen, start=1) if pid in parents]

    def _whole_method(self, evidence: list[Evidence]) -> list[Source]:
        top = max(evidence, key=lambda e: e.relevance)
        relevance = _best_relevance_per_parent([e for e in evidence if e.doc_id == top.doc_id])
        sections = self.store.parents_of(top.doc_id)
        useful = [p for p in sections if p.id in relevance or states_parameters(p.text.split("\n\n", 1)[-1])]
        ranked = sorted(useful, key=lambda p: (p.id not in relevance, -relevance.get(p.id, 0.0), p.position))

        chosen: list[Parent] = []
        used = 0
        for parent in ranked:
            size = count_tokens(parent.text)
            if chosen and used + size > self.settings.build_context_tokens:
                continue
            chosen.append(parent)
            used += size
        chosen.sort(key=lambda p: p.position)
        return [_source(i, p, relevance.get(p.id, 0.0)) for i, p in enumerate(chosen, start=1)]


def _best_relevance_per_parent(evidence: list[Evidence]) -> dict[str, float]:
    best: dict[str, float] = {}
    for item in evidence:
        best[item.parent_id] = max(best.get(item.parent_id, float("-inf")), item.relevance)
    return best


def merge_evidence(previous: list[Evidence], new: list[Evidence]) -> list[Evidence]:
    merged: dict[str, Evidence] = {e.chunk_id: e for e in previous}
    for item in new:
        if item.chunk_id not in merged or item.relevance > merged[item.chunk_id].relevance:
            merged[item.chunk_id] = item
    return sorted(merged.values(), key=lambda e: e.relevance, reverse=True)
