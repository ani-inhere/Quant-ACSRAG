from __future__ import annotations

import operator
from collections.abc import Callable
from functools import wraps
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from quantrag.agent.steps import Grade, QueryRewriter, Router, grade_evidence, search_query
from quantrag.llm.clients import LLM
from quantrag.llm.prompts import INSUFFICIENT, answer_messages
from quantrag.observability import Stopwatch
from quantrag.retrieval.retriever import Evidence, Intent, Retriever, Source, merge_evidence
from quantrag.settings import Settings
from quantrag.verification.verifier import AnswerVerifier, Verdict


class RAGState(TypedDict, total=False):
    question: str
    requested_intent: Intent | None
    interface: str | None
    smoke_data: str | None
    doc_id: str | None
    intent: Intent
    query: str
    queries: list[str]
    evidence: list[Evidence]
    grade: Grade
    retrieval_round: int
    sources: list[Source]
    answer: str
    verdict: Verdict | None
    revision: int
    status: str
    trace: Annotated[list[dict[str, Any]], operator.add]


def traced(step: str) -> Callable:
    def decorate(fn: Callable[[Any, RAGState], dict]) -> Callable:
        @wraps(fn)
        def run(self, state: RAGState) -> dict:
            timer = Stopwatch()
            update = fn(self, state)
            event = {"step": step, "ms": timer.ms, **update.pop("_event", {})}
            return {**update, "trace": [event]}

        return run

    return decorate


class CorrectiveRAG:
    def __init__(
        self,
        settings: Settings,
        retriever: Retriever,
        llm: LLM,
        verifier: AnswerVerifier,
        router: Router,
        rewriter: QueryRewriter,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm = llm
        self.verifier = verifier
        self.router = router
        self.rewriter = rewriter
        self.graph = self._build()

    def _build(self):
        graph = StateGraph(RAGState)
        graph.add_node("route", self.route)
        graph.add_node("retrieve", self.retrieve)
        graph.add_node("grade", self.grade)
        graph.add_node("rewrite", self.rewrite)
        graph.add_node("build_context", self.build_context)
        graph.add_node("generate", self.generate)
        graph.add_node("verify", self.verify)
        graph.add_node("abstain", self.abstain)
        graph.add_node("finalize", self.finalize)

        graph.add_edge(START, "route")
        graph.add_edge("route", "retrieve")
        graph.add_edge("retrieve", "grade")
        graph.add_conditional_edges("grade", self.after_grading, ["build_context", "rewrite", "abstain"])
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("build_context", "generate")
        graph.add_edge("generate", "verify")
        graph.add_conditional_edges("verify", self.after_verification, ["generate", "finalize"])
        graph.add_edge("abstain", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile()

    def initial_state(
        self,
        question: str,
        intent: Intent | None = None,
        interface: str | None = None,
        doc_id: str | None = None,
        smoke_data: str | None = None,
    ) -> RAGState:
        return RAGState(
            question=question,
            requested_intent=intent,
            interface=interface,
            smoke_data=smoke_data,
            doc_id=doc_id,
            queries=[],
            evidence=[],
            retrieval_round=0,
            revision=0,
            verdict=None,
            trace=[],
        )

    def run(self, question: str, **options) -> RAGState:
        return self.graph.invoke(self.initial_state(question, **options))

    def stream(self, question: str, **options):
        yield from self.graph.stream(self.initial_state(question, **options), stream_mode="updates")

    @traced("route")
    def route(self, state: RAGState) -> dict:
        intent, decided_by = self.router.route(state["question"], state.get("requested_intent"))
        query = search_query(state["question"])
        return {
            "intent": intent,
            "query": query,
            "_event": {"intent": intent, "decided_by": decided_by, "query": query},
        }

    @traced("retrieve")
    def retrieve(self, state: RAGState) -> dict:
        found = self.retriever.search(state["query"], doc_id=state.get("doc_id"))
        evidence = merge_evidence(state.get("evidence", []), found)
        return {
            "evidence": evidence,
            "queries": [*state.get("queries", []), state["query"]],
            "_event": {"query": state["query"], "candidates": len(found)},
        }

    @traced("grade")
    def grade(self, state: RAGState) -> dict:
        result = grade_evidence(state["evidence"], self.settings.relevance_upper, self.settings.relevance_lower)
        return {
            "grade": result.grade,
            "evidence": result.kept,
            "_event": {"grade": result.grade, "best_relevance": round(result.best, 3), "kept": len(result.kept)},
        }

    def after_grading(self, state: RAGState) -> str:
        rounds_left = state["retrieval_round"] < self.settings.max_retrieval_rounds
        if state["grade"] == "correct":
            return "build_context"
        if rounds_left:
            return "rewrite"
        return "build_context" if state["grade"] == "ambiguous" else "abstain"

    @traced("rewrite")
    def rewrite(self, state: RAGState) -> dict:
        query, method = self.rewriter.rewrite(state["question"], state["queries"], state.get("evidence", []))
        return {
            "query": query,
            "retrieval_round": state["retrieval_round"] + 1,
            "_event": {"query": query, "method": method, "after": state["grade"]},
        }

    @traced("build_context")
    def build_context(self, state: RAGState) -> dict:
        sources = self.retriever.build_context(state["evidence"], state["intent"])
        return {"sources": sources, "_event": {"sources": [s.citation() for s in sources]}}

    @traced("generate")
    def generate(self, state: RAGState) -> dict:
        verdict = state.get("verdict")
        revising = verdict is not None and not verdict.passed
        messages = answer_messages(
            state["question"],
            state["sources"],
            state["intent"],
            state.get("interface"),
            feedback=verdict.feedback() if revising else None,
            previous_answer=state.get("answer") if revising else None,
        )
        answer = self.llm.chat(messages, task="revise" if revising else "answer")
        revision = state["revision"] + (1 if revising else 0)
        return {"answer": answer, "revision": revision, "_event": {"revision": revision, "chars": len(answer)}}

    @traced("verify")
    def verify(self, state: RAGState) -> dict:
        verdict = self.verifier.verify(
            state["answer"], state["sources"], state["intent"], state.get("interface"), state.get("smoke_data")
        )
        return {
            "verdict": verdict,
            "_event": {
                "passed": verdict.passed,
                "refused": verdict.refused,
                "issues": [i.kind for i in verdict.issues],
            },
        }

    def after_verification(self, state: RAGState) -> str:
        verdict = state["verdict"]
        if verdict.passed or state["revision"] >= self.settings.max_revisions:
            return "finalize"
        return "generate"

    @traced("abstain")
    def abstain(self, state: RAGState) -> dict:
        return {"answer": INSUFFICIENT, "sources": [], "verdict": Verdict(refused=True), "_event": {}}

    @traced("finalize")
    def finalize(self, state: RAGState) -> dict:
        verdict = state.get("verdict")
        if verdict is None or verdict.refused:
            status = "abstained"
        elif verdict.passed:
            status = "verified"
        else:
            status = "unverified"
        return {"status": status, "_event": {"status": status}}


def summarize(state: RAGState) -> dict:
    verdict = state.get("verdict")
    return {
        "status": state.get("status"),
        "intent": state.get("intent"),
        "answer": state.get("answer"),
        "sources": [s.as_dict() for s in state.get("sources", [])],
        "verification": verdict.as_dict() if verdict else None,
        "queries": state.get("queries", []),
        "retrieval_rounds": state.get("retrieval_round", 0),
        "revisions": state.get("revision", 0),
        "trace": state.get("trace", []),
    }
