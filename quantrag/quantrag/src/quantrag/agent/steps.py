from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from quantrag.llm.clients import LLM, LLMError, ask_structured
from quantrag.llm.prompts import RewrittenQuery, RouteDecision, rewrite_messages, route_messages
from quantrag.observability import log
from quantrag.retrieval.retriever import Evidence, Intent

Grade = Literal["correct", "ambiguous", "incorrect"]

_BUILD_WORDS = re.compile(
    r"\b(implement\w*|code|coding|build|write|generate|backtest\w*|scaffold\w*|class|script)\b", re.IGNORECASE
)

_INSTRUCTION_WORDS = re.compile(
    r"\b(implement\w*|code|coding|build|write|generate|backtest\w*|scaffold\w*|class|script|python|"
    r"explain|describe|please|from the paper|in the paper|as an?)\b",
    re.IGNORECASE,
)


def search_query(question: str) -> str:
    cleaned = re.sub(r"\s+", " ", _INSTRUCTION_WORDS.sub(" ", question)).strip(" ,.")
    return cleaned if len(cleaned) >= 3 else question


GLOSSARY = {
    "mean reversion": "z-score rolling mean standard deviation Bollinger band",
    "bollinger": "z-score rolling mean standard deviation band",
    "pairs": "spread hedge ratio cointegration Ornstein-Uhlenbeck",
    "stat arb": "statistical arbitrage spread cointegration",
    "half-life": "speed of mean reversion Ornstein-Uhlenbeck theta",
    "ornstein": "mean-reverting spread AR(1) equilibrium",
    "momentum": "trend lookback return sign signal",
    "trend": "momentum lookback return sign",
    "volatility": "standard deviation variance sigma",
    "position siz": "weight leverage volatility target scaling",
    "classifier": "logistic regression probability features labels",
    "machine learning": "model features labels training window",
    "stop": "stop-loss close position",
}


class Router:
    def __init__(self, llm: LLM | None = None) -> None:
        self.llm = llm

    def route(self, question: str, requested: Intent | None = None) -> tuple[Intent, str]:
        if requested in ("explain", "implement"):
            return requested, "requested"
        if self.llm is not None:
            try:
                return ask_structured(self.llm, route_messages(question), RouteDecision, "route").intent, "llm"
            except LLMError as exc:
                log.warning("router fell back to keywords", extra={"error": str(exc)})
        return ("implement" if _BUILD_WORDS.search(question) else "explain"), "keywords"


@dataclass
class GradeResult:
    grade: Grade
    best: float
    kept: list[Evidence]


def grade_evidence(evidence: list[Evidence], upper: float, lower: float) -> GradeResult:
    if not evidence:
        return GradeResult("incorrect", 0.0, [])
    best = max(e.relevance for e in evidence)
    kept = [e for e in evidence if e.relevance >= lower]
    if best >= upper:
        return GradeResult("correct", best, kept)
    if best >= lower:
        return GradeResult("ambiguous", best, kept)
    return GradeResult("incorrect", best, [])


def expand_with_glossary(question: str) -> str:
    lowered = question.lower()
    extra = " ".join(terms for key, terms in GLOSSARY.items() if key in lowered)
    return f"{question} {extra}".strip()


class QueryRewriter:
    def __init__(self, llm: LLM | None = None) -> None:
        self.llm = llm

    def rewrite(self, question: str, tried: list[str], evidence: list[Evidence]) -> tuple[str, str]:
        if self.llm is not None:
            try:
                messages = rewrite_messages(question, tried, [e.text for e in evidence])
                query = ask_structured(self.llm, messages, RewrittenQuery, "rewrite").query
                if query not in tried:
                    return query, "llm"
            except LLMError as exc:
                log.warning("query rewrite fell back to glossary", extra={"error": str(exc)})
        base = search_query(question)
        expanded = expand_with_glossary(base)
        if expanded not in tried:
            return expanded, "glossary"
        return f"{base} method equation parameters", "generic"
