from __future__ import annotations

import math
from collections import Counter
from typing import Protocol

from quantrag.settings import Settings
from quantrag.text import tokenize


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class CrossEncoderReranker:
    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name, cache_dir=cache_dir)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [sigmoid(float(logit)) for logit in self._model.rerank(query, passages)]


class LexicalReranker:
    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        documents = [tokenize(p) for p in passages]
        terms = set(tokenize(query))
        if not terms:
            return [0.0] * len(passages)

        n = len(documents)
        document_frequency = Counter(term for doc in documents for term in set(doc))
        idf = {t: math.log(1 + (n - document_frequency[t] + 0.5) / (document_frequency[t] + 0.5)) for t in terms}
        total_weight = sum(idf.values())
        average_length = sum(len(d) for d in documents) / n or 1.0

        scores = []
        for doc in documents:
            tf = Counter(doc)
            coverage = sum(idf[t] for t in terms if tf[t]) / total_weight
            bm25 = sum(
                idf[t] * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(doc) / average_length)) for t in terms if tf[t]
            )
            scores.append((coverage, bm25))
        best_bm25 = max(b for _, b in scores) or 1.0
        return [coverage * (0.7 + 0.3 * bm25 / best_bm25) for coverage, bm25 in scores]


def build_reranker(settings: Settings) -> Reranker:
    if settings.reranker_backend == "lexical":
        return LexicalReranker()
    return CrossEncoderReranker(settings.reranker_model, str(settings.model_cache))
