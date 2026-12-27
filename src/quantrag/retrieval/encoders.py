from __future__ import annotations

import math
import zlib
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from quantrag.settings import Settings
from quantrag.text import tokenize

SPARSE_VOCABULARY = 2**20


@dataclass
class SparseVector:
    indices: list[int]
    values: list[float]


class DenseEncoder(Protocol):
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class SparseEncoder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[SparseVector]: ...
    def embed_query(self, text: str) -> SparseVector: ...


def _bucket(token: str, size: int) -> int:
    return zlib.crc32(token.encode("utf-8")) % size


class HashingDenseEncoder:
    def __init__(self, dimension: int = 2048) -> None:
        self.dimension = dimension

    def _encode(self, text: str) -> list[float]:
        tokens = tokenize(text)
        grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        vector = np.zeros(self.dimension, dtype=np.float32)
        for gram, count in Counter(grams).items():
            digest = zlib.crc32(gram.encode("utf-8"))
            sign = 1.0 if (digest >> 31) & 1 else -1.0
            vector[digest % self.dimension] += sign * (1.0 + math.log(count))
        norm = float(np.linalg.norm(vector))
        return (vector / norm if norm else vector).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class HashingBM25Encoder:
    def __init__(self, k1: float = 1.2, b: float = 0.75, average_length: float = 256.0) -> None:
        self.k1 = k1
        self.b = b
        self.average_length = average_length

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        vectors = []
        for text in texts:
            tokens = tokenize(text)
            norm = self.k1 * (1 - self.b + self.b * len(tokens) / self.average_length)
            weights: dict[int, float] = {}
            for token, tf in Counter(tokens).items():
                index = _bucket(token, SPARSE_VOCABULARY)
                weights[index] = weights.get(index, 0.0) + tf * (self.k1 + 1) / (tf + norm)
            vectors.append(SparseVector(list(weights), list(weights.values())))
        return vectors

    def embed_query(self, text: str) -> SparseVector:
        indices = sorted({_bucket(token, SPARSE_VOCABULARY) for token in tokenize(text)})
        return SparseVector(indices, [1.0] * len(indices))


class FastEmbedDenseEncoder:
    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name, cache_dir=cache_dir)
        self.dimension = TextEmbedding.get_embedding_size(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts, batch_size=32)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class FastEmbedSparseEncoder:
    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding(model_name, cache_dir=cache_dir)

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [SparseVector(e.indices.tolist(), e.values.tolist()) for e in self._model.embed(texts, batch_size=32)]

    def embed_query(self, text: str) -> SparseVector:
        embedding = next(iter(self._model.query_embed(text)))
        return SparseVector(embedding.indices.tolist(), embedding.values.tolist())


def build_encoders(settings: Settings) -> tuple[DenseEncoder, SparseEncoder]:
    if settings.embedding_backend == "hashing":
        return HashingDenseEncoder(), HashingBM25Encoder()
    cache = str(settings.model_cache)
    return FastEmbedDenseEncoder(settings.dense_model, cache), FastEmbedSparseEncoder(settings.sparse_model, cache)
