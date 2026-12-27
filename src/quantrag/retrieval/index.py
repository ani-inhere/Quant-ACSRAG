from __future__ import annotations

import threading
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from qdrant_client import QdrantClient, models

from quantrag.ingestion.chunking import Child
from quantrag.retrieval.encoders import SparseVector

SearchMode = Literal["hybrid", "dense", "sparse"]
DENSE = "dense"
SPARSE = "sparse"


@dataclass
class Candidate:
    id: str
    score: float
    payload: dict[str, Any]


def connect(location: str | None, storage_dir: Path) -> QdrantClient:
    if location is None:
        path = storage_dir / "qdrant"
        path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(path))
    if location == ":memory:":
        return QdrantClient(location=":memory:")
    return QdrantClient(url=location, timeout=30)


def _only(doc_id: str) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])


class HybridIndex:
    def __init__(self, client: QdrantClient, collection: str, is_server: bool = False) -> None:
        self.client = client
        self.collection = collection
        self.is_server = is_server
        self._lock = nullcontext() if is_server else threading.RLock()

    def _exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def ensure_collection(self, dimension: int) -> None:
        with self._lock:
            if self._exists():
                return
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={DENSE: models.VectorParams(size=dimension, distance=models.Distance.COSINE)},
                sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
            if self.is_server:
                self.client.create_payload_index(self.collection, "doc_id", models.PayloadSchemaType.KEYWORD)

    def upsert(
        self, children: list[Child], dense: list[list[float]], sparse: list[SparseVector], batch_size: int = 128
    ) -> None:
        points = [
            models.PointStruct(
                id=child.id,
                vector={DENSE: d, SPARSE: models.SparseVector(indices=s.indices, values=s.values)},
                payload={
                    "doc_id": child.doc_id,
                    "parent_id": child.parent_id,
                    "title": child.title,
                    "section": child.section,
                    "text": child.text,
                    "equations": child.equations,
                    "states_parameters": child.states_parameters,
                },
            )
            for child, d, s in zip(children, dense, sparse)
        ]
        with self._lock:
            for start in range(0, len(points), batch_size):
                self.client.upsert(self.collection, points[start : start + batch_size], wait=True)

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            if self._exists():
                self.client.delete(self.collection, models.FilterSelector(filter=_only(doc_id)))

    def search(
        self,
        dense: list[float],
        sparse: SparseVector,
        *,
        limit: int,
        per_retriever: int,
        doc_id: str | None = None,
        mode: SearchMode = "hybrid",
    ) -> list[Candidate]:
        sparse_query = models.SparseVector(indices=sparse.indices, values=sparse.values)
        query_filter = _only(doc_id) if doc_id else None
        if mode == "dense":
            request = dict(query=dense, using=DENSE, query_filter=query_filter)
        elif mode == "sparse":
            request = dict(query=sparse_query, using=SPARSE, query_filter=query_filter)
        else:
            request = dict(
                prefetch=[
                    models.Prefetch(query=dense, using=DENSE, limit=per_retriever, filter=query_filter),
                    models.Prefetch(query=sparse_query, using=SPARSE, limit=per_retriever, filter=query_filter),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
            )
        with self._lock:
            if not self._exists():
                return []
            result = self.client.query_points(self.collection, limit=limit, with_payload=True, **request)
        return [Candidate(str(p.id), float(p.score), dict(p.payload or {})) for p in result.points]

    def count(self, doc_id: str | None = None) -> int:
        with self._lock:
            if not self._exists():
                return 0
            query_filter = _only(doc_id) if doc_id else None
            return int(self.client.count(self.collection, count_filter=query_filter, exact=True).count)

    def is_healthy(self) -> bool:
        try:
            with self._lock:
                self.client.get_collections()
            return True
        except Exception:
            return False
