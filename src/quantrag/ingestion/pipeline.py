from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from quantrag.ingestion.chunking import chunk_markdown
from quantrag.ingestion.parsing import document_id, file_hash, find_documents, read_document
from quantrag.observability import Stopwatch, log
from quantrag.retrieval.docstore import DocumentStore
from quantrag.retrieval.encoders import DenseEncoder, SparseEncoder
from quantrag.retrieval.index import HybridIndex
from quantrag.settings import Settings


@dataclass
class IngestResult:
    doc_id: str
    title: str
    status: str
    parents: int
    children: int
    ms: float

    def as_dict(self) -> dict:
        return asdict(self)


class Ingestor:
    def __init__(
        self,
        settings: Settings,
        dense: DenseEncoder,
        sparse: SparseEncoder,
        index: HybridIndex,
        store: DocumentStore,
    ) -> None:
        self.settings = settings
        self.dense = dense
        self.sparse = sparse
        self.index = index
        self.store = store

    def ingest(self, path: Path, force: bool = False) -> IngestResult:
        timer = Stopwatch()
        path = Path(path)
        doc_id = document_id(path)
        digest = file_hash(path)

        known = self.store.document(doc_id)
        if known and known["content_hash"] == digest and not force and self.index.count(doc_id) == known["children"]:
            return IngestResult(doc_id, known["title"], "unchanged", known["parents"], known["children"], timer.ms)

        markdown = read_document(path, cache_dir=self.settings.storage_dir / "markdown")
        chunked = chunk_markdown(markdown, doc_id, self.settings.parent_tokens, self.settings.child_tokens)
        texts = [child.text for child in chunked.children]

        self.index.ensure_collection(self.dense.dimension)
        self.index.delete_document(doc_id)
        self.index.upsert(chunked.children, self.dense.embed_documents(texts), self.sparse.embed_documents(texts))
        self.store.save(chunked, source=str(path), content_hash=digest)

        result = IngestResult(doc_id, chunked.title, "indexed", len(chunked.parents), len(chunked.children), timer.ms)
        log.info("document indexed", extra=result.as_dict())
        return result

    def ingest_all(self, target: Path, force: bool = False) -> list[IngestResult]:
        return [self.ingest(path, force=force) for path in find_documents(target)]

    def remove(self, doc_id: str) -> bool:
        self.index.delete_document(doc_id)
        return self.store.delete(doc_id)
