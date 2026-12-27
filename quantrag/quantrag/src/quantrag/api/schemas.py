from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    intent: Literal["explain", "implement"] | None = Field(
        default=None, description="Skip routing and force a mode. Leave empty to let the router decide."
    )
    interface: Literal["single", "portfolio"] | None = Field(
        default=None, description="Strategy interface the generated class must expose; enables the backtest check."
    )
    doc_id: str | None = Field(default=None, description="Restrict retrieval to one document.")


class Source(BaseModel):
    label: str
    doc_id: str
    title: str
    section: str
    equations: list[str]
    relevance: float
    citation: str


class QueryResponse(BaseModel):
    status: Literal["verified", "unverified", "abstained"]
    intent: str | None
    answer: str | None
    sources: list[Source]
    verification: dict[str, Any] | None
    queries: list[str]
    retrieval_rounds: int
    revisions: int
    trace: list[dict[str, Any]]


class IngestRequest(BaseModel):
    path: str | None = Field(default=None, description="File or folder inside the data directory.")
    force: bool = False


class Job(BaseModel):
    job_id: str
    kind: str
    target: str
    status: Literal["queued", "running", "done", "failed"]
    result: Any = None
    error: str | None = None
    created_at: float
    updated_at: float


class Document(BaseModel):
    doc_id: str
    title: str
    source: str
    content_hash: str
    parents: int
    children: int
    ingested_at: float
