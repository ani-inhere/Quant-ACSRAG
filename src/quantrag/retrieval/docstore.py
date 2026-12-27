from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from quantrag.ingestion.chunking import ChunkedDocument, Parent

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    parents INTEGER NOT NULL,
    children INTEGER NOT NULL,
    ingested_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS parents (
    parent_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    section TEXT NOT NULL,
    position INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS parents_by_doc ON parents(doc_id, position);
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    target TEXT NOT NULL,
    status TEXT NOT NULL,
    result TEXT,
    error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""


class DocumentStore:
    def __init__(self, path: Path | None = None) -> None:
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path) if path else ":memory:", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            if path is not None:
                self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript(_SCHEMA)

    @contextmanager
    def _transaction(self):
        with self._lock, self._db:
            yield self._db

    def _rows(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def content_hash(self, doc_id: str) -> str | None:
        rows = self._rows("SELECT content_hash FROM documents WHERE doc_id = ?", (doc_id,))
        return rows[0]["content_hash"] if rows else None

    def save(self, document: ChunkedDocument, source: str, content_hash: str) -> None:
        with self._transaction() as db:
            db.execute("DELETE FROM documents WHERE doc_id = ?", (document.doc_id,))
            db.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    document.doc_id,
                    document.title,
                    source,
                    content_hash,
                    len(document.parents),
                    len(document.children),
                    time.time(),
                ),
            )
            db.executemany(
                "INSERT INTO parents VALUES (?, ?, ?, ?, ?, ?)",
                [(p.id, p.doc_id, p.title, p.section, p.position, p.text) for p in document.parents],
            )

    def delete(self, doc_id: str) -> bool:
        with self._transaction() as db:
            return db.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,)).rowcount > 0

    def document(self, doc_id: str) -> dict[str, Any] | None:
        rows = self._rows("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
        return dict(rows[0]) if rows else None

    def documents(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._rows("SELECT * FROM documents ORDER BY doc_id")]

    def parents(self, parent_ids: list[str]) -> dict[str, Parent]:
        if not parent_ids:
            return {}
        marks = ",".join("?" * len(parent_ids))
        rows = self._rows(f"SELECT * FROM parents WHERE parent_id IN ({marks})", tuple(parent_ids))
        return {row["parent_id"]: _parent(row) for row in rows}

    def parents_of(self, doc_id: str) -> list[Parent]:
        rows = self._rows("SELECT * FROM parents WHERE doc_id = ? ORDER BY position", (doc_id,))
        return [_parent(row) for row in rows]

    def create_job(self, kind: str, target: str) -> str:
        job_id = uuid.uuid4().hex
        now = time.time()
        with self._transaction() as db:
            db.execute(
                "INSERT INTO jobs VALUES (?, ?, ?, 'queued', NULL, NULL, ?, ?)",
                (job_id, kind, target, now, now),
            )
        return job_id

    def update_job(self, job_id: str, status: str, result: Any = None, error: str | None = None) -> None:
        with self._transaction() as db:
            db.execute(
                "UPDATE jobs SET status = ?, result = ?, error = ?, updated_at = ? WHERE job_id = ?",
                (status, None if result is None else json.dumps(result), error, time.time(), job_id),
            )

    def job(self, job_id: str) -> dict[str, Any] | None:
        rows = self._rows("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        if not rows:
            return None
        job = dict(rows[0])
        job["result"] = json.loads(job["result"]) if job["result"] else None
        return job


def _parent(row: sqlite3.Row) -> Parent:
    return Parent(row["parent_id"], row["doc_id"], row["title"], row["section"], row["position"], row["text"])
