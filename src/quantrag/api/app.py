from __future__ import annotations

import json
import secrets
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader
from sse_starlette.sse import EventSourceResponse
from starlette.concurrency import iterate_in_threadpool

from quantrag import __version__
from quantrag.api.schemas import Document, IngestRequest, Job, QueryRequest, QueryResponse
from quantrag.ingestion.parsing import SUPPORTED_SUFFIXES, document_id
from quantrag.observability import Stopwatch, log, request_id
from quantrag.service import QuantRAG
from quantrag.settings import Settings

STATIC = Path(__file__).with_name("static")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def create_app(settings: Settings | None = None, system: QuantRAG | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.system = system or QuantRAG(settings or Settings())
        app.state.jobs = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")
        yield
        app.state.jobs.shutdown(wait=True)
        app.state.system.close()

    app = FastAPI(title="QuantRAG", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        token = request_id.set(request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12])
        timer = Stopwatch()
        try:
            response = await call_next(request)
        finally:
            log.info("request", extra={"method": request.method, "path": request.url.path, "ms": timer.ms})
        response.headers["X-Request-ID"] = request_id.get()
        response.headers["X-Process-Time-Ms"] = str(timer.ms)
        request_id.reset(token)
        return response

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        log.exception("unhandled error")
        return JSONResponse(status_code=500, content={"detail": "Internal error", "request_id": request_id.get()})

    def get_system(request: Request) -> QuantRAG:
        return request.app.state.system

    def require_key(request: Request, key: str | None = Depends(api_key_header)) -> None:
        expected = request.app.state.system.settings.api_key
        if expected and not (key and secrets.compare_digest(key, expected)):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key")

    protected = [Depends(require_key)]

    def submit_ingest(request: Request, target: Path, force: bool) -> Job:
        system = get_system(request)
        job_id = system.store.create_job("ingest", str(target))

        def work() -> None:
            system.store.update_job(job_id, "running")
            try:
                results = [r.as_dict() for r in system.ingest(target, force=force)]
                system.store.update_job(job_id, "done", result=results)
            except Exception as exc:
                log.exception("ingest job failed", extra={"job_id": job_id})
                system.store.update_job(job_id, "failed", error=str(exc))

        request.app.state.jobs.submit(work)
        return Job(**system.store.job(job_id))

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/healthz", tags=["ops"])
    def liveness() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz", tags=["ops"])
    def readiness(system: QuantRAG = Depends(get_system)) -> JSONResponse:
        health = system.health()
        ready = health["vector_index"] and health["llm"]
        return JSONResponse(status_code=200 if ready else 503, content={"ready": ready, **health})

    @app.get("/v1/documents", response_model=list[Document], dependencies=protected, tags=["documents"])
    def list_documents(system: QuantRAG = Depends(get_system)) -> list[dict]:
        return system.documents()

    @app.post("/v1/documents/ingest", status_code=202, response_model=Job, dependencies=protected, tags=["documents"])
    def ingest(body: IngestRequest, request: Request) -> Job:
        data_dir = get_system(request).settings.data_dir.resolve()
        target = (data_dir / body.path).resolve() if body.path else data_dir
        if target != data_dir and data_dir not in target.parents:
            raise HTTPException(400, "Path must be inside the data directory")
        if not target.exists():
            raise HTTPException(404, f"Not found: {body.path}")
        return submit_ingest(request, target, body.force)

    @app.post("/v1/documents/upload", status_code=202, response_model=Job, dependencies=protected, tags=["documents"])
    def upload(request: Request, file: UploadFile = File(...)) -> Job:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise HTTPException(415, f"Unsupported file type {suffix!r}")
        uploads = get_system(request).settings.data_dir / "uploads"
        uploads.mkdir(parents=True, exist_ok=True)
        target = uploads / f"{document_id(Path(file.filename))}{suffix}"
        with target.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        return submit_ingest(request, target, force=False)

    @app.delete("/v1/documents/{doc_id}", status_code=204, dependencies=protected, tags=["documents"])
    def delete_document(doc_id: str, system: QuantRAG = Depends(get_system)) -> None:
        if not system.ingestor.remove(doc_id):
            raise HTTPException(404, f"Unknown document {doc_id}")

    @app.get("/v1/jobs/{job_id}", response_model=Job, dependencies=protected, tags=["documents"])
    def get_job(job_id: str, system: QuantRAG = Depends(get_system)) -> dict:
        job = system.store.job(job_id)
        if job is None:
            raise HTTPException(404, f"Unknown job {job_id}")
        return job

    @app.post("/v1/query", response_model=QueryResponse, dependencies=protected, tags=["query"])
    def query(body: QueryRequest, system: QuantRAG = Depends(get_system)) -> dict:
        return system.ask(body.question, intent=body.intent, interface=body.interface, doc_id=body.doc_id)

    @app.post("/v1/query/stream", dependencies=protected, tags=["query"])
    def query_stream(body: QueryRequest, system: QuantRAG = Depends(get_system)) -> EventSourceResponse:
        events = system.stream(body.question, intent=body.intent, interface=body.interface, doc_id=body.doc_id)

        async def publish():
            async for event in iterate_in_threadpool(events):
                yield {"event": event["type"], "data": json.dumps(event, default=str)}

        return EventSourceResponse(publish())

    return app


def app_from_env() -> FastAPI:
    return create_app(Settings())
