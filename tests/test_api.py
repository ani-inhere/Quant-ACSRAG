from __future__ import annotations

import json
import time

import pytest
from conftest import PAPERS, build_system
from fastapi.testclient import TestClient

from quantrag.api.app import create_app


@pytest.fixture()
def client(tmp_path):
    system = build_system(tmp_path)
    with TestClient(create_app(system=system)) as http:
        yield http


def wait_for(http: TestClient, job_id: str) -> dict:
    for _ in range(100):
        job = http.get(f"/v1/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_health_endpoints_and_request_ids(client):
    assert client.get("/healthz").json()["status"] == "ok"
    ready = client.get("/readyz", headers={"X-Request-ID": "abc"})
    assert ready.status_code == 200 and ready.json()["chunks"] > 0
    assert ready.headers["X-Request-ID"] == "abc" and "X-Process-Time-Ms" in ready.headers


def test_query_returns_verified_answer_with_sources(client):
    response = client.post("/v1/query", json={"question": "How is the hedge ratio between the two assets estimated?"})
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "verified" and body["sources"][0]["doc_id"] == "02_ou_pairs_trading"
    assert client.post("/v1/query", json={"question": "hi"}).status_code == 422


def test_streaming_endpoint_sends_steps_then_result(client):
    with client.stream("POST", "/v1/query/stream", json={"question": "What is the stop-loss rule?"}) as response:
        frames = [line[5:].strip() for line in response.iter_lines() if line.startswith("data:")]
    events = [json.loads(frame) for frame in frames]
    assert events[0]["step"] == "route" and events[-1]["type"] == "result"


def test_ingest_job_lifecycle_and_path_safety(client):
    job = client.post("/v1/documents/ingest", json={"path": "papers"}).json()
    assert job["status"] in ("queued", "running", "done")
    finished = wait_for(client, job["job_id"])
    assert finished["status"] == "done" and {r["status"] for r in finished["result"]} == {"unchanged"}
    assert client.post("/v1/documents/ingest", json={"path": "../src"}).status_code == 400
    assert client.post("/v1/documents/ingest", json={"path": "missing"}).status_code == 404
    assert client.get("/v1/jobs/nope").status_code == 404


def test_upload_delete_and_list_documents(client, tmp_path):
    text = (PAPERS / "03_time_series_momentum.md").read_text(encoding="utf-8").replace("Volatility-Scaled", "Uploaded")
    job = client.post("/v1/documents/upload", files={"file": ("my note.md", text, "text/markdown")}).json()
    assert wait_for(client, job["job_id"])["result"][0]["doc_id"] == "my_note"
    assert "my_note" in {d["doc_id"] for d in client.get("/v1/documents").json()}
    assert client.delete("/v1/documents/my_note").status_code == 204
    assert client.delete("/v1/documents/my_note").status_code == 404
    bad = client.post("/v1/documents/upload", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert bad.status_code == 415


def test_api_key_protects_v1_routes(tmp_path):
    system = build_system(tmp_path, api_key="secret")
    with TestClient(create_app(system=system)) as http:
        assert http.get("/v1/documents").status_code == 401
        assert http.get("/v1/documents", headers={"X-API-Key": "wrong"}).status_code == 401
        assert http.get("/v1/documents", headers={"X-API-Key": "secret"}).status_code == 200
        assert http.get("/healthz").status_code == 200
