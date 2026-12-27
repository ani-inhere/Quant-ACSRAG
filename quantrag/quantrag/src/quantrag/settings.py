from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="QUANTRAG_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    storage_dir: Path = Path("storage")
    model_dir: Path | None = None

    qdrant_location: str | None = None
    collection: str = "quantrag"

    embedding_backend: Literal["fastembed", "hashing"] = "fastembed"
    dense_model: str = "BAAI/bge-base-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    reranker_backend: Literal["fastembed", "lexical"] = "fastembed"
    reranker_model: str = "BAAI/bge-reranker-base"

    llm_backend: Literal["ollama", "openai", "scripted"] = "ollama"
    llm_url: str = "http://127.0.0.1:11434"
    llm_model: str = "gemma4:12b"
    llm_api_key: str | None = None
    context_window: int = 8192
    temperature: float = 0.0
    llm_timeout: float = 900.0

    parent_tokens: int = 1024
    child_tokens: int = 256
    candidates_per_retriever: int = 30
    fused_candidates: int = 20
    explain_sections: int = 4
    build_context_tokens: int = 4096

    relevance_upper: float = 0.6
    relevance_lower: float = 0.3
    max_retrieval_rounds: int = 2
    max_revisions: int = 2
    use_llm_router: bool = False
    use_llm_rewriter: bool = True
    run_generated_code: bool = True
    sandbox_timeout: float = 120.0

    api_key: str | None = None
    offline_guard: bool = True
    log_level: str = "INFO"
    json_logs: bool = True

    @property
    def model_cache(self) -> Path:
        return self.model_dir or self.storage_dir / "models"

    def service_hosts(self) -> set[str]:
        hosts = {urlparse(self.llm_url).hostname}
        if self.qdrant_location and self.qdrant_location.startswith("http"):
            hosts.add(urlparse(self.qdrant_location).hostname)
        return {host for host in hosts if host}

    @classmethod
    def for_testing(cls, storage_dir: Path, **overrides) -> Settings:
        values = dict(
            storage_dir=storage_dir,
            qdrant_location=":memory:",
            embedding_backend="hashing",
            reranker_backend="lexical",
            llm_backend="scripted",
            use_llm_rewriter=False,
            relevance_upper=0.5,
            relevance_lower=0.2,
            json_logs=False,
            log_level="WARNING",
        )
        values.update(overrides)
        return cls(_env_file=None, **values)
