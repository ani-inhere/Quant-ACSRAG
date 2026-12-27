from __future__ import annotations

from pathlib import Path

import pytest

from quantrag.evaluation.reference import reference_answer
from quantrag.llm.clients import ScriptedLLM
from quantrag.security import netguard
from quantrag.service import QuantRAG
from quantrag.settings import Settings

ROOT = Path(__file__).resolve().parents[1]
PAPERS = ROOT / "data" / "papers"
STRATEGIES = ROOT / "src" / "quantrag" / "strategies"


def build_system(tmp_path: Path, responder=reference_answer, **overrides) -> QuantRAG:
    settings = Settings.for_testing(tmp_path, data_dir=ROOT / "data", **overrides)
    system = QuantRAG(settings, llm=ScriptedLLM(responder))
    system.ingest(PAPERS)
    return system


@pytest.fixture(autouse=True)
def network_guard_reset():
    netguard.blocked_attempts.clear()
    yield
    netguard.disable()


@pytest.fixture()
def system(tmp_path):
    instance = build_system(tmp_path)
    yield instance
    instance.close()


def paper(name: str) -> str:
    return next(PAPERS.glob(f"{name}*")).read_text(encoding="utf-8")


def strategy(name: str) -> str:
    return (STRATEGIES / f"{name}.py").read_text(encoding="utf-8")
