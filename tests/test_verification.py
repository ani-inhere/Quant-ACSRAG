from __future__ import annotations

import pytest
from conftest import paper, strategy

from quantrag.llm.prompts import INSUFFICIENT
from quantrag.retrieval.retriever import Source
from quantrag.verification.parameters import check_parameters, numbers_in
from quantrag.verification.sandbox import Sandbox
from quantrag.verification.verifier import AnswerVerifier

PAIRS = [
    ("01_bollinger", "bollinger_mean_reversion"),
    ("02_ou_pairs", "ou_pairs"),
    ("03_time_series", "ts_momentum"),
    ("04_ml_direction", "logistic_direction"),
]
MUTATIONS = [
    ("01_bollinger", "bollinger_mean_reversion", "stop_z: float = 3.5", "stop_z: float = 3.0"),
    ("01_bollinger", "bollinger_mean_reversion", "window: int = 20", "window: int = 30"),
    ("02_ou_pairs", "ou_pairs", "entry_s: float = 1.5", "entry_s: float = 2.0"),
    ("02_ou_pairs", "ou_pairs", "max_half_life: float = 30.0", "max_half_life: float = 20.0"),
    ("03_time_series", "ts_momentum", "com_days: float = 60.0", "com_days: float = 90.0"),
    ("04_ml_direction", "logistic_direction", "refit_every: int = 21", "refit_every: int = 63"),
]


@pytest.mark.parametrize("note,name", PAIRS)
def test_reference_strategies_only_use_numbers_from_their_paper(note, name):
    report = check_parameters(strategy(name), paper(note))
    assert report.checked >= 3 and report.passed, report.unsupported


@pytest.mark.parametrize("note,name,old,new", MUTATIONS, ids=lambda x: str(x)[:20])
def test_any_single_changed_parameter_is_caught(note, name, old, new):
    code = strategy(name)
    assert old in code
    report = check_parameters(code.replace(old, new), paper(note))
    assert [(u["value"], u["kind"]) for u in report.unsupported] == [(float(new.rsplit("=", 1)[1]), "parameter")]


def test_structural_constants_may_come_from_display_math():
    context = "The half-life is\n\n$$ t = \\frac{\\ln 2}{\\theta} $$\n\nwith a 20-day window."
    good = "import math\nclass S:\n    def __init__(self, window: int = 20):\n        self.h = math.log(2)\n"
    assert check_parameters(good, context).passed
    assert not check_parameters(good.replace("window: int = 20", "window: int = 2"), context).passed


def test_number_parsing_rules():
    assert numbers_in("## 7. Rules\n\n$$ z = x \\tag{9} $$\n\nSee equation (8). Window 20. [S6]") == {20.0}
    assert numbers_in("a twenty-day window and two standard deviations") == {20.0, 2.0}
    assert numbers_in("the two assets") == set()
    assert {40.0, 0.4, 5.0, 0.0005} <= numbers_in("a 40% target and 5 bps of cost")


def _sources(text: str) -> list[Source]:
    return [Source("S1", "d", "Paper", "1. Rules", text)]


def test_verifier_checks_citations():
    verifier = AnswerVerifier()
    assert verifier.verify("Uses a 20-day window [S1].", _sources("20 days"), "explain").passed
    missing = verifier.verify("Uses a 20-day window.", _sources("20 days"), "explain")
    assert [i.kind for i in missing.issues] == ["citation"]
    unknown = verifier.verify("See [S1] and [S7].", _sources("x"), "explain")
    assert "S7" in unknown.issues[0].message


def test_verifier_flags_refusal_with_code_and_missing_code():
    verifier = AnswerVerifier()
    refusal = verifier.verify(f"{INSUFFICIENT}\n```python\nx = 2\n```", _sources("x"), "implement")
    assert refusal.refused and [i.kind for i in refusal.issues] == ["refusal"]
    assert [i.kind for i in verifier.verify("Explanation [S1].", _sources("x"), "implement").issues] == ["code"]
    syntax = verifier.verify("[S1]\n```python\ndef broken(:\n    pass\n```", _sources("x"), "implement")
    assert [i.kind for i in syntax.issues] == ["syntax"]


def test_sandbox_runs_strategy_and_reports_failures(tmp_path):
    sandbox = Sandbox(timeout=60, workdir=tmp_path)
    ok = sandbox.run(strategy("bollinger_mean_reversion"), "single")
    assert ok["ok"] and ok["class"] == "BollingerMeanReversion" and ok["mode"] == "backtest"

    crash = sandbox.run("class S:\n    def on_data(self, price):\n        return 1 / 0\n", "single")
    assert not crash["ok"] and "ZeroDivisionError" in crash["error"]

    missing = sandbox.run("class S:\n    def next(self):\n        pass\n", "single")
    assert "no class" in missing["error"]

    imported = sandbox.run("import math\nclass Helper:\n    pass\n", None)
    assert imported["ok"] and imported["classes"] == ["Helper"]


def test_sandbox_blocks_network_and_enforces_timeout(tmp_path):
    sandbox = Sandbox(timeout=5, workdir=tmp_path)
    leaky = sandbox.run(
        "import socket\nclass S:\n    def on_data(self, price):\n"
        "        socket.create_connection(('93.184.216.34', 80), timeout=1)\n        return 0.0\n",
        "single",
    )
    assert not leaky["ok"] and "OfflineViolation" in leaky["error"] and leaky["blocked_network_attempts"] >= 1

    slow = sandbox.run("class S:\n    def on_data(self, price):\n        while True:\n            pass\n", "single")
    assert not slow["ok"] and "timed out" in slow["error"]
