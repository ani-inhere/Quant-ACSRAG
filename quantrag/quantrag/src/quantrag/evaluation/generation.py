from __future__ import annotations

import math
import time

from quantrag.evaluation.retrieval import load_cases
from quantrag.service import QuantRAG
from quantrag.verification.code import strategy_code
from quantrag.verification.parameters import literals_in


def parameter_recall(code: str | None, expected: list[float]) -> float | None:
    if not expected:
        return None
    if code is None:
        return 0.0
    try:
        found = [literal.value for literal in literals_in(code)]
    except SyntaxError:
        return 0.0
    return sum(any(math.isclose(e, f) for f in found) for e in expected) / len(expected)


def evaluate_case(system: QuantRAG, case: dict) -> dict:
    started = time.perf_counter()
    result = system.ask(case["query"], intent="implement", interface=case["interface"], smoke_data=case["data"])
    verification = result["verification"] or {}
    execution = verification.get("execution") or {}
    row = {
        "id": case["id"],
        "status": result["status"],
        "retrieval_rounds": result["retrieval_rounds"],
        "revisions": result["revisions"],
        "parameters_ok": bool(verification.get("parameters") and verification["parameters"]["passed"]),
        "parameter_recall": parameter_recall(strategy_code(result["answer"] or ""), case["expected_params"]),
        "runs": bool(execution.get("ok")),
        "sharpe": execution.get("sharpe"),
        "seconds": round(time.perf_counter() - started, 2),
    }
    if case.get("expect_refusal"):
        row["passed"] = result["status"] == "abstained"
    else:
        row["passed"] = result["status"] == "verified" and row["parameter_recall"] == 1.0 and row["runs"]
    return row


def evaluate_generation(system: QuantRAG, cases: list[dict] | None = None) -> list[dict]:
    return [evaluate_case(system, case) for case in cases or load_cases("codegen_cases.json")]
