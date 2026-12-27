from __future__ import annotations

from quantrag.evaluation.generation import evaluate_generation, parameter_recall


def test_every_generation_case_passes_with_reference_answers(system):
    rows = evaluate_generation(system)
    failures = [row for row in rows if not row["passed"]]
    assert not failures, failures
    built = [row for row in rows if row["id"] != "not_in_corpus"]
    assert all(row["status"] == "verified" and row["parameter_recall"] == 1.0 and row["runs"] for row in built)
    assert next(row for row in rows if row["id"] == "not_in_corpus")["status"] == "abstained"


def test_parameter_recall():
    code = "class S:\n    def __init__(self, a: int = 20, b: float = 2.0):\n        pass\n"
    assert parameter_recall(code, [20, 2.0, 3.5]) == 2 / 3
    assert parameter_recall(None, [20]) == 0.0
    assert parameter_recall(code, []) is None
