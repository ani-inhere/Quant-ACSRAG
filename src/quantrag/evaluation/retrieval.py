from __future__ import annotations

import json
from pathlib import Path

from quantrag.agent.steps import search_query
from quantrag.retrieval.retriever import Retriever

DATASETS = Path(__file__).with_name("datasets")


def load_cases(name: str) -> list[dict]:
    return json.loads((DATASETS / name).read_text(encoding="utf-8"))


def section_rank(retriever: Retriever, case: dict, mode: str, rerank: bool) -> int | None:
    evidence = retriever.search(search_query(case["query"]), mode=mode, rerank=rerank)
    seen: list[str] = []
    for item in evidence:
        if item.parent_id in seen:
            continue
        seen.append(item.parent_id)
        if item.doc_id == case["doc_id"] and case["section"] in item.section:
            return len(seen)
    return None


def evaluate_retrieval(retriever: Retriever, cases: list[dict] | None = None, k: int = 4) -> list[dict]:
    cases = cases or load_cases("golden.json")
    rows = []
    for mode in ("dense", "sparse", "hybrid"):
        for rerank in (False, True):
            ranks = [section_rank(retriever, case, mode, rerank) for case in cases]
            rows.append(
                {
                    "retrieval": mode,
                    "rerank": rerank,
                    f"hit@{k}": sum(r is not None and r <= k for r in ranks) / len(cases),
                    "hit@1": sum(r == 1 for r in ranks) / len(cases),
                    "mrr": sum(1 / r for r in ranks if r) / len(cases),
                }
            )
    return rows
