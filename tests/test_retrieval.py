from __future__ import annotations

from quantrag.evaluation.retrieval import evaluate_retrieval


def test_hybrid_retrieval_with_reranking_finds_every_golden_section(system):
    rows = {(r["retrieval"], r["rerank"]): r for r in evaluate_retrieval(system.retriever)}
    assert rows[("hybrid", True)]["hit@4"] == 1.0
    assert rows[("hybrid", True)]["mrr"] >= rows[("hybrid", False)]["mrr"]
    assert len(rows) == 6


def test_document_filter(system):
    evidence = system.retriever.search("trading rules", doc_id="02_ou_pairs_trading")
    assert evidence and {e.doc_id for e in evidence} == {"02_ou_pairs_trading"}


def test_explain_context_uses_best_sections_with_equation_labels(system):
    evidence = system.retriever.search("How is the z-score of price defined?")
    sources = system.retriever.build_context(evidence, "explain")
    assert 1 <= len(sources) <= system.settings.explain_sections
    signal = next(s for s in sources if s.section == "1. Signal Construction")
    assert signal.equations == ["1", "2", "3"]
    assert signal.citation().endswith("1. Signal Construction, Eq. (1, 2, 3)")


def test_implement_context_is_one_paper_with_every_parameter_section(system):
    evidence = system.retriever.search("logistic regression next-day direction strategy")
    sources = system.retriever.build_context(evidence, "implement")
    assert {s.doc_id for s in sources} == {"04_ml_direction_logistic"}
    sections = [s.section for s in sources]
    assert {"1. Features and Labels", "2. Model", "3. Training Schedule", "4. Trading Rules"} <= set(sections)
    assert sections == sorted(
        sections,
        key=lambda name: next(
            p.position for p in system.store.parents_of("04_ml_direction_logistic") if p.section == name
        ),
    )
