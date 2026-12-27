from __future__ import annotations

import json

from conftest import build_system, strategy

from quantrag.agent.steps import QueryRewriter, Router, grade_evidence, search_query
from quantrag.evaluation.reference import reference_answer
from quantrag.llm.clients import ScriptedLLM
from quantrag.llm.prompts import INSUFFICIENT
from quantrag.retrieval.retriever import Evidence

KALMAN = (
    "Implement the Kalman filter dynamic hedge ratio strategy using its transition covariance and observation noise."
)


def steps(result: dict) -> list[str]:
    return [event["step"] for event in result["trace"]]


def test_explain_question_is_answered_with_citations(system):
    result = system.ask("How do you compute the half-life of mean reversion from the Ornstein-Uhlenbeck parameters?")
    assert result["status"] == "verified"
    assert result["intent"] == "explain"
    assert steps(result) == ["route", "retrieve", "grade", "build_context", "generate", "verify", "finalize"]
    assert result["sources"][0]["doc_id"] == "02_ou_pairs_trading"
    assert result["verification"]["citations"] == ["S1"]


def test_implement_request_is_routed_verified_and_backtested(system):
    result = system.ask("Implement the Bollinger z-score mean reversion strategy as a class.", interface="single")
    assert result["intent"] == "implement"
    assert result["status"] == "verified"
    execution = result["verification"]["execution"]
    assert execution["ok"] and execution["class"] == "BollingerMeanReversion"
    assert result["verification"]["parameters"]["checked"] >= 3


def test_out_of_corpus_question_triggers_corrective_retrieval_then_abstains(system):
    result = system.ask(KALMAN)
    assert result["status"] == "abstained"
    assert result["answer"] == INSUFFICIENT
    assert steps(result).count("rewrite") == system.settings.max_retrieval_rounds
    assert [e["grade"] for e in result["trace"] if e["step"] == "grade"] == ["incorrect"] * 3
    assert "generate" not in steps(result)


def test_hallucinated_parameter_is_caught_and_fixed_by_the_revision_loop(tmp_path):
    def responder(task, messages):
        answer = reference_answer(task, messages)
        return answer.replace("window: int = 20", "window: int = 30") if task == "answer" else answer

    system = build_system(tmp_path, responder)
    result = system.ask("Implement the Bollinger z-score mean reversion strategy.", interface="single")
    assert result["status"] == "verified"
    assert result["revisions"] == 1
    assert system.llm.tasks().count("answer") == 1 and system.llm.tasks().count("revise") == 1
    first_check = next(e for e in result["trace"] if e["step"] == "verify")
    assert first_check["issues"] == ["parameter"]
    feedback = system.llm.calls[-1][1][-1]["content"]
    assert "30 is not stated in the sources" in feedback
    system.close()


def test_crashing_code_is_repaired_using_the_sandbox_error(tmp_path):
    broken = strategy("bollinger_mean_reversion").replace("return float(self.position)", "return 1 / 0", 1)

    def responder(task, messages):
        if task == "answer":
            return f"Implementation [S1].\n\n```python\n{broken}\n```"
        return reference_answer(task, messages)

    system = build_system(tmp_path, responder)
    result = system.ask("Implement the Bollinger z-score mean reversion strategy.", interface="single")
    assert result["status"] == "verified" and result["revisions"] == 1
    first_check = next(e for e in result["trace"] if e["step"] == "verify")
    assert first_check["issues"] == ["execution"]
    assert "ZeroDivisionError" in system.llm.calls[-1][1][-1]["content"]
    system.close()


def test_revision_budget_is_respected(tmp_path):
    def stubborn(task, messages):
        return reference_answer("answer", messages).replace("stop_z: float = 3.5", "stop_z: float = 4.0")

    system = build_system(tmp_path, stubborn, max_revisions=2)
    result = system.ask("Implement the Bollinger z-score mean reversion strategy.", interface="single")
    assert result["status"] == "unverified"
    assert result["revisions"] == 2
    assert steps(result).count("generate") == 3
    system.close()


def test_model_refusal_ends_as_abstained(tmp_path):
    system = build_system(tmp_path, lambda task, messages: INSUFFICIENT)
    result = system.ask("How is the hedge ratio estimated?")
    assert result["status"] == "abstained" and result["revisions"] == 0
    system.close()


def test_streaming_emits_each_step_then_the_result(system):
    events = list(system.stream("What lookback period defines the time series momentum signal?"))
    assert [e["step"] for e in events[:-1]][:3] == ["route", "retrieve", "grade"]
    assert events[-1]["type"] == "result" and events[-1]["status"] == "verified"


def test_router_prefers_explicit_intent_then_llm_then_keywords():
    llm = ScriptedLLM(lambda task, messages: json.dumps({"intent": "implement"}))
    assert Router(llm).route("anything", "explain") == ("explain", "requested")
    assert Router(llm).route("what is the half-life?") == ("implement", "llm")
    assert Router(ScriptedLLM(lambda t, m: "not json")).route("write a backtest class") == ("implement", "keywords")
    assert Router().route("what is the half-life?") == ("explain", "keywords")


def test_search_query_drops_instruction_words():
    assert search_query("Implement the pairs strategy from the paper as a backtest class.") == "the pairs strategy"


def test_grading_thresholds():
    def evidence(score):
        return Evidence("c", "p", "d", "t", "s", "x", [], False, 0.0, score)

    assert grade_evidence([evidence(0.9), evidence(0.1)], 0.6, 0.3).grade == "correct"
    assert len(grade_evidence([evidence(0.9), evidence(0.1)], 0.6, 0.3).kept) == 1
    assert grade_evidence([evidence(0.4)], 0.6, 0.3).grade == "ambiguous"
    assert grade_evidence([evidence(0.1)], 0.6, 0.3).grade == "incorrect"
    assert grade_evidence([], 0.6, 0.3).grade == "incorrect"


def test_query_rewriter_uses_llm_and_falls_back_to_glossary():
    llm = ScriptedLLM(lambda task, messages: json.dumps({"query": "Ornstein-Uhlenbeck half-life theta"}))
    assert QueryRewriter(llm).rewrite("half-life?", ["half-life?"], []) == ("Ornstein-Uhlenbeck half-life theta", "llm")
    query, method = QueryRewriter().rewrite("pairs trading rules", ["pairs trading rules"], [])
    assert method == "glossary" and "cointegration" in query
