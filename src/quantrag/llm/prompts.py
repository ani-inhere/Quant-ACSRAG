from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

INSUFFICIENT = "Insufficient methodological data in retrieved context."

SYSTEM_PROMPT = f"""You are a quantitative researcher and Python engineer who explains methods from academic papers and turns them into backtest-ready code.

Rules:
1. Faithfulness: use only the math, parameters and indicators found in the provided sources. Never invent a variable, window or threshold. If the sources do not contain the math needed, reply with exactly: "{INSUFFICIENT}"
2. Citations: every source starts with a label such as [S1]. Cite the label and equation number after each equation or parameter you use, e.g. [S2, Eq. (3)].
3. Math: write equations in LaTeX wrapped in $$.
4. Code: put code in a single ```python block. Use scikit-learn for classical models and PyTorch for deep learning. Use type hints. Every numeric parameter must be a constructor argument whose default is the value stated in the sources."""

INTERFACES = {
    "single": (
        "Expose the strategy as one Python class. Every constructor argument has a default. It has a method "
        "`on_data(self, price: float) -> float` that consumes one daily close and returns the target position in [-1, 1]."
    ),
    "portfolio": (
        "Expose the strategy as one Python class. Every constructor argument has a default. It has a method "
        "`on_bar(self, timestamp: pandas.Timestamp, prices: numpy.ndarray) -> numpy.ndarray` that consumes one "
        "daily close per asset and returns the target weight of each asset as a fraction of capital."
    ),
}

EXPLAIN_TASK = "Explain the method in plain English, step by step, with the equations it relies on."
IMPLEMENT_TASK = (
    "Briefly explain the method, then implement it as a strategy class that can be plugged into an "
    "event-driven backtester such as Backtrader or Zipline."
)


def sources_block(sources) -> str:
    return "\n\n---\n\n".join(f"[{s.label}] Paper: {s.title}\n{s.text}" for s in sources)


def answer_messages(
    question: str,
    sources,
    intent: str,
    interface: str | None = None,
    feedback: str | None = None,
    previous_answer: str | None = None,
) -> list[dict[str, str]]:
    task = IMPLEMENT_TASK if intent == "implement" else EXPLAIN_TASK
    if intent == "implement" and interface in INTERFACES:
        task += " " + INTERFACES[interface]
    user = f"SOURCES:\n{sources_block(sources)}\n\nTASK:\n{task}\n\nQUESTION:\n{question}"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    if feedback and previous_answer:
        messages += [
            {"role": "assistant", "content": previous_answer},
            {
                "role": "user",
                "content": "A reviewer checked your answer against the sources and found these problems:\n"
                f"{feedback}\n\nRewrite the full answer and fix every problem. Keep everything else that was correct.",
            },
        ]
    return messages


class RouteDecision(BaseModel):
    intent: Literal["explain", "implement"]


class RewrittenQuery(BaseModel):
    query: str = Field(min_length=3)


def route_messages(question: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "Classify the request. 'implement' if the user wants code, a class, a script or a backtest; "
            "otherwise 'explain'. Reply as JSON.",
        },
        {"role": "user", "content": question},
    ]


def rewrite_messages(question: str, tried: list[str], snippets: list[str]) -> list[dict[str, str]]:
    seen = "\n".join(f"- {q}" for q in tried)
    found = "\n".join(f"- {s[:200]}" for s in snippets[:3]) or "- nothing relevant"
    return [
        {
            "role": "system",
            "content": "You rewrite search queries for a library of quantitative finance papers. Use the vocabulary "
            "a paper would use (model names, estimators, statistics, parameter names). Reply as JSON with one query.",
        },
        {
            "role": "user",
            "content": f"Question: {question}\nQueries already tried:\n{seen}\nWhat they found:\n{found}",
        },
    ]
