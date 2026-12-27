from __future__ import annotations

import json
import re
from pathlib import Path

from quantrag.llm.clients import Messages
from quantrag.llm.prompts import INSUFFICIENT

STRATEGIES = Path(__file__).resolve().parents[1] / "strategies"
REFERENCE_FILES = {
    "Bollinger": "bollinger_mean_reversion.py",
    "Ornstein": "ou_pairs.py",
    "Momentum": "ts_momentum.py",
    "Logistic": "logistic_direction.py",
}
_FIRST_SOURCE = re.compile(r"\[S1\] Paper: (.+)")


def reference_code(title: str) -> str | None:
    for keyword, filename in REFERENCE_FILES.items():
        if keyword in title:
            return (STRATEGIES / filename).read_text(encoding="utf-8")
    return None


def reference_answer(task: str, messages: Messages) -> str:
    if task == "route":
        wants_code = re.search(r"\b(implement|code|class|backtest)\b", messages[-1]["content"], re.I)
        return json.dumps({"intent": "implement" if wants_code else "explain"})
    if task == "rewrite":
        question = messages[-1]["content"].split("\n", 1)[0].removeprefix("Question: ")
        return json.dumps({"query": f"{question} equation parameters"})

    prompt = messages[1]["content"]
    match = _FIRST_SOURCE.search(prompt)
    if match is None:
        return INSUFFICIENT
    if "implement it as a strategy class" not in prompt:
        return "The method is described in [S1]. Its key relationships are stated in the cited equations [S1]."
    code = reference_code(match.group(1))
    if code is None:
        return INSUFFICIENT
    return f"The implementation follows [S1].\n\n```python\n{code}\n```\n"
