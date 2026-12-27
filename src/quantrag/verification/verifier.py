from __future__ import annotations

import re
from dataclasses import dataclass, field

from quantrag.llm.prompts import INSUFFICIENT
from quantrag.verification.code import code_blocks, strategy_code
from quantrag.verification.parameters import check_parameters
from quantrag.verification.sandbox import Sandbox

_CITED_LABEL = re.compile(r"\[(S\d+)(?:[,\]\s])")


@dataclass
class Issue:
    kind: str
    message: str


@dataclass
class Verdict:
    refused: bool = False
    issues: list[Issue] = field(default_factory=list)
    parameters: dict | None = None
    execution: dict | None = None
    citations: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.issues

    def feedback(self) -> str:
        return "\n".join(f"- {issue.message}" for issue in self.issues)

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "refused": self.refused,
            "issues": [vars(issue) for issue in self.issues],
            "citations": self.citations,
            "parameters": self.parameters,
            "execution": self.execution,
        }


class AnswerVerifier:
    def __init__(self, sandbox: Sandbox | None = None) -> None:
        self.sandbox = sandbox

    def verify(
        self, answer: str, sources, intent: str, interface: str | None = None, smoke_data: str | None = None
    ) -> Verdict:
        verdict = Verdict(refused=INSUFFICIENT in answer)
        blocks = code_blocks(answer)
        if verdict.refused:
            if blocks:
                verdict.issues.append(Issue("refusal", "The answer refuses but still contains code; drop one of them."))
            return verdict

        labels = {s.label for s in sources}
        verdict.citations = sorted(set(_CITED_LABEL.findall(answer)))
        unknown = [label for label in verdict.citations if label not in labels]
        if unknown:
            verdict.issues.append(Issue("citation", f"Cited sources that do not exist: {', '.join(unknown)}."))
        if not verdict.citations:
            verdict.issues.append(Issue("citation", "No source is cited. Cite each equation and parameter, e.g. [S1]."))

        code = strategy_code(answer)
        if intent == "implement" and code is None:
            verdict.issues.append(Issue("code", "No ```python code block was found."))
        if code is None:
            return verdict

        report = check_parameters(code, "\n\n".join(s.text for s in sources))
        verdict.parameters = report.as_dict()
        if report.syntax_error:
            verdict.issues.append(Issue("syntax", f"The code does not parse: {report.syntax_error}."))
            return verdict
        for item in report.unsupported:
            verdict.issues.append(
                Issue(
                    "parameter",
                    f"Line {item['line']}: the {item['kind']} {item['value']:g} is not stated in the sources. "
                    "Use the exact value from the sources or remove it.",
                )
            )

        if intent == "implement" and self.sandbox is not None:
            verdict.execution = self.sandbox.run(code, interface, smoke_data)
            if not verdict.execution.get("ok"):
                verdict.issues.append(
                    Issue("execution", f"Running the code on synthetic data failed: {verdict.execution.get('error')}")
                )
        return verdict
