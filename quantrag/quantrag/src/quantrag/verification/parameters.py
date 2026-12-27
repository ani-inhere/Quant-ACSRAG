from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field

_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(%|\\%|bps\b|basis points\b)?")
_STRUCTURAL = (0.0, 1.0)
_NUMBER_WORDS = {
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "twenty": 20,
    "thirty": 30,
    "sixty": 60,
    "ninety": 90,
}
_UNITS = (
    r"(?:trading[\s-]+)?(?:days?|weeks?|months?|quarters?|years?|lags?|periods?|bars?"
    r"|standard[\s-]+deviations?|sigmas?|basis[\s-]+points?|percent)\b"
)


@dataclass
class NumberLiteral:
    value: float
    line: int
    is_parameter: bool


@dataclass
class ParameterReport:
    checked: int = 0
    unsupported: list[dict] = field(default_factory=list)
    syntax_error: str | None = None

    @property
    def passed(self) -> bool:
        return not self.unsupported and self.syntax_error is None

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "checked": self.checked,
            "unsupported": self.unsupported,
            "syntax_error": self.syntax_error,
        }


def numbers_in(context: str) -> set[float]:
    text = re.sub(r"\\tag\{[^}]*\}", " ", context)
    text = re.sub(r"\[S\d+\]", " ", text)
    text = re.sub(r"(?m)^(#+\s*)\d+(\.\d+)*\.?\s", r"\1", text)
    text = re.sub(r"(?i)\b(equation|eq\.|section)\s*\(?\d+\)?", " ", text)

    values: set[float] = set()
    for raw, unit in _NUMBER.findall(text):
        value = float(raw)
        values.add(value)
        if unit in ("%", "\\%"):
            values.add(value / 100)
        elif unit:
            values.add(value / 10_000)
    for word, value in _NUMBER_WORDS.items():
        if re.search(rf"\b{word}[\s-]+{_UNITS}", text, re.IGNORECASE):
            values.add(float(value))
    return values


def numbers_in_prose(context: str) -> set[float]:
    return numbers_in(re.sub(r"\$\$.*?\$\$", " ", context, flags=re.DOTALL))


def _parameter_node_ids(tree: ast.AST) -> set[int]:
    roots: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            roots += [d for d in node.args.defaults + node.args.kw_defaults if d is not None]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if node.value is not None and any(isinstance(t, ast.Name) and t.id.isupper() for t in targets):
                roots.append(node.value)
    return {id(n) for root in roots for n in ast.walk(root)}


def literals_in(code: str) -> list[NumberLiteral]:
    tree = ast.parse(code)
    parameters = _parameter_node_ids(tree)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or isinstance(node.value, bool):
            continue
        if not isinstance(node.value, (int, float)):
            continue
        value = abs(float(node.value))
        if any(math.isclose(value, s) for s in _STRUCTURAL):
            continue
        found.append(NumberLiteral(value, node.lineno, id(node) in parameters))
    return found


def _contains(values: set[float], number: float) -> bool:
    return any(math.isclose(number, v, rel_tol=1e-9, abs_tol=1e-12) for v in values)


def check_parameters(code: str, context: str) -> ParameterReport:
    report = ParameterReport()
    try:
        literals = literals_in(code)
    except SyntaxError as exc:
        report.syntax_error = f"{exc.msg} (line {exc.lineno})"
        return report

    anywhere = numbers_in(context)
    in_prose = numbers_in_prose(context)
    for literal in literals:
        report.checked += 1
        allowed = in_prose if literal.is_parameter else anywhere
        if not _contains(allowed, literal.value):
            report.unsupported.append(
                {
                    "value": literal.value,
                    "line": literal.line,
                    "kind": "parameter" if literal.is_parameter else "literal",
                }
            )
    return report
