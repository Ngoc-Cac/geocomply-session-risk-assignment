import re
from dataclasses import dataclass

_OPERATOR = re.compile(r"[a-z]+|[<>=!]+", re.IGNORECASE)
_COMPARISONS = {
    "eq": "=",
    "=": "=",
    "leq": "<=",
    "<=": "<=",
    "geq": ">=",
    ">=": ">=",
    "<": "<",
    ">": ">",
    "neq": "<>",
    "<>": "<>",
    "!=": "<>",
}
_VERDICTS = {"clear", "suspicious", "invalid"}


@dataclass(frozen=True)
class ProbabilityFilter:
    operator: str
    value: float


@dataclass
class SessionFilters:
    verdict: str | None = None
    probability: ProbabilityFilter | None = None


def parse_probability(text: str) -> ProbabilityFilter | None:
    text = text.strip()
    if not text:
        return None

    match = _OPERATOR.match(text)
    if match is None or (operator := _COMPARISONS.get(match[0].lower())) is None:
        raise ValueError("Use eq, leq, geq, <, >, or neq, followed by a probability.")

    try:
        value = float(text[match.end() :])
    except ValueError as error:
        raise ValueError("Enter a numeric probability after the operator.") from error
    if not 0 <= value <= 1:
        raise ValueError("Probability must be between 0 and 1.")
    return ProbabilityFilter(operator, value)


def parse_verdict(text: str) -> str | None:
    verdict = text.strip().lower()
    if not verdict:
        return None
    if verdict not in _VERDICTS:
        raise ValueError("Use clear, suspicious, or invalid.")
    return verdict
