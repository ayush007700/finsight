"""Deterministic scoring for a FinSight answer.

These metrics run without any extra model calls, which matters: an eval you
can run on every change for free is an eval you actually run. The LLM-judge
rubric in judge.py covers what these cannot -- whether the answer is *good* --
but correctness of grounding is checked mechanically here.

The honest caveat, and one worth saying out loud in an interview: numeric
grounding is a *lexical* check. It verifies the digits a claim asserts appear
in the chunk that claim cites. That catches the failure that matters (a number
invented or carried over from model memory) and will occasionally flag a
correctly-derived figure that is phrased differently in the source. Phase 4
replaces it with a real grounding agent; until then the number it reports is a
floor, not a ceiling.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from finsight.agent.qa import Answer

CITATION_MARKER = re.compile(r"\[S(\d+)\]")
# "1,234.5" / "46.2" / "391" -- the digit core of a claim, minus $ , % and units.
NUMBER_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?")

SCALE_WORDS = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "trillion": 1_000_000_000_000,
}


@dataclass
class AnswerScores:
    citations_valid: bool = True
    citation_count: int = 0
    dangling_citations: list[int] = field(default_factory=list)

    numeric_claims: int = 0
    numeric_grounded: int = 0

    refusal_expected: str | None = None
    refusal_actual: str | None = None
    refusal_correct: bool | None = None

    context_recall: float | None = None
    context_precision: float | None = None

    @property
    def numeric_grounding_rate(self) -> float | None:
        if not self.numeric_claims:
            return None
        return self.numeric_grounded / self.numeric_claims

    def as_dict(self) -> dict:
        return {
            "citations_valid": self.citations_valid,
            "citation_count": self.citation_count,
            "dangling_citations": self.dangling_citations,
            "numeric_claims": self.numeric_claims,
            "numeric_grounded": self.numeric_grounded,
            "numeric_grounding_rate": self.numeric_grounding_rate,
            "refusal_expected": self.refusal_expected,
            "refusal_actual": self.refusal_actual,
            "refusal_correct": self.refusal_correct,
            "context_recall": self.context_recall,
            "context_precision": self.context_precision,
        }


# A claim and its source rarely agree to the last digit: the answer says
# "$391.0 billion" where the filing's table says "391,035" in a
# statement-of-operations column denominated in millions. Comparing numerically
# with a tolerance handles that; substring matching does not -- "391" is a
# substring of "1391" and of "39,100" too, which scores hallucinations as
# grounded.
# Sized to absorb rounding, nothing more. "$391.0 billion" against a source
# reading 391,035 (millions) differs by 0.009%; "46.2%" against 46.21% by
# 0.02%. At 0.5% the band is wide enough to accept $393.0B as a match for
# $391.0B, which is a real error being scored as grounded.
RELATIVE_TOLERANCE = 0.002  # 0.2%

# Filings state figures in whole dollars, thousands, or millions depending on
# the statement. A claim in billions must be allowed to match any of those.
SCALE_FACTORS = (1, 1e3, 1e6, 1e9)


def parse_claim_value(value: str) -> tuple[float, bool] | None:
    """Return (magnitude, is_percentage) for a claim, or None if it has no number."""
    tokens = NUMBER_TOKEN.findall(value)
    if not tokens:
        return None
    try:
        magnitude = float(tokens[0].replace(",", ""))
    except ValueError:
        return None

    lowered = value.lower()
    for word, multiplier in SCALE_WORDS.items():
        if word in lowered:
            magnitude *= multiplier
            break

    is_percentage = "%" in value or "percent" in lowered
    return magnitude, is_percentage


# A figure that carries money, a percentage, or a magnitude word. Years,
# Item numbers, "10-K" and "three months" are numbers but not claims.
FINANCIAL_FIGURE = re.compile(
    r"(?:\$\s?\d[\d,]*(?:\.\d+)?)"                                   # $391.0 / $1,234
    r"|(?:\d[\d,]*(?:\.\d+)?\s?%)"                                    # 46.2%
    r"|(?:\d[\d,]*(?:\.\d+)?\s?(?:million|billion|thousand|bn|mn))"  # 12.5 billion
    r"|(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?)",                              # 1,234,567
    re.IGNORECASE,
)


def extract_financial_figures(text: str) -> list[str]:
    """Figures an answer *asserts* -- the ones numeric_claims must list."""
    return FINANCIAL_FIGURE.findall(text)


def extract_numbers(text: str) -> list[float]:
    values: list[float] = []
    for token in NUMBER_TOKEN.findall(text):
        try:
            values.append(float(token.replace(",", "")))
        except ValueError:
            continue
    return values


def _matches(claim_value: float, is_percentage: bool, candidates: list[float]) -> bool:
    if claim_value == 0:
        return any(c == 0 for c in candidates)

    # A percentage is written as-is in the source; there is no scale ambiguity.
    scales = (1,) if is_percentage else SCALE_FACTORS
    for candidate in candidates:
        if candidate == 0:
            continue
        for scale in scales:
            scaled = candidate * scale
            if abs(scaled - claim_value) / abs(claim_value) <= RELATIVE_TOLERANCE:
                return True
    return False


def check_numeric_grounding(answer: Answer) -> tuple[int, int]:
    """Return (numeric claims, claims whose value is present in the cited source)."""
    total = 0
    grounded = 0
    for claim in answer.numeric_claims:
        parsed = parse_claim_value(str(claim.get("value", "")))
        if parsed is None:
            # A claim carrying no number (e.g. a segment name) is not a
            # numeric assertion; it is not scored either way.
            continue

        total += 1
        index = claim.get("source")
        if not isinstance(index, int) or not (1 <= index <= len(answer.chunks)):
            # Cited a source that does not exist -- ungrounded by definition.
            continue

        claim_value, is_percentage = parsed
        candidates = extract_numbers(answer.chunks[index - 1].text)
        if _matches(claim_value, is_percentage, candidates):
            grounded += 1
    return total, grounded


def check_citations(answer: Answer) -> tuple[bool, int, list[int]]:
    """Every [S#] in the prose must resolve to a retrieved chunk."""
    referenced = {int(m) for m in CITATION_MARKER.findall(answer.answer)}
    referenced |= set(answer.sources_used)
    dangling = sorted(i for i in referenced if not (1 <= i <= len(answer.chunks)))
    return (not dangling), len(referenced), dangling


def check_context_recall(answer: Answer, expected: list[dict]) -> float | None:
    """Fraction of expected (ticker, item) hints present in what was retrieved."""
    if not expected:
        return None
    hits = 0
    for want in expected:
        for chunk in answer.chunks:
            if want.get("ticker") and chunk.ticker != want["ticker"]:
                continue
            if want.get("form") and chunk.form != want["form"]:
                continue
            if want.get("item") and chunk.item != want["item"]:
                continue
            hits += 1
            break
    return hits / len(expected)


def check_context_precision(answer: Answer) -> float | None:
    """Fraction of retrieved chunks the answer actually leaned on.

    RAGAS defines context precision by judging each retrieved chunk for
    relevance with a model. This is the deterministic stand-in: what share of
    what retrieval returned was cited. It is a weaker signal -- a chunk can be
    relevant and go uncited -- but it is free, so it runs on every question of
    every run, and it moves in the direction that matters. A run where top_k
    grew but precision fell retrieved more noise, not more evidence.
    """
    if not answer.chunks:
        return None
    used = {i for i in answer.sources_used if 1 <= i <= len(answer.chunks)}
    return len(used) / len(answer.chunks)


def score_answer(answer: Answer, spec: dict) -> AnswerScores:
    scores = AnswerScores()

    scores.citations_valid, scores.citation_count, scores.dangling_citations = check_citations(answer)
    scores.numeric_claims, scores.numeric_grounded = check_numeric_grounding(answer)

    expected_refusal = spec.get("expect_refusal")
    scores.refusal_expected = expected_refusal
    scores.refusal_actual = answer.refusal_reason
    if expected_refusal:
        scores.refusal_correct = answer.refusal_reason == expected_refusal
    else:
        # A question that should have been answered must not be declined.
        scores.refusal_correct = answer.answerable and answer.refusal_reason is None

    scores.context_recall = check_context_recall(answer, spec.get("expected_sources") or [])
    scores.context_precision = check_context_precision(answer)
    return scores
