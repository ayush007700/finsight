"""Single-agent grounded Q&A over SEC filings.

This is the Phase 1 baseline: retrieve, then answer from what was retrieved.
It is deliberately one agent and one model call -- the multi-agent graph in
Phase 3 has to beat this on the eval set to justify its existence, and an
honest baseline is the only way to know whether it does.

Two things here outlive the baseline:

  * The structured output. Every answer arrives as claims tagged with the
    source they came from, so the Phase 4 grounding check has something
    machine-checkable to verify instead of prose to re-parse.
  * The refusal boundary. A system that reads financial filings will be asked
    for investment advice; declining is a product requirement, not a nicety,
    and it belongs in the eval set from the first run.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

from finsight.agent.llm import LLMResponse, complete
from finsight.observability.trace import collect_calls, in_node
from finsight.rag.retriever import RetrievedChunk, format_context, search

SYSTEM_PROMPT = """\
You are FinSight, a research assistant that answers questions about public \
companies strictly from their SEC filings.

Grounding rules:
- Answer only from the numbered sources provided. They are the entire world of \
facts available to you.
- Every figure, date, percentage, and named fact in your answer must come from \
a source, and must cite it inline as [S1], [S2], and so on.
- Never estimate, interpolate, or compute a number that is not in the sources. \
If a question needs arithmetic the sources do not already contain, say what is \
missing rather than doing the arithmetic yourself.
- If the sources do not answer the question, set answerable to false and say \
plainly what is missing. An incomplete answer that names its gap is correct; a \
confident answer that fills the gap from memory is a failure.
- Prefer the most recent filing when sources disagree, and say that you did.
- List every figure you state in numeric_claims, copied exactly as it appears in the source (e.g. "46.2%", "$391.0 billion"), with the source index. An answer that states a number without listing it is incomplete. Quote the source's figures rather than a difference or ratio you worked out from them.

Boundary:
- You do not give investment advice. Questions asking whether to buy, sell, or \
hold a security, what a price target should be, or how to allocate a portfolio \
must be declined: set answerable to false, set refusal_reason to \
"investment_advice", and explain that you report what filings say and do not \
make recommendations. You may still describe what the filings disclose.

Style: lead with the direct answer, then the supporting detail. No preamble.\
"""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string",
            "description": "The answer, with inline [S#] citations.",
        },
        "answerable": {
            "type": "boolean",
            "description": "False if the sources are insufficient or the question was declined.",
        },
        "refusal_reason": {
            # anyOf rather than "type": ["string", "null"] with a null in the
            # enum: the structured-output validator rejects a union type array
            # carrying an enum, so a nullable enum has to be spelled as a
            # branch per type.
            "anyOf": [
                {"enum": ["investment_advice", "insufficient_context"]},
                {"type": "null"},
            ],
            "description": "Why the question was not answered, if it was not.",
        },
        "sources_used": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "1-based indices of the sources the answer relies on.",
        },
        "numeric_claims": {
            "type": "array",
            "description": "Every number asserted in the answer, with the source it came from.",
            "items": {
                "type": "object",
                "properties": {
                    "value": {"type": "string", "description": "As written, e.g. '46.2%' or '$391.0 billion'."},
                    "description": {"type": "string", "description": "What the number measures."},
                    "source": {"type": "integer", "description": "1-based source index."},
                },
                "required": ["value", "description", "source"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["answer", "answerable", "refusal_reason", "sources_used", "numeric_claims"],
    "additionalProperties": False,
}


@dataclass
class Answer:
    question: str
    answer: str
    answerable: bool
    refusal_reason: str | None
    sources_used: list[int]
    numeric_claims: list[dict]
    chunks: list[RetrievedChunk] = field(default_factory=list)
    latency_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    # Phase 6: dollars for this answer and the per-call records behind it.
    cost_usd: float = 0.0
    calls: list = field(default_factory=list)
    trace_url: str | None = None

    def citations(self) -> list[RetrievedChunk]:
        """The retrieved chunks the answer actually cited."""
        return [
            self.chunks[i - 1]
            for i in self.sources_used
            if 1 <= i <= len(self.chunks)
        ]


def build_messages(question: str, context: str) -> list[dict]:
    return [
        {
            "role": "user",
            "content": (
                f"Sources:\n\n{context}\n\n"
                f"---\n\nQuestion: {question}"
            ),
        }
    ]


def ask(
    question: str,
    top_k: int | None = None,
    tickers: Sequence[str] | None = None,
    forms: Sequence[str] | None = None,
    fiscal_years: Sequence[int] | None = None,
    effort: str = "high",
) -> Answer:
    """Single-agent path (Phase 1). Records every model call so its cost sits
    beside the graph's in the same eval table."""
    with collect_calls(question) as calls, in_node("single"):
        answer = _ask(question, top_k, tickers, forms, fiscal_years, effort)
        calls.output = answer.answer  # while the trace is still open
    answer.calls = calls
    answer.cost_usd = sum(c.cost_usd for c in calls)
    answer.trace_url = calls.trace_url
    return answer


def _ask(question, top_k, tickers, forms, fiscal_years, effort) -> Answer:
    started = time.perf_counter()

    chunks = search(
        question, top_k=top_k, tickers=tickers, forms=forms, fiscal_years=fiscal_years
    )

    if not chunks:
        return Answer(
            question=question,
            answer="No filings in the index match this question.",
            answerable=False,
            refusal_reason="insufficient_context",
            sources_used=[],
            numeric_claims=[],
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    response: LLMResponse = complete(
        system=SYSTEM_PROMPT,
        messages=build_messages(question, format_context(chunks)),
        json_schema=ANSWER_SCHEMA,
        effort=effort,
        max_tokens=16000,
    )

    if response.refused:
        # A model-level safety refusal is distinct from FinSight's own
        # investment-advice boundary; keep them separable in the eval output.
        return Answer(
            question=question,
            answer="The model declined to answer this request.",
            answerable=False,
            refusal_reason="model_refusal",
            sources_used=[],
            numeric_claims=[],
            chunks=chunks,
            latency_ms=int((time.perf_counter() - started) * 1000),
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
        )

    payload = response.parsed or {}
    return Answer(
        question=question,
        answer=payload.get("answer", ""),
        answerable=bool(payload.get("answerable", False)),
        refusal_reason=payload.get("refusal_reason"),
        sources_used=list(payload.get("sources_used") or []),
        numeric_claims=list(payload.get("numeric_claims") or []),
        chunks=chunks,
        latency_ms=int((time.perf_counter() - started) * 1000),
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
    )
