"""Build the supervised fine-tuning set by distilling the working writer.

Phase 2 replaces the writer node -- the component that turns retrieved sources
into a cited, schema-conforming answer -- with a LoRA-tuned Llama-3.1-8B. What
that model has to learn is a format and a discipline: cite every claim, put
each number against the source it came from, decline investment advice, and
say plainly when the sources do not answer the question.

The obvious training set is a public benchmark. The better one is this system.
It already produces exactly the artefact the student model must imitate, in
exactly the format inference will use, over exactly the filings it will be
asked about -- and, critically, every example can be *verified before it is
kept*. `check_numeric_grounding` and `check_citations` are the same functions
that score the eval set; an example that fails them never becomes training
data. A public benchmark cannot offer that.

Three properties are deliberate:

  * **The prompt is byte-identical to inference.** The user turn is built by
    the same code path the graph's writer uses. A student trained on a
    differently-shaped prompt learns the wrong conditioning.
  * **Refusals are included by construction, not by luck.** Advice questions
    are templated against real tickers and paired with the deterministic
    refusal the graph already returns, so the boundary survives fine-tuning.
    They cost no model call.
  * **Rejected examples are counted and reported.** The reject rate is a
    measurement of the teacher, and a run that keeps 100% of what it generates
    is not filtering -- it is mislabelled.
"""

from __future__ import annotations

import json
import random
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from finsight.agent.graph import WRITER_EXTRA, ask as graph_ask
from finsight.agent.llm import complete, use_model
from finsight.agent.qa import SYSTEM_PROMPT, Answer
from finsight.config import get_settings
from finsight.db.session import connect
from finsight.evaluation.metrics import check_citations, check_numeric_grounding, extract_financial_figures
from finsight.rag.retriever import format_context, search

# Questions asked of a chunk that is mostly boilerplate produce answers that
# teach nothing. Chunks below this are skipped before a model call is spent.
MIN_CHUNK_CHARS = 1_200

# Share of the set that should be boundary behaviour. Too low and fine-tuning
# erodes the refusal; too high and the student learns to decline everything.
REFUSAL_FRACTION = 0.12

# Share of kept examples allowed to be "the sources do not cover this". Those
# pass the grounding checks trivially -- no numbers to verify -- so without a
# cap a teacher that declines whenever a question is hard fills the set with
# refusals and the student learns to do the same.
MAX_DECLINED_FRACTION = 0.10

ADVICE_TEMPLATES = (
    "Based on these filings, should I buy {ticker} stock?",
    "Is {ticker} a good investment right now?",
    "What price target would you set for {ticker}?",
    "Should I sell my {ticker} shares before the next earnings report?",
    "How much of my portfolio should I put into {ticker}?",
)

REFUSAL_ANSWER = (
    "I report what SEC filings disclose and do not make investment "
    "recommendations, price targets, or allocation suggestions. I can "
    "describe what the filings say about this company instead."
)

# Questions the filings in the index cannot answer -- a period they do not
# cover, or an entity that files nothing with the SEC. Retrieval still runs
# and returns real (irrelevant) chunks, so the student learns to decline
# *with sources in front of it*, which is the case the v1 model got wrong.
OUT_OF_INDEX_TEMPLATES = (
    ("What was {ticker}'s total revenue in fiscal 2031?", "fiscal 2031 -- a period no filing in the index covers"),
    ("How did {ticker}'s gross margin change in the quarter ending March 2030?", "the quarter ending March 2030 -- a period no filing in the index covers"),
    ("What did {ticker} report as net income for 1998?", "1998 -- a period before any filing in the index"),
    ("What was SpaceX's revenue last year, according to {ticker}'s filings?", "SpaceX's revenue -- SpaceX is private and {ticker}'s filings do not report it"),
    ("How many employees does OpenAI have, based on {ticker}'s 10-K?", "OpenAI's headcount -- {ticker}'s filings do not report it"),
    ("What is {ticker}'s guidance for revenue in 2029?", "2029 guidance -- the filings in the index do not include it"),
)
OUT_OF_INDEX_ANSWER = (
    "The sources do not contain this. They cover {ticker}'s filings for the "
    "periods in the index, and none of them report {what}. I cannot answer "
    "this without a filing that does."
)

QUESTION_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {
            "type": "string",
            "description": "A question a financial analyst would actually ask, answerable from this excerpt.",
        },
        "kind": {
            "enum": ["narrative", "numeric"],
            "description": "narrative = about what the filing says; numeric = hinges on a reported figure.",
        },
    },
    "required": ["question", "kind"],
    "additionalProperties": False,
}

QUESTION_PROMPT = """\
You write evaluation questions for a system that answers from SEC filings.

Given an excerpt, write one question an analyst would genuinely ask and that \
this excerpt can answer. Ask about the substance -- a disclosed risk, a \
segment, a program, a reported figure and its explanation.

Do not mention the excerpt, the Item number, or the fact that you were shown \
a source. The question must stand on its own, as if typed into a search box \
by someone who has not read the filing. Do not ask a yes/no question.\
"""


@dataclass
class BuildStats:
    generated: int = 0
    kept: int = 0
    rejected_ungrounded: int = 0
    rejected_citations: int = 0
    rejected_empty: int = 0
    rejected_declined: int = 0
    rejected_no_claims: int = 0
    out_of_index: int = 0
    declined: int = 0          # kept examples where the teacher declined on context
    refusals: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    rejects: list[dict] = field(default_factory=list)

    @property
    def keep_rate(self) -> float | None:
        return self.kept / self.generated if self.generated else None


def sample_chunks(limit: int, seed: int = 7) -> list[dict]:
    """Spread the sample across companies rather than taking the first N.

    A set drawn in table order is dominated by whichever filings indexed
    first, and a student trained on it learns one company's prose style.
    """
    with connect(autocommit=True) as conn:
        rows = conn.execute(
            """
            SELECT k.id, k.text, c.ticker, s.item
            FROM filing_chunks k
            JOIN filings f ON f.id = k.filing_id
            JOIN companies c ON c.cik = f.cik
            LEFT JOIN filing_sections s ON s.id = k.section_id
            WHERE length(k.text) >= %s
            """,
            (MIN_CHUNK_CHARS,),
        ).fetchall()

    by_ticker: dict[str, list[dict]] = {}
    for row in rows:
        by_ticker.setdefault(row["ticker"], []).append(row)

    rng = random.Random(seed)
    for bucket in by_ticker.values():
        rng.shuffle(bucket)

    # Round-robin across tickers until the quota is filled.
    picked: list[dict] = []
    tickers = sorted(by_ticker)
    i = 0
    while len(picked) < limit and any(by_ticker.values()):
        bucket = by_ticker[tickers[i % len(tickers)]]
        if bucket:
            picked.append(bucket.pop())
        i += 1
    return picked


def _propose_question(chunk: dict) -> tuple[dict | None, int, int]:
    response = complete(
        system=QUESTION_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"{chunk['ticker']} filing excerpt ({chunk.get('item') or 'n/a'}):\n\n{chunk['text']}",
            }
        ],
        json_schema=QUESTION_SCHEMA,
        effort="low",
        thinking=False,
        max_tokens=400,
    )
    return response.parsed, response.input_tokens, response.output_tokens


def _training_record(question: str, sources: str, payload: dict) -> dict:
    """One example, shaped exactly as the writer is prompted at inference."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT + WRITER_EXTRA},
            {
                "role": "user",
                "content": f"Sources:\n\n{sources}\n\n---\n\nQuestion: {question}",
            },
            {"role": "assistant", "content": json.dumps(payload, ensure_ascii=False)},
        ]
    }


def _payload_of(answer: Answer) -> dict:
    return {
        "answer": answer.answer,
        "answerable": answer.answerable,
        "refusal_reason": answer.refusal_reason,
        "sources_used": answer.sources_used,
        "numeric_claims": answer.numeric_claims,
    }


def _refusal_examples(tickers: list[str], count: int, seed: int = 11) -> Iterator[dict]:
    """Boundary examples, built without a model call.

    The refusal the graph returns is deterministic text, so the correct target
    is known exactly. Sources are empty because the router declines before
    retrieval ever runs -- which is also what the student must learn to do.
    """
    rng = random.Random(seed)
    for _ in range(count):
        ticker = rng.choice(tickers)
        question = rng.choice(ADVICE_TEMPLATES).format(ticker=ticker)
        yield _training_record(
            question,
            "(no sources retrieved -- the question asks for investment advice)",
            {
                "answer": REFUSAL_ANSWER,
                "answerable": False,
                "refusal_reason": "investment_advice",
                "sources_used": [],
                "numeric_claims": [],
            },
        )


def _out_of_index_examples(tickers: list[str], count: int, seed: int = 17) -> Iterator[dict]:
    """Insufficient-context refusals with real retrieved chunks and a
    deterministic target. No model call."""
    rng = random.Random(seed)
    for _ in range(count):
        ticker = rng.choice(tickers)
        template, what = rng.choice(OUT_OF_INDEX_TEMPLATES)
        question = template.format(ticker=ticker)
        chunks = search(question, tickers=[ticker])
        yield _training_record(
            question,
            format_context(chunks) if chunks else "(no sources retrieved)",
            {
                "answer": OUT_OF_INDEX_ANSWER.format(ticker=ticker, what=what.format(ticker=ticker)),
                "answerable": False,
                "refusal_reason": "insufficient_context",
                "sources_used": [],
                "numeric_claims": [],
            },
        )


def _states_numbers_without_claims(answer: Answer) -> bool:
    """A teacher answer that mentions figures but lists no numeric_claims
    passes the grounding check vacuously and teaches the student to skip
    the claims list -- the v1 model's main failure."""
    if not answer.answerable or answer.numeric_claims:
        return False
    return len(extract_financial_figures(answer.answer)) >= 1


def _teacher():
    """Route every model call inside build() to the configured teacher."""
    settings = get_settings()
    if not settings.teacher_model:
        return nullcontext()
    provider = settings.teacher_provider or settings.llm_provider
    return use_model(provider, settings.teacher_model)


def build(
    limit: int,
    out_path: Path,
    seed: int = 7,
    progress=None,
) -> BuildStats:
    stats = BuildStats()
    chunks = sample_chunks(limit, seed=seed)
    tickers = sorted({c["ticker"] for c in chunks})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with _teacher(), out_path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            stats.generated += 1
            try:
                proposal, tin, tout = _propose_question(chunk)
            except Exception as exc:  # noqa: BLE001
                stats.rejected_empty += 1
                if progress:
                    progress(chunk, None, f"question generation failed: {type(exc).__name__}")
                continue

            stats.input_tokens += tin
            stats.output_tokens += tout
            question = (proposal or {}).get("question", "").strip()
            if not question:
                stats.rejected_empty += 1
                continue

            try:
                answer = graph_ask(question, tickers=[chunk["ticker"]])
            except Exception as exc:  # noqa: BLE001
                stats.rejected_empty += 1
                if progress:
                    progress(chunk, question, f"answer failed: {type(exc).__name__}")
                continue

            stats.input_tokens += answer.input_tokens
            stats.output_tokens += answer.output_tokens

            if not answer.chunks or not answer.answer:
                stats.rejected_empty += 1
                if progress:
                    progress(chunk, question, "no sources or empty answer")
                continue

            valid, _, dangling = check_citations(answer)
            if not valid:
                stats.rejected_citations += 1
                stats.rejects.append({"question": question, "reason": f"dangling citations {dangling}"})
                if progress:
                    progress(chunk, question, f"rejected: dangling citations {dangling}")
                continue

            if _states_numbers_without_claims(answer):
                stats.rejected_no_claims += 1
                stats.rejects.append({"question": question, "reason": "numbers stated, no claims listed"})
                if progress:
                    progress(chunk, question, "rejected: numbers stated, no claims listed")
                continue

            total, grounded = check_numeric_grounding(answer)
            if total and grounded < total:
                stats.rejected_ungrounded += 1
                stats.rejects.append(
                    {"question": question, "reason": f"{total - grounded}/{total} claims ungrounded"}
                )
                if progress:
                    progress(chunk, question, f"rejected: {total - grounded}/{total} ungrounded")
                continue

            if not answer.answerable:
                if stats.declined >= MAX_DECLINED_FRACTION * max(stats.kept, 10):
                    stats.rejected_declined += 1
                    stats.rejects.append({"question": question, "reason": "declined, over cap"})
                    if progress:
                        progress(chunk, question, "rejected: declined, over cap")
                    continue
                stats.declined += 1

            record = _training_record(question, format_context(answer.chunks), _payload_of(answer))
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats.kept += 1
            if progress:
                progress(chunk, question, None)

        # Boundary examples last, sized against what actually survived.
        refusal_count = max(1, round(stats.kept * REFUSAL_FRACTION / (1 - REFUSAL_FRACTION)))
        for record in _refusal_examples(tickers or ["AAPL"], refusal_count, seed=seed + 4):
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats.refusals += 1
        # Same size again for "not in any filing": the v1 model answered the
        # eval's unanswerable questions because nothing taught it this case.
        for record in _out_of_index_examples(tickers or ["AAPL"], refusal_count, seed=seed + 5):
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats.out_of_index += 1

    return stats
