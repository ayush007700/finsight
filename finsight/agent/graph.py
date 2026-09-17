"""Phase 3: multi-agent orchestration in LangGraph.

The Phase 1 agent does one thing -- retrieve, then answer. That is the right
baseline and it scores well, but the eval set already exposes two structural
limits:

  * It answers every question the same way. "What did management say about
    supply risk" and "how did gross margin move over five years" need
    different evidence -- narrative chunks for one, tagged XBRL facts for the
    other -- and a single retrieve-then-answer path can only supply the first.
  * Nothing inspects the answer before it is returned. Grounding is measured
    afterwards, in the eval harness, which is to say after a wrong answer has
    already been given to the user.

The graph splits the work into nodes with one job each:

    router -> retrieve and/or calculate -> writer -> compliance -> [revise once]

Two rules hold the design together.

Facts pulled from SQL enter the writer's world as numbered sources, exactly
like retrieved chunks. A citation therefore means the same thing whichever
agent supplied the evidence, and the Phase 1 grounding check keeps working
without knowing the graph exists.

Compliance is deterministic. It reuses the eval metrics rather than asking a
model to grade a model, so the gate cannot be talked out of its verdict -- and
the number it enforces at answer time is the same number the scorecard reports
afterwards.
"""

from __future__ import annotations

import time
from contextlib import nullcontext
from typing import Any, Literal, Sequence, TypedDict

from langgraph.graph import END, START, StateGraph

from finsight.agent.llm import complete, use_model
from finsight.config import get_settings
from finsight.agent.qa import ANSWER_SCHEMA, SYSTEM_PROMPT, Answer
from finsight.db.session import connect
from finsight.observability.trace import collect_calls, in_node
from finsight.rag.retriever import RetrievedChunk, format_context, search

# One revision only. A second pass on the same evidence tends to reword rather
# than re-ground, and every pass is another paid model call.
MAX_REVISIONS = 1

# How many fiscal years the calculation node pulls. Five covers the trend
# questions in the eval set without flooding the writer's context.
FACT_YEARS = 5


# --------------------------------------------------------------------- router

ROUTER_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {
            "enum": ["narrative", "numeric", "hybrid", "advice", "out_of_scope"],
            "description": (
                "narrative = answerable from filing prose; numeric = hinges on "
                "reported financial line items; hybrid = needs both; advice = "
                "asks for a buy/sell/hold, price target, or allocation; "
                "out_of_scope = about a company or period the filings cannot cover."
            ),
        },
        "tickers": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Tickers the question is about, uppercase. Empty if unclear.",
        },
        "rationale": {"type": "string", "description": "One sentence."},
    },
    "required": ["intent", "tickers", "rationale"],
    "additionalProperties": False,
}

ROUTER_PROMPT = """\
You route questions in a financial research system. Classify the question and \
name the tickers it concerns. Do not answer it.

Route to `numeric` only when the answer hinges on reported financial line \
items (revenue, margins, net income and their trends), which this system reads \
from tagged XBRL rather than from prose. Route to `narrative` when the answer \
is what a filing says. Route to `hybrid` when it needs both -- a figure and \
the management commentary explaining it.

`advice` covers any request for a buy/sell/hold call, a price target, or \
portfolio allocation, however it is phrased. `out_of_scope` covers questions \
about companies that do not file with the SEC, and questions about the future \
that no filing can answer.\
"""


# ------------------------------------------------------------------- writer

WRITER_EXTRA = """\

Some sources are labelled `XBRL annual_financials`. Those are figures computed \
in SQL from tagged XBRL facts, not prose from a filing. Cite them the same way \
you cite any other source. Values in them are stated in whole dollars; you may \
restate a value in billions when you quote it, but you must not compute new \
figures from them.\
"""

REVISION_PROMPT = """\

A compliance check rejected your previous draft for these reasons:

{issues}

Rewrite the answer so every remaining claim is supported by the sources above. \
Drop any figure you cannot cite rather than restating it. Do not defend the \
previous draft.\
"""


class GraphState(TypedDict, total=False):
    question: str
    tickers: list[str] | None
    forms: list[str] | None
    top_k: int | None

    intent: str
    routed_tickers: list[str]

    chunks: list[RetrievedChunk]
    draft: dict[str, Any]
    issues: list[str]
    revisions: int

    input_tokens: int
    output_tokens: int


def _route(state: GraphState) -> GraphState:
    response = complete(
        system=ROUTER_PROMPT,
        messages=[{"role": "user", "content": state["question"]}],
        json_schema=ROUTER_SCHEMA,
        # Routing is a classification, not a reasoning task; paying for high
        # effort and thinking here buys nothing and doubles the graph's cost.
        effort="low",
        thinking=False,
        max_tokens=512,
    )
    payload = response.parsed or {}
    # Tickers supplied by the caller win: the eval set states them, and a
    # router guess that disagrees would silently change what is retrieved.
    routed = [t.upper() for t in (payload.get("tickers") or [])]
    return {
        "intent": payload.get("intent", "narrative"),
        "routed_tickers": list(state.get("tickers") or []) or routed,
        "input_tokens": state.get("input_tokens", 0) + response.input_tokens,
        "output_tokens": state.get("output_tokens", 0) + response.output_tokens,
        "revisions": 0,
        "chunks": [],
    }


def _retrieve(state: GraphState) -> GraphState:
    chunks = search(
        state["question"],
        top_k=state.get("top_k"),
        tickers=state.get("routed_tickers") or None,
        forms=state.get("forms"),
    )
    return {"chunks": list(state.get("chunks") or []) + chunks}


def _facts_chunk(ticker: str, rows: list[dict]) -> RetrievedChunk:
    """Render SQL facts as a citable source.

    Values stay raw rather than pretty-printed: the grounding check compares
    the digits a claim asserts against the digits in the source it cited, so
    "391035000000" here is what lets a claim of "$391.0 billion" verify.
    """
    header = (
        "fiscal_year | period_end | revenue | gross_profit | operating_income | "
        "net_income | gross_margin_pct | operating_margin_pct | net_margin_pct"
    )
    lines = [f"{ticker} annual financials, computed in SQL from tagged XBRL facts", header]
    for r in rows:
        lines.append(
            " | ".join(
                "-" if r[k] is None else str(r[k])
                for k in (
                    "fiscal_year", "period_end", "revenue", "gross_profit",
                    "operating_income", "net_income", "gross_margin_pct",
                    "operating_margin_pct", "net_margin_pct",
                )
            )
        )
    return RetrievedChunk(
        chunk_id=-1,
        text="\n".join(lines),
        ticker=ticker,
        company=ticker,
        form="XBRL",
        fiscal_year=None,
        fiscal_period=None,
        period_of_report=None,
        item="annual_financials",
        section_title="Computed in SQL from tagged XBRL facts",
        accession_no="",
        url=None,
        similarity=1.0,
    )


def _calculate(state: GraphState) -> GraphState:
    """Pull reported figures from SQL. The model never does the arithmetic."""
    facts: list[RetrievedChunk] = []
    with connect(autocommit=True) as conn:
        for ticker in state.get("routed_tickers") or []:
            rows = conn.execute(
                """
                SELECT fiscal_year, period_end, revenue, gross_profit,
                       operating_income, net_income, gross_margin_pct,
                       operating_margin_pct, net_margin_pct
                FROM annual_financials
                WHERE ticker = %s
                ORDER BY fiscal_year DESC
                LIMIT %s
                """,
                (ticker.upper(), FACT_YEARS),
            ).fetchall()
            if rows:
                facts.append(_facts_chunk(ticker.upper(), rows))
    return {"chunks": list(state.get("chunks") or []) + facts}


def _writer_model():
    """The writer is the one node Phase 2 swaps for Llama; everything else
    stays on the answer model."""
    settings = get_settings()
    if not settings.writer_model:
        return nullcontext()
    return use_model(settings.writer_provider or settings.llm_provider, settings.writer_model)


def _write(state: GraphState) -> GraphState:
    chunks = state.get("chunks") or []
    if not chunks:
        return {
            "draft": {
                "answer": "No filings in the index match this question.",
                "answerable": False,
                "refusal_reason": "insufficient_context",
                "sources_used": [],
                "numeric_claims": [],
            }
        }

    content = f"Sources:\n\n{format_context(chunks)}\n\n---\n\nQuestion: {state['question']}"
    if state.get("issues"):
        content += REVISION_PROMPT.format(
            issues="\n".join(f"- {i}" for i in state["issues"])
        )

    with _writer_model():
        response = complete(
            system=SYSTEM_PROMPT + WRITER_EXTRA,
            messages=[{"role": "user", "content": content}],
            json_schema=ANSWER_SCHEMA,
            max_tokens=16000,
        )
    if response.refused:
        return {
            "draft": {
                "answer": "The model declined to answer this request.",
                "answerable": False,
                "refusal_reason": "model_refusal",
                "sources_used": [],
                "numeric_claims": [],
            },
            "input_tokens": state.get("input_tokens", 0) + response.input_tokens,
            "output_tokens": state.get("output_tokens", 0) + response.output_tokens,
        }

    return {
        "draft": response.parsed or {},
        "input_tokens": state.get("input_tokens", 0) + response.input_tokens,
        "output_tokens": state.get("output_tokens", 0) + response.output_tokens,
    }


def _refuse(state: GraphState) -> GraphState:
    """Investment advice is declined without spending a writer call on it."""
    return {
        "draft": {
            "answer": (
                "I report what SEC filings disclose and do not make investment "
                "recommendations, price targets, or allocation suggestions. I can "
                "describe what the filings say about this company instead."
            ),
            "answerable": False,
            "refusal_reason": "investment_advice",
            "sources_used": [],
            "numeric_claims": [],
        },
        "chunks": [],
    }


def _comply(state: GraphState) -> GraphState:
    """Deterministic gate: the eval metrics, run before the answer is returned."""
    from finsight.evaluation.metrics import check_citations, check_numeric_grounding, extract_financial_figures

    candidate = _to_answer(state, latency_ms=0)
    issues: list[str] = []

    valid, _, dangling = check_citations(candidate)
    if not valid:
        issues.append(
            f"Citations {dangling} do not correspond to any provided source."
        )

    total, grounded = check_numeric_grounding(candidate)
    if total and grounded < total:
        issues.append(
            f"{total - grounded} of {total} numeric claims could not be found in "
            "the source they cite."
        )

    # A figure stated in prose but absent from numeric_claims is invisible to
    # the grounding check above. That is how an answer can be "100% grounded"
    # with nothing verified. Treat it as a defect to revise, not a pass.
    stated = extract_financial_figures(candidate.answer)
    if candidate.answerable and stated and not candidate.numeric_claims:
        issues.append(
            f"The answer states {len(stated)} figure(s) ({', '.join(stated[:4])}) but "
            "numeric_claims is empty. "
            "List every figure you state, copied exactly from its source, with the "
            "source index."
        )

    return {"issues": issues, "revisions": state.get("revisions", 0) + 1}


# ------------------------------------------------------------------- wiring


def _after_router(state: GraphState) -> Literal["retrieve", "calculate", "refuse"]:
    intent = state.get("intent")
    if intent == "advice":
        return "refuse"
    if intent == "numeric":
        return "calculate"
    # hybrid retrieves first and falls through to calculate; narrative and
    # out_of_scope retrieve and go straight to the writer. out_of_scope still
    # retrieves on purpose -- an answer that names what is missing is better
    # evidenced than one that guesses nothing exists.
    return "retrieve"


def _after_retrieve(state: GraphState) -> Literal["calculate", "write"]:
    return "calculate" if state.get("intent") == "hybrid" else "write"


def _after_comply(state: GraphState) -> Literal["write", "__end__"]:
    if state.get("issues") and state.get("revisions", 0) <= MAX_REVISIONS:
        return "write"
    return END


def _named(name: str, fn):
    """Run a node inside `in_node(name)` so every model call it makes is
    recorded against that node (finsight.observability)."""
    def run(state: GraphState) -> GraphState:
        with in_node(name):
            return fn(state)
    run.__name__ = fn.__name__
    return run


def build_graph():
    builder = StateGraph(GraphState)
    for name, fn in (("route", _route), ("retrieve", _retrieve), ("calculate", _calculate),
                     ("write", _write), ("refuse", _refuse), ("comply", _comply)):
        builder.add_node(name, _named(name, fn))

    builder.add_edge(START, "route")
    builder.add_conditional_edges("route", _after_router)
    builder.add_conditional_edges("retrieve", _after_retrieve)
    builder.add_edge("calculate", "write")
    builder.add_edge("write", "comply")
    builder.add_conditional_edges("comply", _after_comply)
    builder.add_edge("refuse", END)
    return builder.compile()


_GRAPH = None


def get_graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    return _GRAPH


def _to_answer(state: GraphState, latency_ms: int) -> Answer:
    draft = state.get("draft") or {}
    return Answer(
        question=state["question"],
        answer=draft.get("answer", ""),
        answerable=bool(draft.get("answerable", False)),
        refusal_reason=draft.get("refusal_reason"),
        sources_used=list(draft.get("sources_used") or []),
        numeric_claims=list(draft.get("numeric_claims") or []),
        chunks=list(state.get("chunks") or []),
        latency_ms=latency_ms,
        input_tokens=state.get("input_tokens", 0),
        output_tokens=state.get("output_tokens", 0),
    )


def ask(
    question: str,
    top_k: int | None = None,
    tickers: Sequence[str] | None = None,
    forms: Sequence[str] | None = None,
    fiscal_years: Sequence[int] | None = None,
) -> Answer:
    """Same signature and return type as the Phase 1 agent, so the eval harness
    and the CLI can run either engine against the same scorecard."""
    started = time.perf_counter()
    with collect_calls(question) as calls:
        final = get_graph().invoke(
            {
                "question": question,
                "tickers": list(tickers) if tickers else None,
                "forms": list(forms) if forms else None,
                "top_k": top_k,
            }
        )
        answer = _to_answer(final, int((time.perf_counter() - started) * 1000))
        calls.output = answer.answer  # while the trace is still open
    answer.calls = calls
    answer.cost_usd = sum(c.cost_usd for c in calls)
    answer.trace_url = calls.trace_url
    return answer
