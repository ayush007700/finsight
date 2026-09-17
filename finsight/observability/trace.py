"""Per-call records for one question, and (optionally) the same data as a
Langfuse trace.

    with collect_calls(question) as calls:
        answer = ask(question)
        calls.output = answer.answer
    total = sum(c.cost_usd for c in calls)

Every `llm.complete()` runs inside `generation()`, and every question
embedding calls `record()`, so each model call is captured with the graph
node that made it (`in_node()`), its tokens, latency and dollars. Nothing is
recorded when no collector is active, so library callers pay nothing.

Langfuse: when LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are set, the same
events become one trace per question -- a root observation for the ask, a
span per graph node, a generation per model call with model, usage and cost
-- viewable at LANGFUSE_HOST. Without the keys the SDK is never imported.
"""

from __future__ import annotations

import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from typing import Any, Iterator

from finsight.config import get_settings
from finsight.observability.cost import call_cost


@dataclass
class ModelCall:
    node: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    cost_usd: float = 0.0
    kind: str = "generation"  # or "embedding"

    def as_dict(self) -> dict:
        return asdict(self)


class Calls(list):
    """The list of calls for one question, plus the answer text once known
    (so the Langfuse trace can carry both input and output)."""
    output: Any = None
    trace_url: str | None = None


_calls: ContextVar[Calls | None] = ContextVar("finsight_calls", default=None)
_node: ContextVar[str] = ContextVar("finsight_node", default="")

# Langfuse observation types per graph node; anything else is a plain span.
_NODE_TYPES = {"retrieve": "retriever", "comply": "guardrail", "calculate": "tool"}

_langfuse_client: Any = None
_langfuse_checked = False


def _langfuse():
    """The Langfuse client, or None when tracing is not configured."""
    global _langfuse_client, _langfuse_checked
    if not _langfuse_checked:
        _langfuse_checked = True
        s = get_settings()
        if s.langfuse_public_key and s.langfuse_secret_key:
            from langfuse import Langfuse

            _langfuse_client = Langfuse(
                public_key=s.langfuse_public_key, secret_key=s.langfuse_secret_key,
                host=s.langfuse_host, environment=s.langfuse_environment,
            )
    return _langfuse_client


@contextmanager
def collect_calls(question: str | None = None, name: str = "finsight.ask") -> Iterator[Calls]:
    calls = Calls()
    token = _calls.set(calls)
    lf = _langfuse()
    root = (lf.start_as_current_observation(name=name, as_type="agent", input=question)
            if lf else nullcontext())
    try:
        with root as span:
            if lf:
                # A live API call; bad keys or no network must not break
                # answering. The trace itself is sent asynchronously.
                try:
                    calls.trace_url = lf.get_trace_url()
                except Exception:  # noqa: BLE001
                    calls.trace_url = None
            yield calls
            if lf:
                span.update(output=calls.output, metadata=summarize(calls))
    finally:
        _calls.reset(token)
        if lf:
            lf.flush()


@contextmanager
def in_node(name: str) -> Iterator[None]:
    token = _node.set(name)
    lf = _langfuse()
    span = (lf.start_as_current_observation(name=name, as_type=_NODE_TYPES.get(name, "span"))
            if lf and _calls.get() is not None else nullcontext())
    try:
        with span:
            yield
    finally:
        _node.reset(token)


def current_node() -> str:
    return _node.get()


def record(provider: str, model: str, input_tokens: int, output_tokens: int,
           latency_ms: int, kind: str = "generation") -> ModelCall:
    call = ModelCall(
        node=_node.get(), provider=provider, model=model,
        input_tokens=input_tokens, output_tokens=output_tokens, latency_ms=latency_ms,
        cost_usd=call_cost(provider, model, input_tokens, output_tokens, latency_ms),
        kind=kind,
    )
    calls = _calls.get()
    if calls is not None:
        calls.append(call)
        lf = _langfuse()
        if lf and kind == "embedding":
            # Embeddings are recorded after the fact; a zero-length
            # observation still carries model, tokens and cost.
            lf.start_observation(
                name="embed", as_type="embedding", model=model,
                usage_details={"input": input_tokens},
                cost_details={"total": call.cost_usd},
                metadata={"latency_ms": latency_ms},
            ).end()
    return call


class _Generation:
    def __init__(self, provider: str, span: Any):
        self.provider = provider
        self.span = span
        self.started = time.perf_counter()

    def finish(self, response: Any, model_hint: str = "") -> ModelCall:
        latency_ms = int((time.perf_counter() - self.started) * 1000)
        call = record(self.provider, response.model or model_hint,
                      response.input_tokens, response.output_tokens, latency_ms)
        if self.span is not None:
            self.span.update(
                model=call.model, output=response.text,
                usage_details={"input": call.input_tokens, "output": call.output_tokens},
                cost_details={"total": call.cost_usd},
                metadata={"latency_ms": latency_ms, "provider": self.provider,
                          "stop_reason": response.stop_reason},
            )
        return call


@contextmanager
def generation(provider: str, model: str, system: Any, messages: list[dict]) -> Iterator[_Generation]:
    """Wrap one model call: times it, records it, and mirrors it to Langfuse
    as a generation under the current node span."""
    lf = _langfuse()
    if lf and _calls.get() is not None:
        cm = lf.start_as_current_observation(
            name=f"{_node.get() or 'llm'}.complete", as_type="generation", model=model,
            input={"system": system, "messages": messages},
        )
    else:
        cm = nullcontext()
    with cm as span:
        yield _Generation(provider, span)


def summarize(calls: list[ModelCall]) -> dict:
    """Totals plus a per-node breakdown, for the CLI and the eval row."""
    by_node: dict[str, dict] = {}
    for c in calls:
        row = by_node.setdefault(c.node or "-", {
            "calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_ms": 0, "cost_usd": 0.0, "model": c.model,
        })
        row["calls"] += 1
        row["input_tokens"] += c.input_tokens
        row["output_tokens"] += c.output_tokens
        row["latency_ms"] += c.latency_ms
        row["cost_usd"] += c.cost_usd
    return {
        "cost_usd": sum(c.cost_usd for c in calls),
        "model_latency_ms": sum(c.latency_ms for c in calls),
        "by_node": by_node,
    }
