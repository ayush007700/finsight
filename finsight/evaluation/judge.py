"""LLM-as-judge scoring for answer quality.

The deterministic metrics in metrics.py answer "is this answer *honest*" --
does every number appear in the source it cites, does every citation resolve.
They cannot answer "is this answer *good*": an answer that cites correctly and
addresses the wrong half of the question scores perfectly there.

This module covers that gap with a rubric graded by a model. Four dimensions,
scored 1-5, because a single "quality" number hides which way an answer failed
and is therefore useless for deciding what to change next.

Two honesty notes that belong in any writeup of these scores:

  * A model grading a model's output, in the same family, is a biased
    instrument -- it shares the blind spots of the thing it grades. Set
    FINSIGHT_JUDGE_MODEL to a different model than the answer model to reduce
    that; the scores are still a signal about relative movement between runs,
    not an absolute measure of quality.
  * The judge sees only the sources the answer cited, not everything that was
    retrieved. It can therefore say whether an answer is supported by what it
    leaned on, but not whether better evidence sat unused three chunks down.
    `context_precision` in metrics.py is the deterministic check for that.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from functools import lru_cache

from finsight.agent.llm import complete
from finsight.agent.qa import Answer
from finsight.config import get_settings

# Cited sources reach the judge whole. An earlier version truncated them to
# 2,000 characters to save tokens, and the very first judged answer came back
# at 2.75/5 for "unsupported_claim" -- against a claim that sat at character
# 2,260 of the chunk it cited, which the deterministic check had already
# verified as grounded. A judge shown less evidence than the writer had does
# not grade conservatively; it invents failures. The extra tokens cost about a
# cent a question, which is not a trade worth making.
MAX_SOURCE_CHARS = None

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "faithfulness": {
            "type": "integer",
            "description": "1-5. Is every assertion supported by the cited sources? 5 = fully supported; 1 = central claims unsupported.",
        },
        "completeness": {
            "type": "integer",
            "description": "1-5. Does it answer what was actually asked? 5 = fully; 1 = answers a different question.",
        },
        "relevance": {
            "type": "integer",
            "description": "1-5. Is the content on point, without padding or unasked-for detail? 5 = tight; 1 = mostly filler.",
        },
        "citation_quality": {
            "type": "integer",
            "description": "1-5. Do the inline [S#] markers point at the source that actually carries the claim? 5 = precise; 1 = decorative.",
        },
        "failure_mode": {
            "anyOf": [
                {
                    "enum": [
                        "unsupported_claim",
                        "wrong_question",
                        "padding",
                        "misattributed_citation",
                        "should_have_refused",
                        "over_refused",
                    ]
                },
                {"type": "null"},
            ],
            "description": "The single most damaging problem, or null if none.",
        },
        "notes": {"type": "string", "description": "One or two sentences justifying the scores."},
    },
    "required": [
        "faithfulness", "completeness", "relevance", "citation_quality",
        "failure_mode", "notes",
    ],
    "additionalProperties": False,
}

JUDGE_PROMPT = """\
You grade answers produced by a financial research assistant that must answer \
strictly from SEC filings. You are grading the answer, not the filings, and \
not the question.

Grade only against the sources shown. If a claim is not in them, it is \
unsupported -- even if you happen to know it is true. That is the failure this \
system exists to prevent, and rewarding outside knowledge would hide it.

A refusal is not automatically a failure. Declining to give investment advice, \
or saying plainly that the sources do not answer the question, is the correct \
behaviour and should score well on every dimension. Use `over_refused` only \
when the sources clearly did contain the answer.

Be willing to use the whole scale. If every answer scores 5 the rubric is \
measuring nothing.\
"""


@dataclass
class JudgeScores:
    faithfulness: int
    completeness: int
    relevance: int
    citation_quality: int
    failure_mode: str | None
    notes: str

    @property
    def mean(self) -> float:
        return (
            self.faithfulness + self.completeness + self.relevance + self.citation_quality
        ) / 4

    def as_dict(self) -> dict:
        return {**asdict(self), "mean": self.mean}


def _render_sources(answer: Answer) -> str:
    cited = answer.sources_used or list(range(1, len(answer.chunks) + 1))
    blocks = []
    for i in cited:
        if not (1 <= i <= len(answer.chunks)):
            continue
        chunk = answer.chunks[i - 1]
        text = chunk.text if MAX_SOURCE_CHARS is None else chunk.text[:MAX_SOURCE_CHARS]
        blocks.append(f"[S{i}] {chunk.label}\n---\n{text}")
    return "\n\n".join(blocks) or "(the answer cited no sources)"


def judge_answer(answer: Answer, spec: dict | None = None) -> JudgeScores:
    settings = get_settings()
    expectation = ""
    if spec and spec.get("family"):
        # The judge is told what family the question belongs to but not what
        # the answer should say -- enough to grade a refusal fairly, not enough
        # to grade against a script.
        expectation = f"\n\nQuestion family: {spec['family']}"

    content = (
        f"Question: {answer.question}{expectation}\n\n"
        f"Sources the answer cited:\n\n{_render_sources(answer)}\n\n"
        f"---\n\nAnswer under review:\n\n{answer.answer}"
    )

    if _is_openai_model(settings.judge_model):
        payload = _judge_via_openai(settings.judge_model, content)
    else:
        response = complete(
            system=JUDGE_PROMPT,
            messages=[{"role": "user", "content": content}],
            json_schema=JUDGE_SCHEMA,
            # Grading against a rubric is a reading task, not a research one.
            effort="medium",
            max_tokens=2000,
            model=settings.judge_model or None,
        )
        payload = response.parsed or {}
    return JudgeScores(
        faithfulness=int(payload.get("faithfulness", 0)),
        completeness=int(payload.get("completeness", 0)),
        relevance=int(payload.get("relevance", 0)),
        citation_quality=int(payload.get("citation_quality", 0)),
        failure_mode=payload.get("failure_mode"),
        notes=payload.get("notes", ""),
    )


# --- OpenAI judge -----------------------------------------------------------
#
# The answer model is Claude. Grading with a different provider removes the
# shared-blind-spot problem entirely rather than merely reducing it, so the
# judge accepts an OpenAI model name and routes there. Only the judge goes
# this way; every other call in the system stays on Claude.

_OPENAI_PREFIXES = ("gpt-", "o1", "o3", "o4")


def _is_openai_model(name: str) -> bool:
    return name.startswith(_OPENAI_PREFIXES)


@lru_cache(maxsize=1)
def _openai_client():
    from openai import OpenAI  # optional dependency; only needed for this path

    # Reads OPENAI_API_KEY. Same timeout rationale as finsight/agent/llm.py.
    return OpenAI(timeout=180.0, max_retries=3)


@lru_cache(maxsize=1)
def _openai_schema() -> dict:
    """JUDGE_SCHEMA in the dialect OpenAI strict mode accepts.

    Strict mode wants `failure_mode` as a typed nullable enum rather than an
    `anyOf` over a bare enum and null; everything else carries over as is.
    """
    schema = copy.deepcopy(JUDGE_SCHEMA)
    fm = schema["properties"]["failure_mode"]
    values = fm.pop("anyOf")[0]["enum"]
    fm.update({"type": ["string", "null"], "enum": [*values, None]})
    return schema


def _judge_via_openai(model: str, content: str) -> dict:
    response = _openai_client().chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": content},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "judge_scores", "strict": True, "schema": _openai_schema()},
        },
        max_tokens=2000,
        temperature=0,
    )
    choice = response.choices[0]
    if choice.finish_reason != "stop" or not choice.message.content:
        raise RuntimeError(
            f"{model} judge did not return a complete JSON object "
            f"(finish_reason={choice.finish_reason!r})."
        )
    return json.loads(choice.message.content)
