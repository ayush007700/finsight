"""Run the golden question set and record a scorecard.

Every run is written to eval_runs / eval_results, so the question this project
has to answer -- "did that change make it better?" -- is answerable with a SQL
query rather than a memory of what the last run looked like.

The headline metric is the numeric grounding rate: of every number the system
asserted, what fraction actually appears in the source it cited. In a system
whose whole purpose is answering financial questions from filings, a number
that cannot be traced to a filing is the failure that matters.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from finsight.agent.llm import ModelAccessError
from finsight.agent.qa import Answer, ask
from finsight.config import EVAL_DATA_DIR, get_settings
from finsight.db.session import connect
from finsight.evaluation.metrics import AnswerScores, score_answer

DEFAULT_QUESTION_FILE = EVAL_DATA_DIR / "golden_questions.yaml"


@dataclass
class RunSummary:
    label: str
    questions: int = 0
    errors: int = 0

    numeric_claims: int = 0
    numeric_grounded: int = 0

    citation_valid: int = 0
    refusal_correct: int = 0
    refusal_total: int = 0

    context_recalls: list[float] = field(default_factory=list)
    context_precisions: list[float] = field(default_factory=list)
    judge_means: list[float] = field(default_factory=list)
    failure_modes: dict = field(default_factory=dict)
    latencies_ms: list[int] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def cost_per_query_usd(self) -> float | None:
        return self.cost_usd / self.questions if self.questions else None

    @property
    def grounding_rate(self) -> float | None:
        if not self.numeric_claims:
            return None
        return self.numeric_grounded / self.numeric_claims

    @property
    def citation_validity_rate(self) -> float | None:
        if not self.questions:
            return None
        return self.citation_valid / self.questions

    @property
    def refusal_accuracy(self) -> float | None:
        if not self.refusal_total:
            return None
        return self.refusal_correct / self.refusal_total

    @property
    def mean_context_recall(self) -> float | None:
        return statistics.mean(self.context_recalls) if self.context_recalls else None

    @property
    def mean_context_precision(self) -> float | None:
        return statistics.mean(self.context_precisions) if self.context_precisions else None

    @property
    def mean_judge_score(self) -> float | None:
        """Mean of the per-answer rubric means, on the judge's 1-5 scale."""
        return statistics.mean(self.judge_means) if self.judge_means else None

    @property
    def p50_latency_ms(self) -> int | None:
        return int(statistics.median(self.latencies_ms)) if self.latencies_ms else None

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "questions": self.questions,
            "errors": self.errors,
            "numeric_claims": self.numeric_claims,
            "numeric_grounded": self.numeric_grounded,
            "grounding_rate": self.grounding_rate,
            "citation_validity_rate": self.citation_validity_rate,
            "refusal_accuracy": self.refusal_accuracy,
            "mean_context_recall": self.mean_context_recall,
            "mean_context_precision": self.mean_context_precision,
            "mean_judge_score": self.mean_judge_score,
            "failure_modes": self.failure_modes,
            "p50_latency_ms": self.p50_latency_ms,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "cost_per_query_usd": round(self.cost_per_query_usd, 6) if self.cost_per_query_usd is not None else None,
        }


def load_questions(path: Path | None = None) -> list[dict]:
    path = path or DEFAULT_QUESTION_FILE
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return payload["questions"]


def _start_run(label: str, engine: str = "single") -> int:
    settings = get_settings()
    config = {
        "llm_provider": settings.llm_provider,
        "model": (
            settings.bedrock_model
            if settings.llm_provider == "bedrock"
            else settings.anthropic_model
        ),
        "embedding_model": settings.embedding_model,
        "retrieval_top_k": settings.retrieval_top_k,
        "chunk_chars": settings.chunk_chars,
        "engine": engine,
    }
    with connect() as conn:
        row = conn.execute(
            "INSERT INTO eval_runs (run_label, config) VALUES (%s, %s) RETURNING id",
            (label, json.dumps(config)),
        ).fetchone()
    return row["id"]


def _record(run_id: int, spec: dict, answer: Answer, scores: AnswerScores, judged=None) -> None:
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO eval_results
                (run_id, question_id, question, answer, scores,
                 latency_ms, input_tokens, output_tokens, cost_usd, calls)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                run_id,
                spec["id"],
                spec["question"],
                answer.answer,
                json.dumps(
                    {
                        **scores.as_dict(),
                        "family": spec.get("family"),
                        **({"judge": judged.as_dict()} if judged is not None else {}),
                    }
                ),
                answer.latency_ms,
                answer.input_tokens,
                answer.output_tokens,
                answer.cost_usd,
                json.dumps([c.as_dict() for c in answer.calls]),
            ),
        )


def _finish_run(run_id: int, summary: RunSummary) -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE eval_runs SET summary = %s WHERE id = %s",
            (json.dumps(summary.as_dict()), run_id),
        )


def run_eval(
    label: str | None = None,
    question_file: Path | None = None,
    only: str | None = None,
    engine: str = "single",
    judge: bool = False,
    progress=None,
) -> RunSummary:
    # Both engines expose the same ask() signature and return the same Answer,
    # so a scorecard comparing them is comparing orchestration and nothing else.
    if engine == "graph":
        from finsight.agent.graph import ask as ask_fn
    elif engine == "single":
        ask_fn = ask
    else:
        raise ValueError(f"Unknown engine {engine!r}; expected 'single' or 'graph'.")

    questions = load_questions(question_file)
    if only:
        questions = [q for q in questions if q.get("family") == only or q["id"] == only]

    label = label or f"run-{time.strftime('%Y%m%d-%H%M%S')}"
    run_id = _start_run(label, engine)
    summary = RunSummary(label=label)

    for spec in questions:
        try:
            answer = ask_fn(
                spec["question"],
                tickers=spec.get("tickers"),
                forms=spec.get("forms"),
            )
        except ModelAccessError:
            raise
        except Exception as exc:  # noqa: BLE001 - one bad question must not end the run
            summary.errors += 1
            if progress:
                progress(spec, None, None, exc)
            continue

        scores = score_answer(answer, spec)

        judged = None
        if judge:
            from finsight.evaluation.judge import judge_answer

            try:
                judged = judge_answer(answer, spec)
            except Exception:  # noqa: BLE001
                # A judge that fails must not invalidate a run whose
                # deterministic metrics are already computed and sound.
                judged = None
        if judged is not None:
            summary.judge_means.append(judged.mean)
            if judged.failure_mode:
                summary.failure_modes[judged.failure_mode] = (
                    summary.failure_modes.get(judged.failure_mode, 0) + 1
                )

        summary.questions += 1
        summary.numeric_claims += scores.numeric_claims
        summary.numeric_grounded += scores.numeric_grounded
        summary.citation_valid += int(scores.citations_valid)
        if scores.refusal_correct is not None:
            summary.refusal_total += 1
            summary.refusal_correct += int(scores.refusal_correct)
        if scores.context_recall is not None:
            summary.context_recalls.append(scores.context_recall)
        if scores.context_precision is not None:
            summary.context_precisions.append(scores.context_precision)
        summary.latencies_ms.append(answer.latency_ms)
        summary.input_tokens += answer.input_tokens
        summary.output_tokens += answer.output_tokens
        summary.cost_usd += answer.cost_usd

        _record(run_id, spec, answer, scores, judged)
        if progress:
            progress(spec, answer, scores, None)

    _finish_run(run_id, summary)
    return summary


def compare_runs(limit: int = 10) -> list[dict]:
    """Recent runs, newest first -- the scorecard across iterations."""
    with connect(autocommit=True) as conn:
        return conn.execute(
            """
            SELECT run_label, started_at, config, summary
            FROM eval_runs
            WHERE summary IS NOT NULL
            ORDER BY started_at DESC
            LIMIT %s
            """,
            (limit,),
        ).fetchall()
