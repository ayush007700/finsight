"""Phase 5.4: load-test a SageMaker LLM endpoint with real eval prompts.

    python scripts/load_test.py finsight-triton-v2 --engine triton --concurrency 1 4 8 --requests 24

For each concurrency level, fires `requests` writer calls (real retrieved
sources + question, JSON schema on) with that many in flight at once, and
reports throughput and latency percentiles. The per-request work is the same
call the graph's writer makes, so the numbers translate to "answers per
minute" for the production path.

What to expect and why:
  * Throughput should rise with concurrency until the GPU saturates --
    continuous batching lets vLLM decode many sequences per step almost for
    the price of one.
  * p50 latency rises with concurrency (requests share the GPU); p95 is the
    number an SLA is written against.
  * Beyond the KV-cache budget (vLLM logged "Maximum concurrency ... 3.5x"
    for 10k-token requests), requests queue and latency jumps.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import os  # noqa: E402

from finsight.agent import llm  # noqa: E402
from finsight.agent.graph import WRITER_EXTRA  # noqa: E402
from finsight.agent.qa import ANSWER_SCHEMA, SYSTEM_PROMPT  # noqa: E402
from finsight.config import get_settings  # noqa: E402
from finsight.rag.retriever import format_context, search  # noqa: E402

QUESTIONS = [
    ("How did Apple's gross margin change in fiscal 2024 and what drove it?", ["AAPL"]),
    ("What risks does NVIDIA disclose about customer concentration?", ["NVDA"]),
    ("What is Boeing's status on the 737 program?", ["BA"]),
    ("How did Microsoft's segments perform last quarter?", ["MSFT"]),
    ("What does Amazon say about AWS growth and margins?", ["AMZN"]),
    ("What credit risks does JPMorgan highlight?", ["JPM"]),
    ("How does Costco describe membership fee trends?", ["COST"]),
    ("What legal matters does Chevron disclose?", ["CVX"]),
]


def build_prompts() -> list[list[dict]]:
    prompts = []
    for q, tickers in QUESTIONS:
        chunks = search(q, tickers=tickers)
        content = f"Sources:\n\n{format_context(chunks)}\n\n---\n\nQuestion: {q}"
        prompts.append([{"role": "user", "content": content}])
    return prompts


def one_call(endpoint: str, messages: list[dict]) -> tuple[float, int, bool]:
    t0 = time.time()
    try:
        with llm.use_model("sagemaker", endpoint):
            r = llm.complete(system=SYSTEM_PROMPT + WRITER_EXTRA, messages=messages,
                             json_schema=ANSWER_SCHEMA, max_tokens=16000)
        return time.time() - t0, r.output_tokens, True
    except Exception as exc:  # noqa: BLE001
        print(f"    error: {type(exc).__name__}: {str(exc)[:100]}")
        return time.time() - t0, 0, False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("endpoint")
    ap.add_argument("--engine", default="triton")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--requests", type=int, default=24)
    args = ap.parse_args()
    os.environ["FINSIGHT_SAGEMAKER_ENGINE"] = args.engine
    get_settings.cache_clear()

    prompts = build_prompts()
    print(f"endpoint {args.endpoint} ({args.engine}); {len(prompts)} distinct prompts; {args.requests} requests per level")
    # Warm-up: grammar compile + prefix cache.
    one_call(args.endpoint, prompts[0])

    print(f"\n{'conc':>4} {'req/s':>6} {'tok/s':>7} {'p50 s':>7} {'p95 s':>7} {'max s':>7} {'ok':>5}")
    for c in args.concurrency:
        jobs = [prompts[i % len(prompts)] for i in range(args.requests)]
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=c) as pool:
            results = list(pool.map(lambda m: one_call(args.endpoint, m), jobs))
        wall = time.time() - t0
        lat = sorted(r[0] for r in results if r[2])
        ok = len(lat)
        toks = sum(r[1] for r in results)
        if not lat:
            print(f"{c:>4}  all failed"); continue
        p50 = statistics.median(lat)
        p95 = lat[min(len(lat) - 1, int(len(lat) * 0.95))]
        print(f"{c:>4} {ok / wall:>6.2f} {toks / wall:>7.0f} {p50:>7.1f} {p95:>7.1f} {lat[-1]:>7.1f} {ok:>3}/{len(results)}")


if __name__ == "__main__":
    main()
