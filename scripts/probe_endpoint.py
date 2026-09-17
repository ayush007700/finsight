"""Probe a TGI endpoint with real eval prompts: grammar on vs off, timing,
token counts, finish reason, and the first 200 chars of the answer.

    python scripts/probe_endpoint.py finsight-llama-v1-merged [--n 3] [--max-new 600]

Used to diagnose the Phase 5.2 timeouts: the merged model answered a
500-token prompt perfectly but timed out on the eval's ~6,500-token prompts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import boto3  # noqa: E402

from finsight.agent.graph import WRITER_EXTRA  # noqa: E402
from finsight.agent.qa import ANSWER_SCHEMA, SYSTEM_PROMPT  # noqa: E402
from finsight.config import get_settings  # noqa: E402
from finsight.rag.retriever import format_context, search  # noqa: E402

QUESTIONS = [
    ("How did Apple's gross margin change in fiscal 2024 and what drove it?", ["AAPL"]),
    ("What risks does NVIDIA disclose about customer concentration?", ["NVDA"]),
    ("What is Boeing's status on the 737 program?", ["BA"]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("endpoint")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=600)
    args = ap.parse_args()
    s = get_settings()
    rt = boto3.client("sagemaker-runtime", region_name=s.sagemaker_region or s.aws_region,
                      config=boto3.session.Config(read_timeout=120, retries={"max_attempts": 0}))

    for question, tickers in QUESTIONS[: args.n]:
        chunks = search(question, tickers=tickers)
        content = f"Sources:\n\n{format_context(chunks)}\n\n---\n\nQuestion: {question}"
        chat = [{"role": "system", "content": SYSTEM_PROMPT + WRITER_EXTRA}, {"role": "user", "content": content}]
        print(f"\n=== {question[:60]}  ({len(chunks)} chunks, ~{len(content) // 4} tokens)")
        for grammar in (False, True):
            body = {"messages": chat, "max_tokens": args.max_new, "temperature": 0.0}
            if grammar:
                body["response_format"] = {"type": "json", "value": ANSWER_SCHEMA}
            t0 = time.time()
            try:
                raw = rt.invoke_endpoint(EndpointName=args.endpoint, ContentType="application/json",
                                         Accept="application/json", Body=json.dumps(body))
                r = json.loads(raw["Body"].read())
                ch = r["choices"][0]
                text = ch["message"].get("content") or ""
                print(f"  grammar={grammar!s:5s} {time.time() - t0:5.1f}s  in={r['usage']['prompt_tokens']} out={r['usage']['completion_tokens']} "
                      f"finish={ch.get('finish_reason')}  |  {text[:200].replace(chr(10), ' ')!r}")
            except Exception as exc:  # noqa: BLE001
                print(f"  grammar={grammar!s:5s} {time.time() - t0:5.1f}s  FAIL {str(exc)[:120]}")


if __name__ == "__main__":
    main()
