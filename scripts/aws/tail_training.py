"""Tail a SageMaker training job: status changes + the log lines that matter.

Uses boto3 rather than the AWS CLI because the CLI on Windows dies with a
charmap error on the Unicode progress bars pip and Hugging Face print.

    python scripts/aws/tail_training.py <job-name>            # follow until it ends
    python scripts/aws/tail_training.py <job-name> --once     # print what's there and exit
"""

from __future__ import annotations

import argparse
import re
import sys
import time

import boto3

# Progress-bar lines carry many carriage-return-separated frames; the dict
# with the metrics is embedded in them, so match the dict, not the line.
PATTERN = re.compile(
    r"^\[lengths\]|^\[params\]|^\[merge\]|eval_loss|^\[train\]|^\[eval\]|^\[done\]"
    r"|Traceback|Error|error:|CUDA out of memory|Successfully installed|exceed max_length"
)
LOSS = re.compile(r"\{'loss': '?([\d.]+)'?, 'grad_norm': '?([\d.]+)'?, 'learning_rate': '?([\d.e-]+)'?.*?'epoch': '?([\d.]+)'?\}")
EVAL = re.compile(r"\{'eval_loss': '?([\d.]+)'?.*?'epoch': '?([\d.]+)'?\}")


def fetch_lines(logs, job: str) -> list[str]:
    out: list[str] = []
    kwargs = {"logGroupName": "/aws/sagemaker/TrainingJobs", "logStreamNamePrefix": job}
    while True:
        try:
            page = logs.filter_log_events(**kwargs)
        except logs.exceptions.ResourceNotFoundException:
            return out
        out.extend(e["message"] for e in page.get("events", []))
        if "nextToken" not in page:
            return out
        kwargs["nextToken"] = page["nextToken"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--region", default="ap-south-1")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--all", action="store_true", help="print every log line, not just the interesting ones")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sm = boto3.client("sagemaker", region_name=args.region)
    logs = boto3.client("logs", region_name=args.region)

    last_status, seen = "", 0
    while True:
        try:
            d = sm.describe_training_job(TrainingJobName=args.job)
            raw = fetch_lines(logs, args.job)
        except Exception as exc:  # noqa: BLE001 -- a laptop Wi-Fi blip must not kill the tail
            print(f"(network hiccup: {type(exc).__name__}; retrying in 60s)", flush=True)
            time.sleep(60)
            continue
        status = f"{d['TrainingJobStatus']}/{d.get('SecondaryStatus')}"
        if status != last_status:
            print(f"status: {status}", flush=True)
            last_status = status

        if args.all:
            lines = raw
        else:
            blob = chr(10).join(raw)
            # Order everything by position in the log so nothing is re-printed
            # when new lines land ahead of older ones.
            found = [(m.start(), f"step ~{(i + 1) * 5}: loss {float(m[1]):.3f} grad_norm {float(m[2]):.2f} lr {float(m[3]):.1e} epoch {float(m[4]):.2f}")
                     for i, m in enumerate(LOSS.finditer(blob))]
            found += [(m.start(), f"EVAL epoch {float(m[2]):.0f}: eval_loss {float(m[1]):.4f}") for m in EVAL.finditer(blob)]
            pos = 0
            for l in raw:
                if PATTERN.search(l) and not LOSS.search(l) and not EVAL.search(l):
                    found.append((pos, l))
                pos += len(l) + 1
            lines = [text for _, text in sorted(found)]
        for line in lines[seen:]:
            print(line[:220], flush=True)
        seen = len(lines)

        if d["TrainingJobStatus"] in ("Completed", "Failed", "Stopped") or args.once:
            if d["TrainingJobStatus"] in ("Completed", "Failed", "Stopped"):
                print(f"failure: {d.get('FailureReason')}")
                print(f"billable seconds: {d.get('BillableTimeInSeconds')}")
                print(f"artifact: {d.get('ModelArtifacts', {}).get('S3ModelArtifacts')}")
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
