"""Phase 6.3: one CloudWatch dashboard for FinSight's serving path, plus alarms.

    python scripts/aws/cloudwatch_dashboard.py [--endpoint finsight-triton-v2] [--region ap-south-1]

What it shows, and why each panel is there:

  * SageMaker endpoint -- ModelLatency p50/p95 (the number an SLA is written
    against), Invocations and InvocationsPerInstance (load), 4XX/5XX (the
    load test's "server error (0)" shows up here as 5XX), GPU utilisation and
    GPU memory (is the instance the right size).
  * Bedrock -- invocations, input/output tokens and throttles per model. The
    account is hard-capped at 60 Titan requests/minute; throttles here are
    the first sign that ingestion or a burst of questions hit it.

Alarms (no notification target -- add an SNS topic when there is someone to
page): any 5XX from the endpoint in a 5-minute window, and p95 model latency
above 50 s (SageMaker cuts requests off at 60 s).

SageMaker publishes these metrics only while an endpoint exists; the panels
are empty between sessions, which is itself the cost-control check.
"""

from __future__ import annotations

import argparse
import json

import boto3

DASHBOARD = "FinSight"


def endpoint_widgets(name: str, region: str) -> list[dict]:
    dims = ["EndpointName", name, "VariantName", "primary"]
    ep = "AWS/SageMaker"
    host = "/aws/sagemaker/Endpoints"
    w = 8
    return [
        {"type": "text", "width": 24, "height": 1, "properties": {"markdown": f"## SageMaker endpoint `{name}` ({region})"}},
        {"type": "metric", "width": w, "height": 6, "properties": {
            "title": "Model latency (µs; 60,000,000 = the 60 s limit)", "region": region, "view": "timeSeries", "stat": "p50", "period": 60,
            "metrics": [
                [ep, "ModelLatency", *dims, {"label": "p50", "stat": "p50"}],
                [ep, "ModelLatency", *dims, {"label": "p95", "stat": "p95"}],
                [ep, "OverheadLatency", *dims, {"label": "overhead p95", "stat": "p95"}],
            ],
            # SageMaker reports microseconds; the axis label says ms after /1000
            "yAxis": {"left": {"label": "µs", "showUnits": False}},
            "annotations": {"horizontal": [{"label": "60 s invoke limit", "value": 60_000_000}]},
        }},
        {"type": "metric", "width": w, "height": 6, "properties": {
            "title": "Invocations / errors (per minute)", "region": region, "view": "timeSeries", "period": 60, "stat": "Sum",
            "metrics": [
                [ep, "Invocations", *dims],
                [ep, "Invocation4XXErrors", *dims, {"color": "#ff9900"}],
                [ep, "Invocation5XXErrors", *dims, {"color": "#d62728"}],
            ],
        }},
        {"type": "metric", "width": w, "height": 6, "properties": {
            "title": "GPU utilisation / memory (%)", "region": region, "view": "timeSeries", "period": 60, "stat": "Average",
            "metrics": [
                [host, "GPUUtilization", "EndpointName", name, "VariantName", "primary"],
                [host, "GPUMemoryUtilization", "EndpointName", name, "VariantName", "primary"],
                [host, "CPUUtilization", "EndpointName", name, "VariantName", "primary"],
            ],
            "yAxis": {"left": {"min": 0}},
        }},
    ]


def bedrock_widgets(region: str, models: list[str]) -> list[dict]:
    ns = "AWS/Bedrock"
    return [
        {"type": "text", "width": 24, "height": 1, "properties": {"markdown": f"## Bedrock ({region})"}},
        {"type": "metric", "width": 8, "height": 6, "properties": {
            "title": "Invocations / throttles (per minute)", "region": region, "view": "timeSeries", "period": 60, "stat": "Sum",
            "metrics": [[ns, "Invocations", "ModelId", m, {"label": m.split(".")[-1][:28]}] for m in models]
                       + [[ns, "InvocationThrottles", "ModelId", m, {"label": "throttle " + m.split(".")[-1][:20], "color": "#d62728"}] for m in models],
        }},
        {"type": "metric", "width": 8, "height": 6, "properties": {
            "title": "Tokens (per minute)", "region": region, "view": "timeSeries", "period": 60, "stat": "Sum",
            "metrics": [[ns, "InputTokenCount", "ModelId", m, {"label": "in " + m.split(".")[-1][:24]}] for m in models]
                       + [[ns, "OutputTokenCount", "ModelId", m, {"label": "out " + m.split(".")[-1][:24]}] for m in models],
        }},
        {"type": "metric", "width": 8, "height": 6, "properties": {
            "title": "Invocation latency p95 (ms)", "region": region, "view": "timeSeries", "period": 60, "stat": "p95",
            "metrics": [[ns, "InvocationLatency", "ModelId", m, {"label": m.split(".")[-1][:28]}] for m in models],
        }},
    ]


def put_alarms(cw, name: str) -> None:
    dims = [{"Name": "EndpointName", "Value": name}, {"Name": "VariantName", "Value": "primary"}]
    cw.put_metric_alarm(
        AlarmName=f"FinSight-{name}-5xx",
        AlarmDescription="Any server error from the endpoint in 5 minutes (container crash, invoke timeout).",
        Namespace="AWS/SageMaker", MetricName="Invocation5XXErrors", Dimensions=dims,
        Statistic="Sum", Period=300, EvaluationPeriods=1, Threshold=1,
        ComparisonOperator="GreaterThanOrEqualToThreshold", TreatMissingData="notBreaching",
    )
    cw.put_metric_alarm(
        AlarmName=f"FinSight-{name}-latency-p95",
        AlarmDescription="p95 model latency above 50 s: requests are about to hit the 60 s invoke limit.",
        Namespace="AWS/SageMaker", MetricName="ModelLatency", Dimensions=dims,
        ExtendedStatistic="p95", Period=300, EvaluationPeriods=2, Threshold=50_000_000,
        ComparisonOperator="GreaterThanThreshold", TreatMissingData="notBreaching",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="finsight-triton-v2")
    ap.add_argument("--region", default="ap-south-1", help="Dashboard + endpoint region")
    ap.add_argument("--bedrock-region", default="ap-south-1")
    ap.add_argument("--models", default="amazon.titan-embed-text-v2:0,moonshotai.kimi-k2.5")
    args = ap.parse_args()

    widgets = endpoint_widgets(args.endpoint, args.region) + bedrock_widgets(args.bedrock_region, args.models.split(","))
    # CloudWatch lays widgets out on a 24-column grid by x/y. Headings take a
    # full row; metric panels fill rows of three.
    x = y = 0
    for wd in widgets:
        if wd["type"] == "text" or x + wd["width"] > 24:
            if x:
                y += 6
            x = 0
        wd.update(x=x, y=y)
        if wd["type"] == "text":
            y += wd["height"]
        else:
            x += wd["width"]

    cw = boto3.client("cloudwatch", region_name=args.region)
    cw.put_dashboard(DashboardName=DASHBOARD, DashboardBody=json.dumps({"widgets": widgets}))
    put_alarms(cw, args.endpoint)
    print(f"dashboard: https://{args.region}.console.aws.amazon.com/cloudwatch/home?region={args.region}#dashboards:name={DASHBOARD}")
    print(f"alarms: FinSight-{args.endpoint}-5xx, FinSight-{args.endpoint}-latency-p95")


if __name__ == "__main__":
    main()
