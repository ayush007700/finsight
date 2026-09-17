"""Price one model call in dollars.

Two pricing models exist in this system and they must not be confused:

* **Per token** -- API models (Claude, Kimi on Bedrock, Titan embeddings).
  Cost is exact: tokens times the list price.
* **Per second of GPU** -- the self-hosted writer on a SageMaker endpoint.
  The instance bills by the hour whether it is busy or idle, so a query's
  cost is the slice of that hour it occupied: hourly price x latency. That
  is the single-user cost; with four concurrent users (see the load test)
  each query's share is roughly a quarter of it. Reported as the honest
  upper bound.
"""

from __future__ import annotations

from finsight.config import get_settings

# $ per million tokens (input, output). First-party list prices; Bedrock
# charges similar figures through AWS Marketplace. Unknown models fall back
# to Sonnet 5 rates so a new model shows a plausible cost, not zero.
TOKEN_PRICES: dict[str, tuple[float, float]] = {
    "sonnet-5": (2.0, 10.0),
    "sonnet-4-6": (3.0, 15.0),
    "sonnet-4-5": (3.0, 15.0),
    "opus-4-6": (5.0, 25.0),
    "opus-5": (5.0, 25.0),
    "haiku-4-5": (1.0, 5.0),
    # Amazon Nova, Bedrock list prices.
    "nova-premier": (2.5, 12.5),
    "nova-2-lite": (0.33, 2.75),
    "nova-pro": (0.8, 3.2),
    "nova-lite": (0.06, 0.24),
    # Open-weight on Bedrock.
    "kimi-k2.5": (0.6, 2.5),
    "deepseek.v3.2": (0.6, 1.7),
    # Embeddings (input only).
    "titan-embed-text-v2": (0.02, 0.0),
    # OpenAI, used only as the independent judge.
    "gpt-4o": (2.5, 10.0),
}

# SageMaker real-time on-demand, $ per instance-hour. ap-south-1 rates;
# us-east-1 is ~10% lower. Override with FINSIGHT_SAGEMAKER_HOURLY_USD.
INSTANCE_PRICES: dict[str, float] = {
    "ml.g5.2xlarge": 1.70,
    "ml.g5.4xlarge": 2.28,
    "ml.g6.2xlarge": 1.37,
    "ml.g6e.2xlarge": 2.92,
    "ml.g6e.4xlarge": 4.16,
}
DEFAULT_INSTANCE = "ml.g5.2xlarge"


def token_price(model: str) -> tuple[float, float]:
    for key, rates in TOKEN_PRICES.items():
        if key in model:
            return rates
    return TOKEN_PRICES["sonnet-5"]


def hourly_price() -> float:
    settings = get_settings()
    if settings.sagemaker_hourly_usd:
        return settings.sagemaker_hourly_usd
    return INSTANCE_PRICES.get(settings.sagemaker_instance_type, INSTANCE_PRICES[DEFAULT_INSTANCE])


def call_cost(provider: str, model: str, input_tokens: int, output_tokens: int, latency_ms: int) -> float:
    if provider == "sagemaker":
        return hourly_price() * latency_ms / 3_600_000
    in_rate, out_rate = token_price(model)
    return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000
