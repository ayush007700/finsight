"""SageMaker real-time endpoints for the Llama writer -- untuned baseline and,
later, base + LoRA adapter.

Three SageMaker objects make an endpoint, created in this order and deleted
in reverse:

    Model            container image + environment (+ model data in S3)
    EndpointConfig   which Model, on what instance, how many
    Endpoint         the running instance behind an HTTPS name

Only the Endpoint bills. The other two are free metadata, but a stale
EndpointConfig hides which one is live, so `delete()` removes all three.

The container is Hugging Face TGI (text-generation-inference). With
MESSAGES_API_ENABLED it speaks the OpenAI chat-completions shape, and
`response_format` gives grammar-constrained JSON -- the same guarantee
structured outputs give on Claude, which keeps the eval comparison honest.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import boto3

from finsight.config import get_settings
from finsight.finetune.sagemaker_job import role_arn

TGI_VERSION = "3.0.1"          # newest huggingface-llm DLC mapped for ap-south-1 (2026-09-13)
BASE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"

# Prompt budget: 6 chunks of ~1k tokens + system prompt + question ~= 8k.
# bf16 8B weights take ~16 GB of the A10G's 24 GB; the rest is KV cache,
# and 10k total tokens fits with room to spare.
MAX_INPUT_TOKENS = 9216
MAX_TOTAL_TOKENS = 10240


@dataclass
class EndpointStatus:
    name: str
    status: str
    instance: str | None = None
    failure: str | None = None


def _sm():
    return boto3.client("sagemaker", region_name=get_settings().aws_region)


def _image() -> str:
    from sagemaker.core import image_uris

    return image_uris.retrieve("huggingface-llm", get_settings().aws_region, version=TGI_VERSION)


def deploy(
    name: str,
    model_id: str = BASE_MODEL,
    adapter_s3: str | None = None,
    instance_type: str = "ml.g5.2xlarge",
    wait: bool = True,
) -> EndpointStatus:
    """Create Model + EndpointConfig + Endpoint. Idempotent on the name: an
    existing endpoint is returned as is."""
    settings = get_settings()
    if not settings.hf_token:
        raise ValueError("HF_TOKEN is required to pull the gated Llama weights.")
    sm = _sm()

    existing = status(name)
    if existing.status not in ("Missing", "Failed"):
        return existing

    env = {
        "HF_MODEL_ID": model_id,
        "HF_TOKEN": settings.hf_token,
        "HUGGING_FACE_HUB_TOKEN": settings.hf_token,
        "SM_NUM_GPUS": "1",
        "DTYPE": "bfloat16",
        "MAX_INPUT_TOKENS": str(MAX_INPUT_TOKENS),
        "MAX_TOTAL_TOKENS": str(MAX_TOTAL_TOKENS),
        "MAX_BATCH_PREFILL_TOKENS": str(MAX_INPUT_TOKENS),
        "MESSAGES_API_ENABLED": "true",
    }
    container: dict = {"Image": _image(), "Environment": env}
    if adapter_s3:
        # Adapter files land uncompressed under /opt/ml/model; TGI loads them
        # as a named LoRA and requests select it with "model": "finsight".
        container["ModelDataSource"] = {
            "S3DataSource": {
                "S3Uri": adapter_s3.rstrip("/") + "/",
                "S3DataType": "S3Prefix",
                "CompressionType": "None",
            }
        }
        env["LORA_ADAPTERS"] = "finsight=/opt/ml/model"

    sm.create_model(ModelName=name, ExecutionRoleArn=role_arn(), PrimaryContainer=container)
    sm.create_endpoint_config(
        EndpointConfigName=name,
        ProductionVariants=[{
            "VariantName": "primary",
            "ModelName": name,
            "InstanceType": instance_type,
            "InitialInstanceCount": 1,
            # 16 GB of weights from the Hub, then model load: the default
            # 10-minute health-check window is too tight.
            "ContainerStartupHealthCheckTimeoutInSeconds": 1500,
            "ModelDataDownloadTimeoutInSeconds": 1500,
        }],
    )
    sm.create_endpoint(EndpointName=name, EndpointConfigName=name)
    if not wait:
        return status(name)
    return wait_until_ready(name)


def wait_until_ready(name: str, poll_s: int = 30, timeout_s: int = 1800) -> EndpointStatus:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        s = status(name)
        if s.status in ("InService", "Failed", "Missing"):
            return s
        time.sleep(poll_s)
    return status(name)


def status(name: str) -> EndpointStatus:
    sm = _sm()
    try:
        d = sm.describe_endpoint(EndpointName=name)
    except sm.exceptions.ClientError as exc:
        if "Could not find" in str(exc) or "ValidationException" in str(exc):
            return EndpointStatus(name=name, status="Missing")
        raise
    instance = None
    try:
        cfg = sm.describe_endpoint_config(EndpointConfigName=d["EndpointConfigName"])
        instance = cfg["ProductionVariants"][0]["InstanceType"]
    except sm.exceptions.ClientError:
        pass
    return EndpointStatus(
        name=name, status=d["EndpointStatus"], instance=instance, failure=d.get("FailureReason")
    )


def delete(name: str) -> list[str]:
    """Remove endpoint, config and model. Returns what was actually deleted."""
    sm = _sm()
    gone = []
    for kind, call in (
        ("endpoint", lambda: sm.delete_endpoint(EndpointName=name)),
        ("endpoint-config", lambda: sm.delete_endpoint_config(EndpointConfigName=name)),
        ("model", lambda: sm.delete_model(ModelName=name)),
    ):
        try:
            call()
            gone.append(kind)
        except sm.exceptions.ClientError as exc:
            if "Could not find" not in str(exc) and "ValidationException" not in str(exc):
                raise
    return gone
