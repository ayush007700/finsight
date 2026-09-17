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
LMI_VERSION = "0.33.0"         # djl-inference LMI v15 -- vLLM engine (Phase 5.2)
BASE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
ADAPTER_NAME = "finsight"      # TGI: requests select the LoRA with "model": "finsight"
SERVED_MODEL_NAME = "finsight" # vLLM: the name the merged model is served under

# Prompt budget: 6 chunks of ~1k tokens + system prompt + question ~= 8k.
# bf16 8B weights take ~16 GB of the A10G's 24 GB; the rest is KV cache,
# and 10k total tokens fits with room to spare.
MAX_INPUT_TOKENS = 9216
MAX_TOTAL_TOKENS = 10240

# Single-GPU types with >= 24 GB, best-value first. Passed as an instance
# pool so SageMaker takes the first one with free capacity -- on 2026-09-15
# ap-south-1 had no g5.2xlarge or g6e.2xlarge and us-east-1 ran out of
# g5.2xlarge between two attempts an hour apart.
INSTANCE_POOL = [
    "ml.g5.2xlarge",   # A10G 24 GB
    "ml.g6e.2xlarge",  # L40S 48 GB
    "ml.g6.2xlarge",   # L4 24 GB
    "ml.g5.4xlarge",   # A10G 24 GB, more CPU
    "ml.g6e.4xlarge",  # L40S 48 GB, more CPU
]                      # SageMaker allows at most 5 pool entries


@dataclass
class EndpointStatus:
    name: str
    status: str
    instance: str | None = None
    failure: str | None = None


def region() -> str:
    s = get_settings()
    return s.sagemaker_region or s.aws_region


def _sm():
    return boto3.client("sagemaker", region_name=region())


def _image(engine: str = "tgi") -> str:
    from sagemaker.core import image_uris

    if engine == "vllm":
        return image_uris.retrieve("djl-lmi", region(), version=LMI_VERSION)
    return image_uris.retrieve("huggingface-llm", region(), version=TGI_VERSION)


def deploy(
    name: str,
    model_id: str = BASE_MODEL,
    adapter_s3: str | None = None,
    instance_type: str = "",
    wait: bool = True,
    engine: str = "tgi",
    model_s3: str | None = None,
) -> EndpointStatus:
    """Create Model + EndpointConfig + Endpoint. Idempotent on the name: an
    existing endpoint is returned as is.

    engine="tgi": Hugging Face weights from the Hub (+ optional LoRA adapter).
    engine="vllm": a merged checkpoint at `model_s3`, served by vLLM inside
    the LMI container -- continuous batching, paged KV cache, prefix caching.
    """
    settings = get_settings()
    sm = _sm()

    existing = status(name)
    if existing.status not in ("Missing", "Failed"):
        return existing

    if engine == "triton":
        # model_s3 is the model *repository* prefix built by triton.build_repository.
        from finsight.finetune import triton

        if not model_s3:
            raise ValueError("engine='triton' needs model_s3 (the Triton model repository prefix).")
        return _create(sm, name, triton.container(model_s3, region()), instance_type, wait)

    if engine == "vllm":
        if not model_s3:
            raise ValueError("engine='vllm' needs model_s3 (the merged checkpoint prefix).")
        env = {
            # LMI reads the model from where SageMaker unpacks ModelDataSource.
            "HF_MODEL_ID": "/opt/ml/model",
            # Non-async rolling batch. LMI 0.33's async mode (OpenAI schema)
            # crashed its Java side with a NullPointerException on the first
            # reply; this mode takes {"inputs", "parameters"} with the chat
            # template applied client-side and guided_json for the schema.
            "OPTION_ROLLING_BATCH": "vllm",
            "OPTION_DTYPE": "bf16",
            "OPTION_MAX_MODEL_LEN": str(MAX_TOTAL_TOKENS),
            "OPTION_GPU_MEMORY_UTILIZATION": "0.92",
            "OPTION_ENABLE_PREFIX_CACHING": "true",
            "OPTION_MAX_ROLLING_BATCH_SIZE": "16",
            "TENSOR_PARALLEL_DEGREE": "1",
        }
        container: dict = {
            "Image": _image("vllm"),
            "Environment": env,
            "ModelDataSource": {
                "S3DataSource": {
                    "S3Uri": model_s3.rstrip("/") + "/",
                    "S3DataType": "S3Prefix",
                    "CompressionType": "None",
                }
            },
        }
        return _create(sm, name, container, instance_type, wait)

    if model_s3 and not adapter_s3:
        # TGI on a merged checkpoint: weights from S3, nothing from the Hub,
        # no adapter -> prefix caching stays on.
        env = {
            "HF_MODEL_ID": "/opt/ml/model",
            "SM_NUM_GPUS": "1",
            "DTYPE": "bfloat16",
            "MAX_INPUT_TOKENS": str(MAX_INPUT_TOKENS),
            "MAX_TOTAL_TOKENS": str(MAX_TOTAL_TOKENS),
            "MAX_BATCH_PREFILL_TOKENS": str(MAX_INPUT_TOKENS),
            "MESSAGES_API_ENABLED": "true",
        }
        container = {
            "Image": _image("tgi"),
            "Environment": env,
            "ModelDataSource": {
                "S3DataSource": {
                    "S3Uri": model_s3.rstrip("/") + "/",
                    "S3DataType": "S3Prefix",
                    "CompressionType": "None",
                }
            },
        }
        return _create(sm, name, container, instance_type, wait)

    if not settings.hf_token:
        raise ValueError("HF_TOKEN is required to pull the gated Llama weights.")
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
        env["LORA_ADAPTERS"] = f"{ADAPTER_NAME}=/opt/ml/model"
    return _create(sm, name, container, instance_type, wait)


GPU_AMI = "al2023-ami-sagemaker-inference-gpu-4-1"  # driver 580 / CUDA 13.0


def _create(sm, name: str, container: dict, instance_type: str, wait: bool) -> EndpointStatus:
    sm.create_model(ModelName=name, ExecutionRoleArn=role_arn(), PrimaryContainer=container)
    variant: dict = {
        "VariantName": "primary",
        "ModelName": name,
        "InitialInstanceCount": 1,
        # 16 GB of weights from the Hub, then model load: the default
        # 10-minute health-check window is too tight.
        "ContainerStartupHealthCheckTimeoutInSeconds": 1500,
        "ModelDataDownloadTimeoutInSeconds": 1500,
        # SageMaker's default GPU host image ships NVIDIA driver 470, which
        # CUDA 12.8+ containers (Triton 25.04) cannot run on -- the 470 branch
        # is end-of-life and no cuda-compat package supports it. Pin the AMI
        # with driver 580 instead. (The TGI DLC tolerates 470 via cuda-compat.)
        "InferenceAmiVersion": GPU_AMI,
        # On InsufficientInstanceCapacity, keep retrying (and fall through the
        # pool) for up to an hour instead of failing the endpoint at once.
        "VariantInstanceProvisionTimeoutInSeconds": 3600,
    }
    if instance_type:
        variant["InstanceType"] = instance_type
    else:
        variant["InstancePools"] = [
            {"InstanceType": t, "Priority": i + 1} for i, t in enumerate(INSTANCE_POOL)
        ]
    sm.create_endpoint_config(EndpointConfigName=name, ProductionVariants=[variant])
    sm.create_endpoint(EndpointName=name, EndpointConfigName=name)
    if not wait:
        return status(name)
    return wait_until_ready(name)


def wait_until_ready(name: str, poll_s: int = 30, timeout_s: int = 2400) -> EndpointStatus:
    deadline = time.time() + timeout_s
    while True:
        s = status(name)
        if s.status in ("InService", "Failed", "Missing") or time.time() >= deadline:
            return s
        time.sleep(poll_s)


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
        # With an instance pool the config has no single type; the live
        # endpoint reports what it actually got.
        pv = d.get("ProductionVariants") or [{}]
        instance = (pv[0].get("CurrentInstanceType")
                    or (pv[0].get("VariantStatus") or [{}])[0].get("InstanceType"))
        if not instance:
            cfg = sm.describe_endpoint_config(EndpointConfigName=d["EndpointConfigName"])
            v = cfg["ProductionVariants"][0]
            instance = v.get("InstanceType") or "pool:" + "/".join(p["InstanceType"] for p in v.get("InstancePools", []))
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
            msg = str(exc)
            if "Cannot update in-progress endpoint" in msg:
                raise RuntimeError(
                    f"{name} is still Creating; SageMaker cannot delete it until it reaches "
                    "InService or Failed. Re-run endpoint-down in a few minutes."
                ) from exc
            if "Could not find" not in msg and "ValidationException" not in msg:
                raise
    return gone
