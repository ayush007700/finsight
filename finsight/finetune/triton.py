"""Triton Inference Server with the vLLM backend on SageMaker (Phase 5.3).

Triton is not a model server for LLMs the way TGI or vLLM are; it is a
generic inference server that runs *backends* (vLLM, TensorRT, ONNX, Python,
...) under one request contract, one metrics endpoint and one model
repository layout. Platform teams standardise on it so every model -- LLM
or not -- deploys and is monitored the same way.

Model repository layout this module writes to S3:

    triton/<version>/
      finsight/
        config.pbtxt        backend "vllm", inputs/outputs, instance group
        1/
          model.json        vLLM engine args (weights path, dtype, max_model_len ...)
          weights/          the merged checkpoint (synced server-side inside S3)

SageMaker's Triton container unpacks the prefix to /opt/ml/model and starts
`tritonserver --model-repository=/opt/ml/model`; the request contract is
KServe v2 JSON on /invocations.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import boto3

from finsight.config import get_settings
from finsight.finetune.sagemaker_job import bucket_name

MODEL_NAME = "finsight"

# Our BYOC image: NVIDIA's Triton + vLLM backend plus a SageMaker `serve`
# entrypoint (docker/triton-vllm/). Built in CodeBuild, pushed to ECR.
# AWS's own sagemaker-tritonserver image has no vLLM backend, and its 25.09
# build needs a newer NVIDIA driver than SageMaker hosts run.
IMAGE_REPO = "finsight-triton-vllm"
IMAGE_TAG = "25.04"
# Pin the instance type. The pool once landed on a host with NVIDIA driver
# 470, on which CUDA 12.8 cannot load at all (vllm/_C.abi3.so: undefined
# symbol cuTensorMapEncodeTiled). g5.2xlarge hosts have run driver 535+.
INSTANCE_TYPE = "ml.g5.2xlarge"

# vLLM engine args. Written to model.json; the vllm backend passes them to
# AsyncEngineArgs verbatim. Same budget as the TGI endpoint so evals compare.
ENGINE_ARGS = {
    "model": f"/opt/ml/model/{MODEL_NAME}/1/weights",
    "tokenizer": f"/opt/ml/model/{MODEL_NAME}/1/weights",
    "dtype": "bfloat16",
    "max_model_len": 10240,
    "gpu_memory_utilization": 0.90,
    "enable_prefix_caching": True,
    "max_num_seqs": 16,
    "disable_log_requests": True,
    # Grammar engine for guided decoding. The default (outlines) took 76 s to
    # compile ANSWER_SCHEMA and 13 s per warm answer vs 3.7 s unconstrained;
    # xgrammar compiles in milliseconds and adds ~nothing per token.
    "guided_decoding_backend": "xgrammar",
}

# The vLLM backend auto-completes its own inputs/outputs and REQUIRES the
# decoupled transaction policy (it streams internally; with stream=false it
# emits exactly one response, which Triton's HTTP/SageMaker handler accepts).
# Setting decoupled: false in config.pbtxt makes the backend refuse to load.
CONFIG_PBTXT = f'''name: "{MODEL_NAME}"
backend: "vllm"
instance_group [ {{ count: 1, kind: KIND_MODEL }} ]
'''


def build_repository(model_s3: str, version: str) -> str:
    """Write config.pbtxt + model.json and sync the weights into the model
    repository prefix. Returns the repository's S3 URI."""
    settings = get_settings()
    s3 = boto3.client("s3", region_name=settings.aws_region)
    bucket = bucket_name()
    root = f"triton/{version}/{MODEL_NAME}"
    s3.put_object(Bucket=bucket, Key=f"{root}/config.pbtxt", Body=CONFIG_PBTXT.encode())
    s3.put_object(Bucket=bucket, Key=f"{root}/1/model.json", Body=json.dumps(ENGINE_ARGS, indent=2).encode())
    # The BLS front (docker/triton-vllm/finsight_sync): a non-decoupled
    # python model that drains the vLLM model's stream into one response,
    # because Triton's SageMaker handler refuses decoupled models.
    sync_dir = Path(__file__).resolve().parents[2] / "docker" / "triton-vllm" / "finsight_sync"
    for rel in ("config.pbtxt", "1/model.py"):
        s3.put_object(Bucket=bucket, Key=f"triton/{version}/finsight_sync/{rel}", Body=(sync_dir / rel).read_bytes())
    # Server-side copy of the 15 GB checkpoint; nothing comes through the laptop.
    subprocess.run(
        ["aws", "s3", "sync", model_s3.rstrip("/") + "/", f"s3://{bucket}/{root}/1/weights/", "--quiet",
         "--region", settings.aws_region],
        check=True,
    )
    return f"s3://{bucket}/triton/{version}/"


def image(region: str) -> str:
    account = boto3.client("sts").get_caller_identity()["Account"]
    return f"{account}.dkr.ecr.{region}.amazonaws.com/{IMAGE_REPO}:{IMAGE_TAG}"


def container(repo_s3: str, region: str) -> dict:
    return {
        "Image": image(region),
        "Environment": {
            "SAGEMAKER_TRITON_DEFAULT_MODEL_NAME": f"{MODEL_NAME}_sync",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        },
        "ModelDataSource": {
            "S3DataSource": {"S3Uri": repo_s3, "S3DataType": "S3Prefix", "CompressionType": "None"}
        },
    }
