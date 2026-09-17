"""SageMaker side of Phase 2: get the SFT set to S3, launch the QLoRA job,
and keep an eye on what is billing.

Layout in S3 (one bucket, versioned by prefix -- a training run that cannot
name its data is not reproducible):

    s3://<bucket>/datasets/sft/<version>/train.jsonl
    s3://<bucket>/datasets/sft/<version>/valid.jsonl
    s3://<bucket>/jobs/<job-name>/output/model.tar.gz   the adapter
    s3://<bucket>/jobs/<job-name>/checkpoints/          resume after interruption

Region and account come from settings; the role must exist first
(scripts/aws/create_sagemaker_role.sh).
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import boto3

from finsight.config import PROJECT_ROOT, get_settings

SOURCE_DIR = PROJECT_ROOT / "finsight" / "finetune" / "sagemaker"

# The PyTorch DLC. transformers/peft/trl are pip-installed from
# finsight/finetune/sagemaker/requirements.txt at job start, so the container
# only has to supply torch + CUDA. 2.7/py312 was confirmed available in
# ap-south-1 via image_uris.retrieve on 2026-09-13; verify before changing:
# https://github.com/aws/deep-learning-containers/blob/master/available_images.md
FRAMEWORK_VERSION = "2.7"
PY_VERSION = "py312"

# SageMaker Python SDK v3 (sagemaker>=3). The v2 `PyTorch` estimator is gone;
# ModelTrainer + config objects replace it.


def _account() -> str:
    return boto3.client("sts").get_caller_identity()["Account"]


def bucket_name() -> str:
    return f"finsight-ml-{_account()}"


def role_arn() -> str:
    return f"arn:aws:iam::{_account()}:role/FinSightSageMakerRole"


# --- dataset --------------------------------------------------------------


@dataclass
class SplitStats:
    train: int
    valid: int
    s3_prefix: str


def split_and_upload(
    path: Path,
    version: str,
    valid_fraction: float = 0.1,
    seed: int = 7,
) -> SplitStats:
    """Shuffle, hold out a validation slice, upload both under one version.

    The split is by example, not by ticker or filing, which slightly flatters
    validation loss (the model may have seen a neighbouring chunk of the same
    filing). The eval harness, not validation loss, is the real test; this
    split exists to catch overfitting during the run.
    """
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(seed).shuffle(rows)
    n_valid = max(1, int(len(rows) * valid_fraction))
    valid, train = rows[:n_valid], rows[n_valid:]

    out_dir = path.parent / version
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, subset in (("train", train), ("valid", valid)):
        (out_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in subset), encoding="utf-8"
        )

    settings = get_settings()
    s3 = boto3.client("s3", region_name=settings.aws_region)
    prefix = f"datasets/sft/{version}"
    for name in ("train", "valid"):
        s3.upload_file(str(out_dir / f"{name}.jsonl"), bucket_name(), f"{prefix}/{name}.jsonl")
    return SplitStats(train=len(train), valid=len(valid), s3_prefix=f"s3://{bucket_name()}/{prefix}")


# --- training -------------------------------------------------------------


def _linux_newlines_trainer():
    """SageMaker SDK v3 writes its container entry script (sm_train.sh) with
    open(path, "w"), which on Windows produces CRLF line endings; bash in the
    Linux container then fails on line 1 with "$'\r': command not found".
    Rewrite the file with LF after the SDK generates it."""
    from sagemaker.train import ModelTrainer
    from sagemaker.train.constants import TRAIN_SCRIPT

    class LinuxNewlinesTrainer(ModelTrainer):
        def _prepare_train_script(self, tmp_dir, *args, **kwargs):
            super()._prepare_train_script(tmp_dir, *args, **kwargs)
            script = Path(tmp_dir.name) / TRAIN_SCRIPT
            script.write_bytes(script.read_bytes().replace(bytes([13, 10]), bytes([10])))  # CRLF -> LF

    return LinuxNewlinesTrainer


def launch(
    version: str,
    instance_type: str = "ml.g5.2xlarge",
    epochs: float = 3,
    max_length: int = 8192,
    spot: bool = False,
    max_run_s: int = 8 * 3600,   # measured: 927 ex x 3 epochs = 4.3 h on g5.2xlarge; a 4 h cap killed run 1 at 92%
    hf_token: str = "",
    wait: bool = False,
) -> str:
    """Start the QLoRA job and return its name.

    `spot` defaults off because the spot-training quota for g5 is 0 in this
    account's region; on-demand for a two-hour job is a few dollars. Flip it
    once the quota exists -- checkpoints already go to S3 so a resume works.
    """
    from sagemaker.core import image_uris
    from sagemaker.core.helper.session_helper import Session
    from sagemaker.train.configs import (
        CheckpointConfig,
        Compute,
        InputData,
        OutputDataConfig,
        SourceCode,
        StoppingCondition,
    )

    if not hf_token:
        raise ValueError(
            "Llama is a gated model: accept the license at "
            "huggingface.co/meta-llama/Llama-3.1-8B-Instruct and pass a read token "
            "(HF_TOKEN in .env)."
        )

    settings = get_settings()
    region = settings.aws_region
    session = Session(boto_session=boto3.Session(region_name=region))
    bucket = bucket_name()
    job_name = f"finsight-qlora-{version}-{time.strftime('%Y%m%d-%H%M%S')}"

    image = image_uris.retrieve(
        "pytorch", region, version=FRAMEWORK_VERSION, py_version=PY_VERSION,
        image_scope="training", instance_type=instance_type,
    )
    _LinuxNewlinesTrainer = _linux_newlines_trainer()

    trainer = _LinuxNewlinesTrainer(
        sagemaker_session=session,
        role=role_arn(),
        base_job_name=job_name,
        training_image=image,
        source_code=SourceCode(
            source_dir=str(SOURCE_DIR),
            requirements="requirements.txt",
            entry_script="train.py",
        ),
        compute=Compute(
            instance_type=instance_type,
            instance_count=1,
            volume_size_in_gb=100,
            enable_managed_spot_training=spot or None,
        ),
        stopping_condition=StoppingCondition(
            max_runtime_in_seconds=max_run_s,
            **({"max_wait_time_in_seconds": max_run_s + 3600} if spot else {}),
        ),
        output_data_config=OutputDataConfig(s3_output_path=f"s3://{bucket}/jobs"),
        checkpoint_config=CheckpointConfig(
            s3_uri=f"s3://{bucket}/jobs/{job_name}/checkpoints",
            local_path="/opt/ml/checkpoints",
        ),
        hyperparameters={"epochs": epochs, "max_length": max_length},
        environment={
            "HF_TOKEN": hf_token,
            # Model cache on the instance's NVMe, not the root volume.
            "HF_HOME": "/opt/ml/input/hf_cache",
            "TOKENIZERS_PARALLELISM": "false",
        },
    )
    prefix = f"s3://{bucket}/datasets/sft/{version}"
    trainer.train(
        input_data_config=[
            InputData(channel_name="train", data_source=f"{prefix}/train.jsonl"),
            InputData(channel_name="valid", data_source=f"{prefix}/valid.jsonl"),
        ],
        wait=wait,
        logs=wait,
    )
    return trainer._latest_training_job.training_job_name


def launch_merge(
    adapter_s3: str,
    out_version: str,
    instance_type: str = "ml.m5.4xlarge",   # 16 vCPU / 64 GB RAM: bf16 8B (16 GB) + headroom
    hf_token: str = "",
    wait: bool = False,
) -> str:
    """Merge adapter into base on a CPU instance; merged checkpoint lands
    uncompressed at s3://<bucket>/models/<out_version>/ so vLLM can load it
    straight from the prefix (no 16 GB tar to unpack)."""
    from sagemaker.core import image_uris
    from sagemaker.core.helper.session_helper import Session
    from sagemaker.train.configs import Compute, InputData, OutputDataConfig, SourceCode, StoppingCondition

    if not hf_token:
        raise ValueError("HF_TOKEN is required to pull the gated Llama weights.")
    settings = get_settings()
    region = settings.aws_region
    bucket = bucket_name()
    job_name = f"finsight-merge-{out_version}-{time.strftime('%Y%m%d-%H%M%S')}"
    image = image_uris.retrieve(
        "pytorch", region, version=FRAMEWORK_VERSION, py_version=PY_VERSION,
        image_scope="training", instance_type=instance_type,
    )
    Trainer = _linux_newlines_trainer()
    trainer = Trainer(
        sagemaker_session=Session(boto_session=boto3.Session(region_name=region)),
        role=role_arn(),
        base_job_name=job_name,
        training_image=image,
        source_code=SourceCode(source_dir=str(SOURCE_DIR), requirements="requirements.txt", entry_script="merge.py"),
        compute=Compute(instance_type=instance_type, instance_count=1, volume_size_in_gb=100),
        stopping_condition=StoppingCondition(max_runtime_in_seconds=2 * 3600),
        output_data_config=OutputDataConfig(
            s3_output_path=f"s3://{bucket}/models/{out_version}", compression_type="NONE"
        ),
        environment={"HF_TOKEN": hf_token, "HF_HOME": "/opt/ml/input/hf_cache"},
    )
    trainer.train(
        input_data_config=[InputData(channel_name="adapter", data_source=adapter_s3.rstrip("/") + "/")],
        wait=wait, logs=wait,
    )
    return trainer._latest_training_job.training_job_name


def describe_job(job_name: str) -> dict:
    settings = get_settings()
    sm = boto3.client("sagemaker", region_name=settings.aws_region)
    d = sm.describe_training_job(TrainingJobName=job_name)
    return {
        "status": d["TrainingJobStatus"],
        "secondary": d.get("SecondaryStatus"),
        "billable_seconds": d.get("BillableTimeInSeconds"),
        "instance": d["ResourceConfig"]["InstanceType"],
        "artifact": d.get("ModelArtifacts", {}).get("S3ModelArtifacts"),
        "failure": d.get("FailureReason"),
    }


# --- what is billing ------------------------------------------------------


def live_resources() -> dict[str, list[str]]:
    """Endpoints and in-progress jobs -- the two things that cost money after
    you stop looking. Run after every session."""
    settings = get_settings()
    regions = {settings.aws_region, settings.sagemaker_region or settings.aws_region}
    endpoints, jobs = [], []
    for r in sorted(regions):
        sm = boto3.client("sagemaker", region_name=r)
        endpoints += [
            f"{e['EndpointName']} ({e['EndpointStatus']}, {r})"
            for e in sm.list_endpoints()["Endpoints"]
        ]
        jobs += [
            f"{j['TrainingJobName']} ({j['TrainingJobStatus']}, {r})"
            for j in sm.list_training_jobs(StatusEquals="InProgress")["TrainingJobSummaries"]
        ]
    return {"endpoints": endpoints, "training_jobs": jobs}
