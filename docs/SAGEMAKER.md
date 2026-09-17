# Fine-tuning Llama on SageMaker — a working guide for FinSight

What SageMaker is, which parts of it we need, how a gated Llama model gets into
your account, and what the QLoRA run actually looks like. Written for Phase 2:
replacing the writer node with a fine-tuned Llama-3.1-8B.

> Prices and container image URIs below change. Treat every figure as
> "verify before you spend" — the AWS pricing pages and the deep-learning
> container registry are the authorities, not this file.

---

## 1. What SageMaker actually is

SageMaker is not one product. It is a bundle of services that share an IAM
role, an S3 bucket, and a set of prebuilt Docker images. For this project only
four of them matter:

| Service | What it does | Do we need it? |
|---|---|---|
| **Training Jobs** | Runs a container on a GPU instance you don't manage, reads data from S3, writes model artifacts back to S3, then **shuts the instance down** | **Yes** — this is the fine-tune |
| **Real-time Endpoints** | Keeps a container running behind an HTTPS URL for inference | **Yes**, briefly — to evaluate the tuned model |
| **JumpStart** | A catalogue of pretrained models (including Llama) with prebuilt fine-tuning recipes | **Optional** — the easiest way to get Llama weights |
| **Studio** | The browser IDE (notebooks, job monitoring) | Optional — everything here works from the CLI/SDK |

Things you can ignore for Phase 2: Pipelines, Feature Store, Clarify, Model
Monitor, Ground Truth, Canvas, Autopilot.

**The one cost rule that matters:** a *Training Job* stops billing the moment
it finishes. An *Endpoint* bills per hour until you delete it, whether or not
anyone calls it. Nearly every surprise SageMaker bill is a forgotten endpoint.

---

## 2. Prerequisites

### GPU quota — the blocker

Every SageMaker GPU training quota defaults to **0** for all AWS accounts,
and quotas are **per region**. This project runs SageMaker in **ap-south-1
(Mumbai)**, the same region as Bedrock (`FINSIGHT_AWS_REGION`).

Status on this account (613926938793), checked 2026-09-12:

| Region | `ml.g5.2xlarge` training | `ml.g5.2xlarge` endpoint |
|---|---|---|
| ap-south-1 | 1 (approved 2026-09-12) | 2 (approved) |
| us-east-1 | 1 (approved) | 2 (approved) |

us-east-1 is the fallback if the Mumbai case stalls: everything below works
there unchanged apart from the region flag and the bucket.

Request it before anything else:

```
Service Quotas → AWS services → Amazon SageMaker
→ "ml.g5.2xlarge for training job usage"  (quota code L-2D6DEB3C)
→ Request increase → 1
```

Request the *endpoint* quota too, or you'll be blocked again at evaluation
time: `ml.g5.2xlarge for endpoint usage`. Approval typically takes hours to a
few days.

### IAM role

Training jobs assume a role, not your user. It needs:

- `AmazonSageMakerFullAccess` (or a tighter policy)
- S3 read/write on the bucket you use
- `sts:AssumeRole` trust for `sagemaker.amazonaws.com`

```bash
aws iam create-role --role-name FinSightSageMakerRole \
  --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"sagemaker.amazonaws.com"},"Action":"sts:AssumeRole"}]}'

aws iam attach-role-policy --role-name FinSightSageMakerRole \
  --policy-arn arn:aws:iam::aws:policy/AmazonSageMakerFullAccess
```

### Llama access

Llama is a **gated** model. You must accept Meta's license before you can
download the weights, whichever route you take:

- **Via JumpStart** — accept the EULA in the JumpStart model card. Weights stay
  inside AWS; no Hugging Face account needed.
- **Via Hugging Face** — request access on the model page
  (`meta-llama/Llama-3.1-8B-Instruct`), wait for approval, then pass an
  `HF_TOKEN` to the training job as an environment variable or Secrets Manager
  reference.

JumpStart is the lower-friction path and keeps everything in-account.

---

## 3. Storage layout

One bucket, four prefixes. Everything a training job reads or writes goes
through S3 — the instance itself is ephemeral.

```
s3://finsight-ml-613926938793/
  datasets/sft/v1/train.jsonl        # what `finsight dataset` produces
  datasets/sft/v1/valid.jsonl        # held-out split, never trained on
  models/base/                       # base weights, if not using JumpStart
  jobs/<job-name>/output/model.tar.gz   # LoRA adapter, written by SageMaker
  jobs/<job-name>/checkpoints/          # for spot-interruption resume
```

```bash
aws s3 mb s3://finsight-ml-613926938793 --region ap-south-1
aws s3 cp data/sft/train.jsonl s3://finsight-ml-613926938793/datasets/sft/v1/
```

Keep the dataset **versioned by prefix** (`v1`, `v2`). When you regenerate the
set at a different `top_k`, it is a different dataset, and a training run that
can't name its data is not reproducible.

---

## 4. The training toolchain

You do not build a container. AWS publishes **Deep Learning Containers** with
PyTorch, CUDA, and the Hugging Face stack preinstalled; you supply a training
script and hyperparameters.

| Layer | What it is | Role in a QLoRA run |
|---|---|---|
| **SageMaker Python SDK** | `sagemaker` pip package | Defines and launches the job from Python |
| **`HuggingFace` estimator** | SDK class wrapping the HF DLC | Picks the container, instance, and entry script |
| **`transformers`** | Model loading, tokenizer | Loads Llama-3.1-8B |
| **`peft`** | Parameter-Efficient Fine-Tuning | The LoRA adapters themselves |
| **`bitsandbytes`** | Quantization kernels | The "Q" in QLoRA — 4-bit base weights |
| **`trl`** | `SFTTrainer` | The supervised fine-tuning loop over chat-formatted JSONL |
| **`accelerate`** | Device/precision orchestration | Mixed precision, gradient checkpointing |
| **FlashAttention-2** | Fused attention kernel | Makes long sequences fit in memory |

**What QLoRA is, in one paragraph:** full fine-tuning of an 8B model needs
~60–80GB of GPU memory for weights, gradients, and optimizer state. QLoRA loads
the base model in 4-bit (~5.5GB), freezes it, and trains only small low-rank
adapter matrices injected into the attention and MLP projections — typically
under 1% of the parameters. Memory drops enough to fit on a single 24GB A10G,
and the output is a ~100–300MB adapter rather than a 16GB model copy. The
adapter can later be merged into the base weights for serving.

### Instance choice

| Instance | GPU | VRAM | Suits |
|---|---|---|---|
| `ml.g5.2xlarge` | 1× A10G | 24 GB | QLoRA on 8B at ≤8k sequence length |
| `ml.g5.4xlarge` | 1× A10G | 24 GB | Same GPU, more CPU/RAM for data loading |
| `ml.g5.12xlarge` | 4× A10G | 96 GB | Longer sequences, or faster via sharding |
| `ml.g6.2xlarge` | 1× L4 | 24 GB | Newer, often cheaper per hour |

**Sequence length is what decides this.** FinSight's SFT examples at
`retrieval_top_k=12` measure ~13,800 tokens median — too long to train
comfortably on one 24GB card. At `top_k=8` they fall to roughly 9,500, and at
`top_k=6` to about 7,500, which fits `ml.g5.2xlarge` with 4-bit weights,
gradient checkpointing and FlashAttention-2. **Tune `top_k` before generating
the training set**, not after.

### Spot instances

`use_spot_instances=True` cuts the bill by up to ~70% in exchange for possible
interruption. Pair it with `checkpoint_s3_uri` so an interrupted run resumes
instead of restarting. For a job measured in hours, this is close to free money.

---

## 5. Launching the job

`train.py` (the entry script, uploaded with the job) does roughly this:

```python
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer
import torch

model_id = "meta-llama/Llama-3.1-8B-Instruct"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb,
    attn_implementation="flash_attention_2",
    torch_dtype=torch.bfloat16,
)
tokenizer = AutoTokenizer.from_pretrained(model_id)

peft_config = LoraConfig(
    r=16,                       # adapter rank
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)

# The JSONL `finsight dataset` writes is already in {"messages": [...]} form,
# which SFTTrainer applies the model's chat template to directly.
train = load_dataset("json", data_files="/opt/ml/input/data/train/train.jsonl")["train"]

trainer = SFTTrainer(
    model=model,
    train_dataset=train,
    peft_config=peft_config,
    args=SFTConfig(
        output_dir="/opt/ml/model",         # SageMaker tars whatever lands here
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        max_seq_length=8192,
        logging_steps=5,
        completion_only_loss=True,          # train on the answer, not the sources
    ),
)
trainer.train()
trainer.save_model("/opt/ml/model")
```

Two settings deserve attention:

- **`completion_only_loss=True`** — loss is computed on the assistant turn
  only. Without it the model spends most of its gradient budget learning to
  reproduce filing text it will always be *given*, not asked to generate.
- **`max_seq_length`** must exceed your longest example or it silently
  truncates — and a truncated example teaches the model to emit an answer for
  sources it never saw.

Launching it is three CLI commands, in `finsight/finetune/sagemaker_job.py`:

```bash
# 1. one-time: the execution role (needs admin credentials)
bash scripts/aws/create_sagemaker_role.sh

# 2. split train/valid and upload under a version prefix
finsight sft-upload --path data/sft/train.jsonl --version v1

# 3. launch; add --wait to stream logs, --spot once the spot quota exists
finsight train --version v1
finsight train-status <job-name>
```

The launcher uses the plain **PyTorch** DLC and pip-installs
transformers/peft/trl/bitsandbytes from `finsight/finetune/sagemaker/requirements.txt`
at job start -- the HuggingFace DLC pins versions that lag TRL's API. The
entry script is `finsight/finetune/sagemaker/train.py`; it measures every
example with the real Llama tokenizer before loading the model and **refuses
to start** if any would be truncated at `--max-length`.

Spot is off by default: `ml.g5.2xlarge for spot training job usage` is 0 in
ap-south-1. On-demand for a two-hour job is a few dollars; request the spot
quota if you plan many runs.

The job streams CloudWatch logs; watch training loss for the first hundred
steps. A loss that plateaus immediately usually means the chat template didn't
apply and the model is seeing raw JSON.

---

## 6. Evaluating the result

The adapter lands in S3 as `model.tar.gz`. To score it on the same 20 questions:

```bash
finsight endpoint-up --name finsight-v2 --engine tgi --adapter-s3 s3://.../adapters/v2/
FINSIGHT_WRITER_PROVIDER=sagemaker FINSIGHT_WRITER_MODEL=finsight-v2   finsight eval --engine graph --judge --label phase2-llama-v2
finsight endpoint-down --name finsight-v2
finsight aws-status          # must print "endpoints none"
```

The writer calls whatever `complete()` resolves, so the SageMaker provider in
`finsight/agent/llm.py` is the only seam; the graph, metrics and harness are
unchanged and the tuned model's scorecard sits beside the Sonnet baseline in
`eval_runs`.

What actually happened, in order:

| Run | Judge | Notes |
|---|---|---|
| Untuned Llama-3.1-8B | 3.84 | ignores the output format |
| v1 adapter, TGI | 4.75 | 17/20 answered; 3 hit SageMaker's 60 s invoke timeout |
| v1 merged (fp32), TGI | 4.78 | 0 timeouts, 45/45 claims grounded |
| **v2 merged, TGI** | **4.83** | production writer; p50 12.9 s |
| v2 merged, Triton + vLLM, grammar on | 4.83 | p50 18.3 s; see §8 |
| Claude Sonnet 5 | 4.97 | reference |

Three things that bit, so you do not have to rediscover them:

- **`transformers` 5 renamed `rope_scaling` to `rope_parameters`.** A merged
  checkpoint saved by it loads on TGI without Llama 3.1's long-context RoPE
  and produces word salad above ~4k tokens. `merge.py` now ships the base
  model's original `config.json` and tokenizer files.
- **PEFT 0.20 writes adapter keys older PEFT rejects** (`alora_invocation_tokens`
  and friends). Strip them from `adapter_config.json` before TGI 3.0 loads it.
- **SageMaker's `InvokeEndpoint` has a hard 60 s limit.** Long answers through
  a LoRA adapter on TGI crossed it; the merged model does not.

---

## 7. Cost control checklist

- Training Jobs bill only while running. **Endpoints bill until deleted** —
  `aws sagemaker delete-endpoint --endpoint-name <name>` the moment evaluation
  finishes.
- Use spot for training; pair with `checkpoint_s3_uri`.
- Set `max_run` so a hung job cannot bill overnight.
- Watch for **stopped-but-not-deleted** endpoint *configs* and models — they
  cost nothing, but they hide which endpoint is live.
- Set a Budgets alert on the account before the first job.

```bash
finsight aws-status     # live endpoints + in-progress training jobs
```

Run that after every session. It is the single highest-value habit in this
whole document.

---

## 8. Serving with Triton + vLLM (Phase 5)

`finsight endpoint-up --engine triton` deploys a bring-your-own container:
NVIDIA's `tritonserver:25.04-vllm-python-py3` plus a `serve` script that
starts Triton with `--allow-sagemaker=true` (`docker/triton-vllm/`). The image
is built by a CodeBuild project inside AWS (`buildspec.yml`) and pushed to
ECR, so the 11 GB image never crosses a home connection.

The model repository in S3 (`finsight triton-repo` writes it) has two models:

- `finsight` — the vLLM backend. It is always *decoupled* (streams tokens),
  and Triton's SageMaker handler refuses decoupled models.
- `finsight_sync` — a Python BLS model in front of it. It calls `finsight`
  in-process, drains the stream, and returns one `text_output`. It is what
  `SAGEMAKER_TRITON_DEFAULT_MODEL_NAME` points at.

The client sends KServe v2 JSON; the JSON grammar rides in
`sampling_parameters.guided_decoding` as a JSON *string*. Keep it: without
it 3 of 20 answers were structurally invalid.

### The driver trap

Three of the first four endpoints (both regions, two instance types) crashed
with:

```
This container was built for NVIDIA Driver Release 575.51 or later, but
version 470.256.02 was detected and compatibility mode is UNAVAILABLE.
```

SageMaker's **default** GPU host image ships driver 470. The 470 branch is
end-of-life, so no CUDA forward-compatibility package bridges it; a CUDA 12.8
container simply cannot start there. AWS's own TGI image never shows this
because it is built on CUDA 12.4, which still has a compat path.

The fix is one field on the endpoint variant, now set for every endpoint in
`finsight/finetune/endpoint.py`:

```python
"InferenceAmiVersion": "al2023-ami-sagemaker-inference-gpu-4-1",  # driver 580
"VariantInstanceProvisionTimeoutInSeconds": 3600,  # retry capacity for 1 h
```

Pinning instance types, which is what it looked like for a day, was never the
cause.

### Grammar backend

`model.json` sets `guided_decoding_backend: xgrammar`. vLLM 0.8 silently
falls back to outlines if the schema uses `enum`, `pattern` or numeric
ranges — the client therefore sends a copy of the schema with those keywords
removed (`_grammar_schema` in `llm.py`) and validates the full schema itself.
outlines cost 76 s to compile the grammar on first use and ~10 s per call
after; xgrammar and warm outlines both measured within noise of unconstrained
decoding.

### Load test

`python scripts/load_test.py finsight-triton-v2 --engine triton` fires real
eval prompts (~6.5k input tokens, 300–900 output tokens) at fixed
concurrency and reports throughput and latency percentiles.

One `ml.g5.2xlarge` (A10G 24 GB), merged Llama-3.1-8B bf16, vLLM 0.8.1,
xgrammar-constrained JSON, 16 requests per level, 2026-09-17:

| Concurrency | req/s | tok/s | p50 | p95 | Succeeded |
|---|---|---|---|---|---|
| 1 | 0.05 | 26 | 17.5 s | 36.3 s | 16/16 |
| 2 | 0.09 | 42 | 17.3 s | 44.3 s | 16/16 |
| 4 | 0.13 | 63 | 21.7 s | 53.3 s | 16/16 |
| 8 | 0.15 | 71 | 33.0 s | 59.2 s | 15/16 (one 60 s timeout) |

Read it as: continuous batching gives 2.7x the tokens per second of a single
stream, and up to four concurrent analysts see almost no extra latency.
Past that the GPU is decoding for eight and every request slows until some
cross the 60 s limit. For this workload one A10G is a four-user machine;
more users means more instances (autoscaling on `InvocationsPerInstance`),
not more concurrency per instance.

The first run failed above concurrency 1: the BLS front had one instance and
a synchronous `execute()`, so requests were served one at a time and the
queued ones crossed SageMaker's 60 s invoke limit ("server error (0)" with
nothing in the container log). `finsight_sync/config.pbtxt` now runs eight
instances so vLLM sees concurrent requests and batches them.

What the ceiling is: at ~6.5k input tokens the KV cache on one A10G holds
about three requests of that size (vLLM logs "Maximum concurrency … 2.99x"),
and every request must finish inside 60 s. Higher throughput on this
hardware means shorter contexts, streaming responses
(`InvokeEndpointWithResponseStream`), or SageMaker Asynchronous Inference —
not more concurrency.
