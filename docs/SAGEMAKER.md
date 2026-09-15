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

1. **Deploy** — a real-time endpoint using a Large Model Inference container
   (vLLM or TGI backed), loading base + adapter.
2. **Point FinSight at it** — the writer calls whatever `complete()` resolves,
   so the clean seam is a provider branch in `finsight/agent/llm.py` that
   targets a SageMaker endpoint. The graph, metrics, and harness stay unchanged.
3. **Run** `finsight eval --engine graph --judge --label phase2-llama`.
4. **Delete the endpoint.** It bills per hour, idle or not.

Because both engines return the same `Answer`, the tuned model's scorecard sits
directly beside the Sonnet baseline in `eval_runs`.

**Expect it to score lower.** LoRA teaches format, citation convention, register
and refusal boundary. It does not teach the reading comprehension behind a 100%
grounding rate. The honest claim is *retained X% of baseline grounding at Y% of
per-query cost, self-hosted* — cost, latency, and control are why anyone
self-hosts an 8B model when a frontier API exists.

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
