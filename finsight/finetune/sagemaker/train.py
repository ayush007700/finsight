"""QLoRA fine-tune of Llama-3.1-8B-Instruct on the FinSight SFT set.

Runs inside a SageMaker training job. SageMaker wires the environment:

    /opt/ml/input/data/train/train.jsonl   the channel `fit({"train": ...})` points at
    /opt/ml/input/data/valid/valid.jsonl   optional second channel
    /opt/ml/model/                          whatever lands here is tarred to S3
    /opt/ml/checkpoints/                    synced to checkpoint_s3_uri during the run
    SM_HP_*                                 hyperparameters, also passed as argv

What the run does, and why each choice:

  * The base model loads in 4-bit NF4 (bitsandbytes) and is frozen. Only LoRA
    adapters on the attention and MLP projections train -- under 1% of the
    parameters, which is what makes an 8B model fit one 24 GB A10G.
  * Loss is computed on the assistant turn only. The sources are always
    *given* at inference; spending gradient on reproducing filing text teaches
    nothing the model will be asked to do. TRL does this for prompt/completion
    data by default, so each {"messages": [...]} row is split into
    prompt = [system, user] and completion = [assistant]. (TRL's
    `assistant_only_loss` needs `{% generation %}` tags in the chat template,
    which Llama 3.1's template lacks.)
  * The adapter saved at the end is the epoch with the lowest validation
    loss, not the last epoch -- with ~900 examples the third epoch can be
    slightly overfit.
  * Sequence length is a hard ceiling: an example longer than `max_length` is
    truncated, and a truncated example teaches the model to answer from
    sources it never saw. The dataset was generated at retrieval_top_k=6 so
    almost every example sits under 8k Llama tokens; the script measures the
    real lengths first, drops the few that would be cut, and refuses to
    start if that is more than 5% of the set.
  * SDPA attention, not FlashAttention-2. FA2 has to be compiled from source
    inside the container, which costs 15-25 minutes of paid GPU time per job
    for a modest memory win at this sequence length.

Everything here is plain transformers/peft/trl -- the script runs unchanged on
any single-GPU box with the same requirements.txt.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

MODEL_DIR = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
CHECKPOINT_DIR = Path("/opt/ml/checkpoints")
TRAIN_FILE = Path(os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train")) / "train.jsonl"
VALID_FILE = Path(os.environ.get("SM_CHANNEL_VALID", "/opt/ml/input/data/valid")) / "valid.jsonl"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--max_length", type=int, default=8192)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    # Dry runs on a CPU: bitsandbytes 4-bit needs CUDA, and bf16 matmuls are
    # slow or unsupported on many CPUs.
    p.add_argument("--no_quant", action="store_true", help="load the base in full precision (CPU dry run)")
    return p.parse_args()


MAX_DROP_FRACTION = 0.05


def drop_overlength(ds, tokenizer, max_length: int):
    """Remove examples that would be truncated; refuse to run if that is
    more than a few percent, since then the setting is wrong, not the data."""
    # return_dict=False: newer transformers return a BatchEncoding dict here,
    # and len() of that is 2, not the token count.
    lengths = [
        len(tokenizer.apply_chat_template(m, tokenize=True, return_dict=False))
        for m in ds["messages"]
    ]
    s = sorted(lengths)
    n = len(s)
    print(
        f"[lengths] n={n} min={s[0]} p50={s[n // 2]} p95={s[int(n * 0.95)]} "
        f"max={s[-1]} (max_length={max_length})"
    )
    keep = [i for i, l in enumerate(lengths) if l <= max_length]
    dropped = n - len(keep)
    if dropped > MAX_DROP_FRACTION * n:
        raise SystemExit(
            f"{dropped}/{n} examples exceed max_length={max_length}. Regenerate "
            "the set with a smaller retrieval_top_k or raise max_length."
        )
    if dropped:
        print(f"[lengths] dropping {dropped} over-length example(s)")
    return ds.select(keep)


def to_prompt_completion(row: dict) -> dict:
    """{"messages": [system, user, assistant]} -> prompt/completion, so TRL
    masks the prompt out of the loss."""
    msgs = row["messages"]
    return {"prompt": msgs[:-1], "completion": msgs[-1:]}


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    # Llama 3.1 ships without a pad token; SFTTrainer needs one for batching.
    tokenizer.pad_token = tokenizer.pad_token or "<|finetune_right_pad_id|>"
    tokenizer.padding_side = "right"

    data_files = {"train": str(TRAIN_FILE)}
    if VALID_FILE.exists():
        data_files["valid"] = str(VALID_FILE)
    ds = load_dataset("json", data_files=data_files)
    for split in ds:
        ds[split] = drop_overlength(ds[split], tokenizer, args.max_length)
        ds[split] = ds[split].map(to_prompt_completion, remove_columns=ds[split].column_names)

    on_gpu = torch.cuda.is_available()
    if args.no_quant or not on_gpu:
        model = AutoModelForCausalLM.from_pretrained(args.model_id, attn_implementation="sdpa")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            ),
            attn_implementation="sdpa",
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
        )
    # Gradient checkpointing on a quantized model needs input grads enabled
    # explicitly, or the LoRA layers see no gradient at all.
    model.config.use_cache = False
    model.enable_input_require_grads()

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    has_valid = "valid" in ds
    config = SFTConfig(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,          # transformers>=5: a fraction means "share of total steps"
        weight_decay=0.0,
        bf16=on_gpu,
        max_length=args.max_length,
        packing=False,
        completion_only_loss=True,
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
        eval_strategy="epoch" if has_valid else "no",
        load_best_model_at_end=has_valid,
        metric_for_best_model="eval_loss" if has_valid else None,
        greater_is_better=False,
        report_to=[],
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=ds["train"],
        eval_dataset=ds["valid"] if has_valid else None,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    print(f"[params] trainable={trainable:,} total={total:,} ({trainable / total:.2%})")

    # Resume if a spot interruption left a checkpoint behind.
    resume = any(CHECKPOINT_DIR.glob("checkpoint-*")) if CHECKPOINT_DIR.exists() else False
    result = trainer.train(resume_from_checkpoint=resume or None)
    print(f"[train] {result.metrics}")

    if has_valid:
        metrics = trainer.evaluate()
        print(f"[eval] {metrics}")
        (MODEL_DIR / "eval_metrics.json").write_text(json.dumps(metrics, indent=2))

    # Adapter only -- ~150 MB -- plus the tokenizer so serving needs nothing
    # from the training container.
    trainer.model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    (MODEL_DIR / "train_args.json").write_text(json.dumps(vars(args), indent=2))
    print(f"[done] adapter written to {MODEL_DIR}")


if __name__ == "__main__":
    main()
