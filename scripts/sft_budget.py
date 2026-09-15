"""Sub-step 5.2: where does the GPU memory go?

Runs on CPU, downloads only Llama's small config.json.

    python scripts/sft_budget.py
    python scripts/sft_budget.py --r 64          # a bigger LoRA
    python scripts/sft_budget.py --seq 16384     # a longer sequence

Everything here is arithmetic on the numbers in the model config. No model
weights are loaded.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoConfig  # noqa: E402

from finsight.config import get_settings  # noqa: E402

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
GB = 1024**3

# The seven nn.Linear layers per block that get LoRA adapters in train.py.
# Each is (out_features, in_features); LoRA adds A (r x in) and B (out x r).
def target_shapes(cfg) -> dict[str, tuple[int, int]]:
    h, inter = cfg.hidden_size, cfg.intermediate_size
    kv = cfg.num_key_value_heads * (h // cfg.num_attention_heads)   # GQA: k/v are smaller
    return {
        "q_proj": (h, h),
        "k_proj": (kv, h),
        "v_proj": (kv, h),
        "o_proj": (h, h),
        "gate_proj": (inter, h),
        "up_proj": (inter, h),
        "down_proj": (h, inter),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=16, help="LoRA rank (train.py default 16)")
    ap.add_argument("--seq", type=int, default=8192, help="sequence length")
    ap.add_argument("--gpu-gb", type=float, default=24, help="A10G on ml.g5.2xlarge")
    args = ap.parse_args()

    cfg = AutoConfig.from_pretrained(MODEL_ID, token=get_settings().hf_token)
    L, h = cfg.num_hidden_layers, cfg.hidden_size
    print(f"=== {MODEL_ID} ===")
    print(f"layers={L}  hidden={h}  intermediate={cfg.intermediate_size}  "
          f"heads={cfg.num_attention_heads}  kv_heads={cfg.num_key_value_heads}  vocab={cfg.vocab_size}")

    # --- 1. base weights -----------------------------------------------------
    shapes = target_shapes(cfg)
    per_block = sum(o * i for o, i in shapes.values()) + 2 * h        # + two RMSNorm weights
    embed = cfg.vocab_size * h
    total = L * per_block + 2 * embed + h                              # embed + lm_head + final norm
    print(f"\n=== 1. Base model weights: {total / 1e9:.2f} B parameters ===")
    for name, bytes_per in (("float32", 4), ("bfloat16", 2), ("int8", 1), ("nf4 (4-bit)", 0.5)):
        print(f"  {name:12s} {total * bytes_per / GB:6.1f} GB")

    # --- 2. LoRA parameters ---------------------------------------------------
    r = args.r
    lora_per_block = sum(r * i + o * r for o, i in shapes.values())
    lora_total = L * lora_per_block
    print(f"\n=== 2. LoRA adapters at r={r}: {lora_total / 1e6:.1f} M parameters "
          f"({lora_total / total:.2%} of the base) ===")
    for name, (o, i) in shapes.items():
        print(f"  {name:10s} base {o * i / 1e6:6.1f} M   lora {(r * i + o * r) / 1e3:6.1f} K   "
              f"({(r * i + o * r) / (o * i):.2%})")
    print(f"  adapter file on disk (bf16): {lora_total * 2 / 1024**2:.0f} MB")

    # --- 3. optimizer + gradients ---------------------------------------------
    # AdamW keeps two float32 moments per trainable param; gradients are bf16.
    opt = lora_total * (4 + 4 + 2)
    print(f"\n=== 3. Gradients + AdamW state for the adapters: {opt / GB:.2f} GB ===")
    full_ft_opt = total * (4 + 4 + 2)
    print(f"  (the same for a FULL fine-tune would be {full_ft_opt / GB:.0f} GB -- that is why nobody does it on one GPU)")

    # --- 4. activations ----------------------------------------------------------
    # Rough rule with gradient checkpointing: keep one hidden-state tensor per
    # layer boundary (seq x hidden x 2 bytes x layers), plus the working set
    # of one layer recomputed during backward (~10x a hidden state).
    seq = args.seq
    hidden_state = seq * h * 2
    ckpt = hidden_state * L
    working = hidden_state * 10
    logits = seq * cfg.vocab_size * 4                                 # float32 logits for the loss
    act = ckpt + working + logits
    no_ckpt = hidden_state * L * 12                                   # without checkpointing, roughly
    print(f"\n=== 4. Activations at seq={seq} (batch 1) ===")
    print(f"  with gradient checkpointing  ~{act / GB:.1f} GB")
    print(f"  without                      ~{no_ckpt / GB:.1f} GB")
    print(f"  of which the logits alone    ~{logits / GB:.1f} GB  (seq x vocab x 4 bytes)")

    # --- total ---------------------------------------------------------------------
    weights_nf4 = total * 0.5
    cuda_overhead = 1.5 * GB
    est = weights_nf4 + lora_total * 2 + opt + act + cuda_overhead
    print(f"\n=== Estimated peak: {est / GB:.1f} GB of {args.gpu_gb:.0f} GB ===")
    print(f"  nf4 weights {weights_nf4 / GB:.1f} + adapters/opt {(lora_total * 2 + opt) / GB:.1f} + "
          f"activations {act / GB:.1f} + CUDA/fragmentation ~{cuda_overhead / GB:.1f}")
    verdict = "fits" if est / GB < args.gpu_gb * 0.9 else "TOO TIGHT -- reduce seq or r"
    print(f"  -> {verdict}")


if __name__ == "__main__":
    main()
