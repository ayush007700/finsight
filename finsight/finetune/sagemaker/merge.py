"""Merge the LoRA adapter into the Llama base weights -> one plain checkpoint.

Runs as a SageMaker job on a CPU instance; this is arithmetic, not training.
Reads the adapter from the `adapter` channel, writes the merged model to
/opt/ml/model, which SageMaker uploads to S3.

What happens, per target matrix W (224 of them: 7 per layer x 32 layers):

    W_merged = W + (B @ A) * (lora_alpha / r)

That is PEFT's `merge_and_unload()`; the loop below does it once explicitly
so the arithmetic is visible, then lets PEFT do the real thing.

The adapter was trained against the 4-bit NF4 base, and here it is merged
into the bf16 base. The small mismatch (the adapter partly learned to
correct 4-bit rounding that bf16 weights do not have) is the known QLoRA
merge artefact; the eval in Phase 5.2 measures whether it matters.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
ADAPTER_DIR = Path(os.environ.get("SM_CHANNEL_ADAPTER", "/opt/ml/input/data/adapter"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default="meta-llama/Llama-3.1-8B-Instruct")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()

    # Merge in float32, cast to bf16 afterwards. The adapter update is ~1% of
    # each weight; adding it in bf16 (3 significant digits) rounds most of it
    # away. 8B x 4 bytes = 32 GB, fine on the 64 GB m5.4xlarge.
    print(f"[merge] loading base {args.model_id} in float32 on CPU")
    base = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    print(f"[merge] base loaded in {time.time() - t0:.0f}s; params={sum(p.numel() for p in base.parameters()):,}")

    cfg = json.loads((ADAPTER_DIR / "adapter_config.json").read_text())
    print(f"[merge] adapter r={cfg['r']} alpha={cfg['lora_alpha']} targets={cfg['target_modules']}")

    # --- the arithmetic, shown once on one matrix ---------------------------
    from safetensors.torch import load_file
    adapter = load_file(str(ADAPTER_DIR / "adapter_model.safetensors"))
    key_a = next(k for k in adapter if k.endswith("layers.0.self_attn.q_proj.lora_A.weight"))
    key_b = key_a.replace("lora_A", "lora_B")
    A, B = adapter[key_a].float(), adapter[key_b].float()
    scale = cfg["lora_alpha"] / cfg["r"]
    delta = (B @ A) * scale
    W = base.model.layers[0].self_attn.q_proj.weight.float()
    print(f"[merge] layer0 q_proj: W{tuple(W.shape)} A{tuple(A.shape)} B{tuple(B.shape)} scale={scale}")
    print(f"[merge]   |W| mean={W.abs().mean():.5f}  |delta| mean={delta.abs().mean():.6f}  "
          f"ratio={delta.abs().mean() / W.abs().mean():.4%}  <- how much the fine-tune moved this matrix")
    del adapter, A, B, delta, W

    # --- the real merge, all 224 matrices ------------------------------------
    model = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
    model = model.merge_and_unload()
    model = model.to(torch.bfloat16)
    print(f"[merge] merged in float32 and cast to bf16 in {time.time() - t0:.0f}s total")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(MODEL_DIR)

    # transformers 5 rewrites the tokenizer files in a shape older readers
    # mishandle (tokenizer_class "TokenizersBackend"; byte-level decode
    # producing "Ġ" in vLLM's output). The fine-tune never touched the
    # vocabulary, so ship the base model's original files verbatim.
    from huggingface_hub import hf_hub_download
    import shutil
    # config.json too: transformers 5 renames rope_scaling -> rope_parameters
    # and drops rope_theta. TGI 3.0.1 then runs Llama 3.1 WITHOUT its
    # long-context RoPE scaling: perfect answers under ~4k tokens, word
    # salad above. Merging changes no config value, so the original is right.
    for fname in ("config.json", "generation_config.json", "tokenizer.json",
                  "tokenizer_config.json", "special_tokens_map.json"):
        try:
            shutil.copy(hf_hub_download(args.model_id, fname), MODEL_DIR / fname)
        except Exception as exc:  # noqa: BLE001 -- special_tokens_map may not exist
            print(f"[merge] could not fetch original {fname}: {exc}")

    size = sum(p.stat().st_size for p in MODEL_DIR.glob("*.safetensors")) / 1024**3
    print(f"[done] merged checkpoint: {size:.1f} GB in {MODEL_DIR} -> {sorted(p.name for p in MODEL_DIR.iterdir())}")


if __name__ == "__main__":
    main()
