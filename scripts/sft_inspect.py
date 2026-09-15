"""Sub-step 5.1: see exactly what the model sees during fine-tuning.

Runs on CPU. Needs: pip install transformers  (torch not required for this one)

    python scripts/sft_inspect.py                 # one example + length stats
    python scripts/sft_inspect.py --index 7       # a different example
    python scripts/sft_inspect.py --show-tokens   # print every token with its loss mask

What to look for in the output:
  1. The chat template. The JSONL has {"messages": [system, user, assistant]};
     Llama needs those wrapped in <|start_header_id|>role<|end_header_id|> ...
     <|eot_id|> markers. If this wrapping is wrong, the model trains on
     something it will never see at inference and the loss plateaus.
  2. Real token counts. The README estimated chars/4; this is the tokenizer's
     answer. Compare max against max_length=8192 in train.py.
  3. The loss mask. With assistant_only_loss=True only the assistant tokens
     (mask=1) contribute to the loss. The ~6,500 prompt tokens are context the
     model reads but is not trained to reproduce.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

# `python scripts/sft_inspect.py` puts scripts/ on sys.path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoTokenizer  # noqa: E402

from finsight.config import get_settings  # noqa: E402

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
TRAIN = Path("data/sft/v1/train.jsonl")


def ids(tok, messages, **kw) -> list[int]:
    """Token ids for a chat. Newer transformers return a dict from
    apply_chat_template(tokenize=True); return_dict=False keeps it a list."""
    return tok.apply_chat_template(messages, tokenize=True, return_dict=False, **kw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--show-tokens", action="store_true")
    ap.add_argument("--max-length", type=int, default=8192)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_ID, token=get_settings().hf_token)
    rows = [json.loads(l) for l in TRAIN.read_text(encoding="utf-8").splitlines() if l.strip()]
    ex = rows[args.index]

    # --- 1. the chat template ------------------------------------------------
    rendered = tok.apply_chat_template(ex["messages"], tokenize=False)
    print("=== 1. What the model sees (chat template applied) ===")
    print(rendered[:900])
    print(f"... [{len(rendered):,} chars total] ...")
    print(rendered[-700:])

    # --- 2. token counts -----------------------------------------------------
    print("\n=== 2. Token counts for every example in train.jsonl ===")
    lengths = [len(ids(tok, r["messages"])) for r in rows]
    s = sorted(lengths)
    n = len(s)
    print(f"n={n}  min={s[0]}  p50={s[n // 2]}  p95={s[int(n * 0.95)]}  max={s[-1]}")
    over = sum(1 for l in lengths if l > args.max_length)
    print(f"over max_length={args.max_length}: {over} ({over / n:.1%})  <- train.py drops these")
    print(f"mean chars/token in this corpus: {statistics.mean(len(json.dumps(r)) for r in rows) / statistics.mean(lengths):.2f}")

    # --- 3. the loss mask ----------------------------------------------------
    print("\n=== 3. Which tokens carry loss (assistant_only_loss) ===")
    prompt_ids = ids(tok, ex["messages"][:-1], add_generation_prompt=True)
    full_ids = ids(tok, ex["messages"])
    n_prompt, n_full = len(prompt_ids), len(full_ids)
    print(f"prompt tokens (mask=0): {n_prompt:,}   answer tokens (mask=1): {n_full - n_prompt:,}")
    print(f"share of tokens trained on: {(n_full - n_prompt) / n_full:.1%}")
    assert full_ids[:n_prompt] == prompt_ids, "prompt is not a prefix of the full sequence -- template mismatch"

    if args.show_tokens:
        print("\n--- tokens around the prompt/answer boundary ---")
        for i in range(max(0, n_prompt - 12), min(n_full, n_prompt + 40)):
            mask = 0 if i < n_prompt else 1
            print(f"{i:6d}  mask={mask}  {tok.decode([full_ids[i]])!r}")


if __name__ == "__main__":
    main()
