# PyTorch, from tensors to QLoRA — a guide anchored in FinSight

Where PyTorch shows up in this project, and what you need to understand at
each level to read `finsight/finetune/sagemaker/train.py` as *your* code
rather than a recipe. Every section ends with something to run or open in
this repo.

You will touch PyTorch directly in three places:

| Phase | File | What is PyTorch there |
|---|---|---|
| 2 — fine-tune | `finsight/finetune/sagemaker/train.py` | Everything. `transformers`, `peft`, `trl`, `bitsandbytes` are PyTorch libraries; the model is an `nn.Module`, the adapters are `nn.Parameter`s, the loop is autograd + an optimizer. |
| 5 — merge + serve | (to be written) `finsight/finetune/merge.py` | `W_merged = W + (B @ A) * scale` on real tensors, then saving `state_dict`s vLLM/Triton can load. |
| 6 — monitoring | — | Reading the numbers the above produce: loss, perplexity, tokens/s. |

Read levels 1–4 before the training job runs; 5–7 while it runs; 8 before
Phase 5.

---

## Level 1 — Tensors: the only data type

A tensor is an n-dimensional array with two things a NumPy array lacks: a
**device** (CPU or a GPU) and, optionally, a **gradient**.

```python
import torch

x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])   # shape (2, 2), dtype float32, device cpu
x.shape, x.dtype, x.device
x @ x.T                                       # matmul; @ is the operator you will see everywhere
x.to("cuda")                                  # move to GPU (fails on this laptop -- no GPU)
x.to(torch.bfloat16)                          # change dtype
```

Shapes are the whole game. A language model is a pile of matmuls where the
shapes must line up, and every bug you will ever have in `train.py` is a
shape or dtype or device mismatch. Get used to reading `(batch, seq_len,
hidden)` as a single unit.

**dtypes you will meet in this project:**

| dtype | bytes | used for |
|---|---|---|
| `float32` | 4 | optimizer state, loss computation |
| `bfloat16` | 2 | activations and LoRA weights during training (`bf16=True`) |
| `int8` / `nf4` | 1 / 0.5 | the frozen base weights in QLoRA (`load_in_4bit=True`) |

Llama-3.1-8B has 8 billion parameters. In `float32` that is 32 GB; in
`bfloat16` 16 GB; in 4-bit NF4 about 5.5 GB. That arithmetic is why the
training script looks the way it does.

**Run:** `python -c "import torch; t=torch.randn(4096,4096,dtype=torch.bfloat16); print(t.element_size()*t.nelement()/1e6, 'MB')"` — one Llama-sized matrix.

---

## Level 2 — Autograd: how gradients happen

Every tensor created with `requires_grad=True` records the operations
applied to it. Calling `.backward()` on a scalar walks that record backwards
and fills `.grad` on every leaf tensor that asked for it.

```python
w = torch.tensor(2.0, requires_grad=True)
x = torch.tensor(3.0)
loss = (w * x - 10) ** 2       # 16.0
loss.backward()
w.grad                          # d(loss)/dw = 2*(w*x-10)*x = -24.0
```

Three consequences that shape `train.py`:

1. **Frozen means `requires_grad=False`.** QLoRA freezes the 8B base and
   trains only the adapters. Line 168 of `train.py` counts
   `p.requires_grad` to report "trainable 0.5%".
2. **The graph costs memory.** Every intermediate activation is kept until
   `backward()`. For an 8k-token sequence through 32 layers that is tens of
   GB — more than the weights. `gradient_checkpointing=True` throws
   activations away and recomputes them during backward: ~30% slower,
   several times less memory. That single flag is what makes 8k tokens fit
   on a 24 GB card.
3. **Quantized weights cannot take gradients** (they are integers). PEFT
   routes the gradient *through* them to the adapters; `enable_input_require_grads()`
   in `train.py` is the hook that makes that possible with checkpointing on.

**Run:** the snippet above, then add `w.grad.zero_()` and call `backward()`
again to see gradients *accumulate* by default — which is exactly what
`gradient_accumulation_steps=8` relies on.

---

## Level 3 — `nn.Module`: models are Python objects holding tensors

```python
import torch.nn as nn

class TinyMLP(nn.Module):
    def __init__(self, d_in, d_hidden, d_out):
        super().__init__()
        self.up = nn.Linear(d_in, d_hidden)      # holds weight (d_hidden, d_in) and bias
        self.down = nn.Linear(d_hidden, d_out)

    def forward(self, x):
        return self.down(torch.nn.functional.silu(self.up(x)))

m = TinyMLP(16, 64, 16)
sum(p.numel() for p in m.parameters())         # 16*64+64 + 64*16+16 = 2128
m.state_dict().keys()                           # 'up.weight', 'up.bias', 'down.weight', 'down.bias'
```

- `parameters()` yields every `nn.Parameter` recursively — what the optimizer updates.
- `state_dict()` is the *serialised* form: a dict of name → tensor. Saving a
  model saves this; `safetensors` files on the Hub are state dicts. The LoRA
  adapter `train.py` writes is a state dict with ~200 entries named like
  `base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight`.
- `forward()` defines the computation; you never call it directly —
  `m(x)` runs hooks and then `forward`.

Llama is this pattern, 32 layers deep. Each layer is attention (`q_proj`,
`k_proj`, `v_proj`, `o_proj`) plus an MLP (`gate_proj`, `up_proj`, `down_proj`).
Those seven names are exactly `target_modules` in `train.py` — the
`nn.Linear`s that get adapters.

**Open:** run `python -c "from transformers import AutoConfig; print(AutoConfig.from_pretrained('meta-llama/Llama-3.1-8B-Instruct', token=...))"` once you have transformers installed; every number in that config is a tensor shape.

---

## Level 4 — The training loop, written out

Every trainer in every library is this loop. `SFTTrainer` in `train.py` hides
it; you should be able to write it blind.

```python
model = TinyMLP(16, 64, 16)
opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
loss_fn = nn.MSELoss()

for step, (x, y) in enumerate(batches):        # (1) data
    pred = model(x)                             # (2) forward
    loss = loss_fn(pred, y)                     # (3) loss: one scalar
    loss.backward()                             # (4) backward: fills .grad
    opt.step()                                  # (5) update weights
    opt.zero_grad()                             # (6) clear grads for next step
```

Map it to `SFTConfig` in `train.py`:

| Loop concept | `train.py` setting | Why that value |
|---|---|---|
| batch size | `per_device_train_batch_size=1` | one 8k-token example already fills the GPU |
| effective batch | `gradient_accumulation_steps=8` | run (2)–(4) eight times, then (5) once: batch of 8 without the memory |
| learning rate | `learning_rate=2e-4` | high by full-fine-tune standards; LoRA adapters start at zero and tolerate it |
| schedule | `cosine`, `warmup_ratio=0.03` | ramp up for the first 3% of steps, decay to zero |
| epochs | `num_train_epochs=3` | 927 examples ÷ 8 ≈ 116 steps/epoch → ~350 steps total |
| precision | `bf16=True` | forward/backward in bfloat16, optimizer state in float32 |

The loss for a language model is **cross-entropy over the next token**:
for each position, how surprised was the model by the token that actually
came next. `assistant_only_loss=True` masks the prompt positions so only
the answer tokens contribute. A loss of 1.0 means the model assigns the
true next token probability e⁻¹ ≈ 37% on average; 0.5 means ≈ 61%.
Watch it drop from ~1.5 to ~0.5 in CloudWatch during the job.

**Write:** the loop above on a synthetic `y = 3x + noise` and confirm the
loss falls. Then add gradient accumulation by hand. Twenty lines; it is
the best hour you can spend before the job runs.

---

## Level 5 — What a transformer layer does (enough to read the config)

Input: `(batch, seq, 4096)` for Llama-8B. Each of the 32 layers:

```
h = x + Attention(RMSNorm(x))        # tokens look at earlier tokens
x = h + MLP(RMSNorm(h))              # each token is transformed independently
```

**Attention** projects `x` to queries, keys, values (`q_proj`, `k_proj`,
`v_proj`, each an `nn.Linear`), scores every query against every earlier
key, weights the values by the softmaxed scores, projects back (`o_proj`).
The score matrix is `(seq, seq)` — for 8k tokens that is 64M entries *per
head per layer*, which is why attention memory grows with the square of
sequence length and why `attn_implementation="sdpa"` (a fused kernel that
never materialises the full matrix) matters.

**MLP**: `down_proj(silu(gate_proj(x)) * up_proj(x))` — 4096 → 14336 → 4096.
The MLPs hold most of the parameters.

**KV cache** (serving, not training): the keys and values of every earlier
token are kept so generating token *n+1* does not recompute *n* tokens of
attention. Per token for Llama-8B: 32 layers × 2 × 8 KV-heads × 128 dims ×
2 bytes = 128 KB. That number decides how many concurrent requests an
endpoint can hold — it is the `MAX_TOTAL_TOKENS` arithmetic in
`finsight/finetune/endpoint.py`.

---

## Level 6 — LoRA: why a 150 MB file can change an 8B model

A fine-tune changes every weight matrix `W` by some `ΔW`. LoRA's bet: `ΔW`
is low-rank, so write it as `B @ A` where `A` is `(r, d_in)` and `B` is
`(d_out, r)` with `r` tiny (16 in `train.py`).

```python
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False                     # frozen
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))   # zero: starts as identity
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale
```

For `q_proj` (4096×4096 = 16.8M params) the adapter is 4096×16 + 16×4096 =
131k params — 0.8%. Across the seven target modules in 32 layers it is
~42M trainable parameters against 8B frozen. That is the `[params]` line
`train.py` prints.

`B` starts at zero so the model is *unchanged* at step 0 and training moves
it away smoothly. `lora_alpha/r` is the scale; `alpha=2r` is the convention.

**QLoRA** = the same thing with `base` stored in 4-bit NF4 and dequantized
on the fly inside `forward`. The adapters stay bf16. That is
`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
bnb_4bit_compute_dtype=torch.bfloat16)` in `train.py`, line by line.

**Write:** wrap `TinyMLP.up` in `LoRALinear`, train only `A` and `B` on the
Level 4 task, confirm `base.weight` never changes.

---

## Level 7 — Reading the job while it runs

What the CloudWatch log of `finsight train` will show, and what each line means:

```
[lengths] n=927 min=560 p50=6630 p95=7829 max=8985 (max_length=8192)
[lengths] dropping 3 over-length example(s)
```
Real Llama token counts; the estimate in the README was chars/4.

```
[params] trainable=41,943,040 total=8,072,204,288 (0.52%)
```
LoRA working. If this says 100%, `peft_config` did not apply.

```
{'loss': 1.4123, 'grad_norm': 0.61, 'learning_rate': 1.9e-4, 'epoch': 0.09}
{'loss': 0.8817, 'grad_norm': 0.42, 'learning_rate': 1.7e-4, 'epoch': 0.43}
```
- `loss` should fall fast in the first 30 steps (the model learning the JSON
  shape and citation markers), then slowly. Flat from step 0 means the chat
  template didn't apply and the model sees raw JSON as the prompt.
- `grad_norm` above ~5 for many steps means the learning rate is too high.
- `learning_rate` follows the cosine schedule down to zero.

```
{'eval_loss': 0.71, 'epoch': 1.0}
{'eval_loss': 0.63, 'epoch': 2.0}
{'eval_loss': 0.66, 'epoch': 3.0}
```
Validation loss rising while training loss falls is **overfitting**; the
epoch-2 checkpoint is the one to keep. With 927 examples and r=16 this is
plausible at epoch 3 — which is why `save_strategy="epoch"` keeps checkpoints.

Perplexity = e^loss. eval_loss 0.63 → perplexity 1.9: the model is choosing
between roughly two tokens at each step of the answer. For a constrained
output format that is about right.

---

## Level 8 — Merge and serve (Phase 5 preview)

At inference an unmerged adapter costs an extra matmul per layer. Merging
folds it in:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, "s3-download/adapter")
merged = model.merge_and_unload()          # W += (B @ A) * scale, for every target module
merged.save_pretrained("llama-finsight-merged", safe_serialization=True)
```

`merge_and_unload` is literally the Level 6 forward, applied once to the
weights and the adapter modules removed. The output is a plain Llama
checkpoint (16 GB bf16) that vLLM or TensorRT-LLM loads with no PEFT
dependency. Note it must be merged into a **bf16** base, not the 4-bit one
it was trained against — the small mismatch is a known, accepted QLoRA
artefact.

Serving then is a different discipline: continuous batching, paged KV
cache, quantised weights (AWQ/GPTQ to 4-bit for real), speculative decoding.
vLLM does all of it; Triton wraps vLLM with a production request/response
contract. Both consume the merged `state_dict` you produced above.

---

## Reading order and time

| Level | Time | Do before |
|---|---|---|
| 1–2 tensors, autograd | 1 h | launching the job |
| 3–4 modules, the loop | 2 h (write the loop) | launching the job |
| 5–6 transformer, LoRA | 2 h (write LoRALinear) | reading the logs |
| 7 reading the run | 30 min | the job finishes |
| 8 merge and serve | 1 h | Phase 5 |

Local setup: `pip install torch --index-url https://download.pytorch.org/whl/cpu`
is enough for Levels 1–6 on this laptop (no GPU needed). Levels 7–8 happen
against the SageMaker job and its artifact.

Sources worth the time, in order: the official 60-minute blitz
(pytorch.org/tutorials), Karpathy's *Let's build GPT* (a transformer from
tensors, two hours), the LoRA paper (arXiv 2106.09685, §4 only), the QLoRA
paper (arXiv 2305.14314, §3 only).
