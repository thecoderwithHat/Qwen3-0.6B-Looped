---
license: mit
language:
- en
base_model:
- Qwen/Qwen3-0.6B
tags:
- loop-attention
- qwen3
- pytorch
- causal-lm
model_name: Qwen3-0.6B-Looped
---

# Open-Source Training/Implementation of Loop Attention for Qwen3-0.6B

Hello world! I’m **thecoderwithHat**. I wanted to share an open-source methodology for implementing loop attention in Qwen3-0.6B. Rather than only sharing the weights, I’ve also included the training script for Qwen’s architecture.

I hope you enjoy! 

This model implements **Loop Attention** on top of Qwen3-0.6B, a novel architecture that performs two forward passes through the attention mechanism:

This is a custom implementation of **Loop Attention** applied to the Qwen3-0.6B architecture.
It features a novel gating mechanism that dynamically mixes global context (from a first pass) with local windowed attention (in a second pass), aiming to improve generation coherence and context usage.

**Author:** [thecoderwithHat](https://github.com/thecoderwithHat)  
**Repository:** `thecoderwithHat/Qwen3-0.6B-Looped`  
**Base Model:** [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)

## Model Details

- **Architecture:** Qwen3 with Loop Attention Wrapper
- **Run:** Denotes the training run / what specifically we tried doing different.
- **Parameter Count:** ~0.6B (Base) + ~58k (Gates)
- **Trained on:** WikiText-2

### Run 1 (Notes)
For **Run 1**, I started with the following parameters:
- **Context Length:** Trained with **512** context.

### Run 2 Experiments (Notes)
For **Run 2**, we attempted the following changes:
- **Context Length:** Retrained with **1024** context (vs 512 in Run 1).
- **Layer Norms:** Unfrozen layer norms during training (in hope that features are more stable).

## Results

| Model | Validation Loss | Perplexity (PPL) |
| :--- | :---: | :---: |
| Baseline Qwen3-0.6B | 3.7274 | 41.57 |
| Loop Run1 (Epoch 3) | 3.5549 | 35.01 |
| Loop Run2 (Epoch 1) | 3.6434 | 38.22 |
| Loop Run2 (Epoch 2) | 3.5936 | 36.37 |
| Loop Run2 (Epoch 3) | 3.5642 | 35.31 |



## 🚀 Easy Inference

You can load this model directly using `transformers`.
**Note:** `trust_remote_code=True` is required because this model uses a custom architecture (`Qwen3LoopForCausalLM`).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "thecoderwithHat/Qwen3-0.6B-Looped"

print("Loading model...")
# trust_remote_code=True is essential for the custom architecture
model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    trust_remote_code=True, 
    torch_dtype=torch.float16,
    device_map="auto"
)

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

# Prompt
prompt = "The future of artificial intelligence is"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

# Generate
# use_cache=False is RECOMMENDED for Loop Attention to fully activate its mixing logic during generation
print("Generating...")
with torch.no_grad():
    outputs = model.generate(
        **inputs, 
        max_new_tokens=100, 
        do_sample=True, 
        temperature=0.7,
        use_cache=False 
    )

print("-" * 20)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
print("-" * 20)
```

## How it Works

The model performs two passes for each forward step (during training or non-cached generation):
1.  **Global Pass:** Standard full attention.
2.  **Local/Mix Pass:** A gated combination of the cached global context and a local sliding window attention.

The gate starts initialized to prioritize global attention (bias +5.0) to prevent initialization shock, gradually learning to utilize local context.

## Files

- `Qwen3-0.6B-Looped-Run2-Final.bin`: The main model weights.
- `modeling_qwen_loop.py`: The custom model code.
- `pytorch_model.bin.index.json`: Maps the custom weight file for seamless loading.

## Todo:

1. Keep working on the math, to see if I can improve the training
2. Sleep?

## HumanEval Benchmark

`humaneval_eval.py` compares the base Qwen3-0.6B model against
`Qwen3-0.6B-Looped-Run2-Final.bin` using greedy generation and pass@1 on the
standard HumanEval test split:

```powershell
.\.venv\Scripts\python.exe humaneval_eval.py --device cuda --results humaneval_results.jsonl
```

The loop model is decoded with `use_cache=False` and a full-prefix recomputation
for every token so its loop-attention path is active. The base model uses normal
cached generation. Both models use the same prompts and generation limit
(256 new tokens by default).

Generated solutions run in individual Docker containers with networking
disabled, a read-only root filesystem, resource limits, and a per-test timeout.
Docker Engine and the configured image (`python:3.11-slim` by default) are
required. If needed, pull the image first with `docker pull python:3.11-slim`.
The HumanEval dataset is loaded through `datasets`. Use `--limit N` for a small
end-to-end check. Per-problem completions, outcomes, and protocol metadata are
written as JSON Lines to the results path.

### Results

| Model | Passed | Pass@1 |
| --- | ---: | ---: |
| Base Qwen3-0.6B | 5/164 | 3.05% |
| Loop attention final checkpoint | 11/164 | 6.71% |

```mermaid
xychart-beta
    title "HumanEval pass@1 (greedy)"
    x-axis ["Base Qwen3-0.6B", "Loop checkpoint"]
    y-axis "Pass rate (%)" 0 --> 8
    bar [3.05, 6.71]
```

Under this deterministic protocol, the loop checkpoint passed six more
problems (+3.66 percentage points, about 2.2x the baseline rate). One loop
completion (`HumanEval/80`) exceeded the 5-second execution timeout and also
failed a 20-second isolated recheck, so it was counted as incorrect. These
results are from one greedy completion per problem; they are descriptive, not a
statistical estimate for sampled generation. The comparison is against the
trained final checkpoint, so it does not isolate loop attention from other
checkpoint training effects.

## ARC-Challenge Benchmark

Run the full ARC-Challenge test split with the project virtual environment:

```powershell
.\.venv\Scripts\python.exe arc_challenge_eval.py --device cuda --results arc_challenge_results.jsonl
```

The evaluator uses `allenai/ai2_arc` with the `ARC-Challenge` configuration
(1,172 test questions). Each prompt includes the question and all labeled
choices. It ranks answer texts by summed token log-likelihood; both models use
the same scoring protocol, and the loop model runs with `use_cache=False` to
activate loop attention. Per-question predictions and choice scores are saved
to `arc_challenge_results.jsonl`.

### Results

| Model | Correct | Accuracy |
| --- | ---: | ---: |
| Base Qwen3-0.6B | 419/1172 | 35.75% |
| Loop attention final checkpoint | 423/1172 | 36.09% |

```mermaid
xychart-beta
    title "ARC-Challenge accuracy"
    x-axis ["Base Qwen3-0.6B", "Loop checkpoint"]
    y-axis "Accuracy (%)" 0 --> 40
    bar [35.75, 36.09]
```

The loop checkpoint answered four more questions correctly (+0.34 percentage
points). This is a small, single-run difference, not evidence of statistical
significance or an isolated causal effect of loop attention; the comparison is
against the trained final checkpoint.

