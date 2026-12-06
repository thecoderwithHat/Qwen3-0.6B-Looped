#!/usr/bin/env python3
"""Compare base and loop-attention Qwen3-0.6B on ARC-Challenge accuracy."""

import argparse
import sys
from pathlib import Path
from typing import Any

from benchmark_utils import (
    DEFAULT_BASE_MODEL,
    DEFAULT_LOOP_CHECKPOINT,
    append_result,
    load_base_model,
    load_loop_model,
    select_device,
)


DEFAULT_DATASET = "allenai/ai2_arc"
DEFAULT_CONFIG = "ARC-Challenge"


def load_arc_examples(
    dataset_id: str, config: str, limit: int | None
) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install the project requirements to load ARC-Challenge.") from exc

    examples = list(load_dataset(dataset_id, config, split="test"))
    if limit is not None:
        examples = examples[:limit]
    if not examples:
        raise RuntimeError(f"Dataset {dataset_id!r}/{config!r} contains no examples.")
    return examples


def format_arc_example(
    example: dict[str, Any],
) -> tuple[str, list[tuple[str, str]], str]:
    required = ("question", "choices", "answerKey")
    missing = [field for field in required if field not in example]
    if missing:
        raise ValueError(f"ARC example is missing fields: {', '.join(missing)}")

    choices = example["choices"]
    if not isinstance(choices, dict):
        raise ValueError("ARC choices must be a mapping with label and text lists.")
    labels = choices.get("label")
    texts = choices.get("text")
    if (
        not isinstance(labels, list)
        or not isinstance(texts, list)
        or not labels
        or len(labels) != len(texts)
    ):
        raise ValueError("ARC choices must contain equally sized, non-empty label/text lists.")
    if any(not isinstance(label, str) or not label for label in labels):
        raise ValueError("ARC choice labels must be non-empty strings.")
    if any(not isinstance(text, str) or not text for text in texts):
        raise ValueError("ARC choice texts must be non-empty strings.")
    if len(set(labels)) != len(labels):
        raise ValueError("ARC choice labels must be unique.")

    answer_key = example["answerKey"]
    if not isinstance(answer_key, str) or answer_key not in labels:
        raise ValueError(f"ARC answerKey {answer_key!r} is not a listed choice label.")

    prompt = (
        f"Question: {example['question']}\n"
        + "\n".join(f"{label}. {text}" for label, text in zip(labels, texts))
        + "\nAnswer:\n"
    )
    return prompt, list(zip(labels, texts)), answer_key


def score_answer_text(
    model: Any,
    tokenizer: Any,
    prompt: str,
    answer_text: str,
    device: Any,
) -> float:
    import torch

    context_ids = tokenizer(
        prompt, return_tensors="pt", add_special_tokens=False
    )["input_ids"]
    full_ids = tokenizer(
        prompt + answer_text, return_tensors="pt", add_special_tokens=False
    )["input_ids"]
    if context_ids.shape[1] == 0:
        raise ValueError("ARC prompt tokenized to an empty sequence.")

    shared_prefix = 0
    max_prefix = min(context_ids.shape[1], full_ids.shape[1])
    while (
        shared_prefix < max_prefix
        and context_ids[0, shared_prefix].item() == full_ids[0, shared_prefix].item()
    ):
        shared_prefix += 1
    if shared_prefix == 0 or shared_prefix >= full_ids.shape[1]:
        raise ValueError("Could not identify answer-text tokens after the ARC prompt.")

    input_ids = full_ids.to(device)
    with torch.inference_mode():
        outputs = model(input_ids=input_ids, use_cache=False)

    targets = input_ids[0, shared_prefix:]
    token_logits = outputs.logits[0, shared_prefix - 1 : -1, :].float()
    if token_logits.shape[0] != targets.shape[0]:
        raise RuntimeError("ARC answer tokens and prediction logits are misaligned.")
    token_log_probs = torch.log_softmax(token_logits, dim=-1)
    return token_log_probs.gather(1, targets.unsqueeze(1)).sum().item()


def score_arc_example(
    model: Any, tokenizer: Any, example: dict[str, Any], device: Any
) -> dict[str, Any]:
    prompt, choices, answer_key = format_arc_example(example)
    scores = {
        label: score_answer_text(model, tokenizer, prompt, text, device)
        for label, text in choices
    }
    prediction = max(scores, key=scores.__getitem__)
    return {
        "id": example.get("id"),
        "prediction": prediction,
        "answer_key": answer_key,
        "correct": prediction == answer_key,
        "choice_scores": scores,
    }


def evaluate_model(
    name: str,
    model: Any,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    device: Any,
    results_path: Path,
) -> tuple[int, int]:
    correct = 0
    for index, example in enumerate(examples, start=1):
        result = score_arc_example(model, tokenizer, example, device)
        correct += int(result["correct"])
        append_result(
            results_path,
            {
                "record_type": "result",
                "model": name,
                **result,
            },
        )
        if index % 100 == 0 or index == len(examples):
            print(f"{name}: {index}/{len(examples)} examples", flush=True)
    return correct, len(examples)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare base and loop-attention models on ARC-Challenge."
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--loop-checkpoint", type=Path, default=DEFAULT_LOOP_CHECKPOINT)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N examples.")
    parser.add_argument(
        "--results", type=Path, default=Path("arc_challenge_results.jsonl")
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    return args


def main() -> int:
    args = parse_args()
    try:
        examples = load_arc_examples(args.dataset, args.config, args.limit)
        import torch
        from transformers import AutoTokenizer

        device = select_device(torch, args.device)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text("", encoding="utf-8")
        append_result(
            args.results,
            {
                "record_type": "metadata",
                "dataset": args.dataset,
                "config": args.config,
                "split": "test",
                "base_model": args.base_model,
                "loop_checkpoint": str(args.loop_checkpoint),
                "scoring": "sum token log-likelihood of full answer text",
                "loop_forward": "use_cache=False",
                "example_count": len(examples),
            },
        )

        base_model = load_base_model(args.base_model, device, dtype)
        base_correct, total = evaluate_model(
            "base", base_model, tokenizer, examples, device, args.results
        )
        del base_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        loop_model = load_loop_model(
            args.base_model, args.loop_checkpoint, device, dtype
        )
        loop_correct, loop_total = evaluate_model(
            "loop", loop_model, tokenizer, examples, device, args.results
        )
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"ARC-Challenge benchmark failed: {exc}", file=sys.stderr)
        return 1

    print(f"\nARC-Challenge accuracy ({total} examples)")
    print(
        f"Base Qwen3-0.6B: {base_correct}/{total} = "
        f"{base_correct / total:.4f}"
    )
    print(
        f"Loop attention:  {loop_correct}/{loop_total} = "
        f"{loop_correct / loop_total:.4f}"
    )
    print(f"Per-example results: {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
