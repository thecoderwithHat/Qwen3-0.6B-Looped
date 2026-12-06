#!/usr/bin/env python3
"""Compare base and loop-attention Qwen3-0.6B on HumanEval pass@1."""

import argparse
import json
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any


DEFAULT_BASE_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_LOOP_CHECKPOINT = Path(__file__).with_name(
    "Qwen3-0.6B-Looped-Run2-Final.bin"
)
DEFAULT_DATASET = "openai/openai_humaneval"
DEFAULT_DOCKER_IMAGE = "python:3.11-slim"

_SANDBOX_RUNNER = r"""
import json
import sys
payload = json.load(sys.stdin)
source = (
    payload["prompt"]
    + payload["completion"]
    + "\n"
    + payload["test"]
    + "\ncheck("
    + payload["entry_point"]
    + ")"
)
try:
    exec(source, {})
except BaseException as exc:
    print(json.dumps({"passed": False, "error": repr(exc)}))
else:
    print(json.dumps({"passed": True, "error": None}))
"""


def build_sandbox_command(image: str, container_name: str) -> list[str]:
    """Build the isolated Docker invocation used for one HumanEval problem."""
    return [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--name",
        container_name,
        "--interactive",
        "--network=none",
        "--read-only",
        "--memory=512m",
        "--cpus=1",
        "--pids-limit=32",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=64m,uid=65534,gid=65534",
        image,
        "python",
        "-I",
        "-c",
        _SANDBOX_RUNNER,
    ]


def make_problem_payload(problem: dict[str, Any], completion: str) -> dict[str, str]:
    required = ("prompt", "test", "entry_point")
    missing = [field for field in required if field not in problem]
    if missing:
        raise ValueError(f"HumanEval problem is missing fields: {', '.join(missing)}")
    if not isinstance(problem["entry_point"], str) or not problem["entry_point"].isidentifier():
        raise ValueError("HumanEval entry_point must be a valid Python identifier.")
    return {
        "prompt": problem["prompt"],
        "completion": completion,
        "test": problem["test"],
        "entry_point": problem["entry_point"],
    }


def _parse_sandbox_result(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        try:
            result = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict) and isinstance(result.get("passed"), bool):
            return result
    return {
        "passed": False,
        "error": "Sandbox exited without returning a valid test result.",
    }


def run_problem_in_sandbox(
    problem: dict[str, Any],
    completion: str,
    image: str,
    timeout: int,
) -> dict[str, Any]:
    payload = make_problem_payload(problem, completion)
    container_name = f"humaneval-{uuid.uuid4().hex}"
    try:
        result = subprocess.run(
            build_sandbox_command(image, container_name),
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        try:
            cleanup = subprocess.run(
                ["docker", "rm", "--force", container_name],
                text=True,
                capture_output=True,
                timeout=10,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Timed-out Docker sandbox could not be removed.") from exc
        if cleanup.returncode != 0:
            message = (cleanup.stderr or cleanup.stdout).strip()
            if "no such container" not in message.lower():
                raise RuntimeError(
                    f"Timed-out Docker sandbox could not be removed: {message}"
                )
        return {"passed": False, "error": f"Execution exceeded {timeout}s."}
    except OSError as exc:
        raise RuntimeError(f"Could not start Docker for isolated execution: {exc}") from exc

    if result.returncode in (125, 126, 127):
        message = (result.stderr or result.stdout).strip()
        raise RuntimeError(
            f"Docker sandbox failed with exit code {result.returncode}: "
            f"{message[-2000:]}"
        )
    if result.returncode != 0:
        message = (result.stderr or result.stdout).strip()
        return {
            "passed": False,
            "error": message[-2000:] or f"Sandbox exited with code {result.returncode}.",
        }
    parsed = _parse_sandbox_result(result.stdout)
    if parsed.get("error"):
        parsed["error"] = str(parsed["error"])[:2000]
    return parsed


def ensure_docker_available(image: str) -> None:
    try:
        result = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(
            "Docker is required to safely execute HumanEval completions."
        ) from exc
    if result.returncode != 0:
        message = (result.stderr or result.stdout).strip()
        raise RuntimeError(
            "Docker is required to safely execute HumanEval completions; "
            f"the Docker daemon is unavailable: {message}"
        )
    try:
        image_result = subprocess.run(
            ["docker", "image", "inspect", image],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Timed out checking for Docker image {image!r}.") from exc
    if image_result.returncode != 0:
        raise RuntimeError(
            f"Docker image {image!r} is not available locally. "
            f"Pull it before running the benchmark: docker pull {image}"
        )


def load_humaneval(dataset_id: str, limit: int | None) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install the project requirements to load HumanEval.") from exc

    rows = list(load_dataset(dataset_id, split="test"))
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise RuntimeError(f"HumanEval dataset {dataset_id!r} contains no problems.")
    return rows


def _select_device(torch: Any, requested: str) -> Any:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _load_base_model(model_id: str, device: Any, dtype: Any) -> Any:
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
    ).to(device).eval()


def _load_loop_model(
    model_id: str, checkpoint: Path, device: Any, dtype: Any
) -> Any:
    import torch
    from modeling_qwen_loop import Qwen3LoopForCausalLM

    model = Qwen3LoopForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
    )
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict):
        raise RuntimeError(f"Checkpoint {checkpoint} does not contain a state dict.")
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def _generate_base(
    model: Any, tokenizer: Any, prompt: str, device: Any, max_new_tokens: int
) -> str:
    import torch

    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(
        generated[0, input_ids.shape[1] :], skip_special_tokens=True
    )


def _generate_loop_active(
    model: Any, tokenizer: Any, prompt: str, device: Any, max_new_tokens: int
) -> str:
    import torch

    encoded = tokenizer(prompt, return_tensors="pt")
    generated = encoded["input_ids"].to(device)
    prompt_length = generated.shape[1]
    eos_token_id = tokenizer.eos_token_id
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            outputs = model(input_ids=generated, use_cache=False)
            next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat((generated, next_token), dim=-1)
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break
    return tokenizer.decode(
        generated[0, prompt_length:], skip_special_tokens=True
    )


def _append_result(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(row, ensure_ascii=False) + "\n")
        output.flush()


def evaluate_model(
    name: str,
    model: Any,
    tokenizer: Any,
    problems: list[dict[str, Any]],
    device: Any,
    args: argparse.Namespace,
) -> tuple[int, int]:
    generate = _generate_base if name == "base" else _generate_loop_active
    passed = 0
    for index, problem in enumerate(problems, start=1):
        completion = generate(
            model, tokenizer, problem["prompt"], device, args.max_new_tokens
        )
        result = run_problem_in_sandbox(
            problem, completion, args.docker_image, args.execution_timeout
        )
        passed += int(result["passed"])
        _append_result(
            args.results,
            {
                "record_type": "result",
                "model": name,
                "task_id": problem["task_id"],
                "passed": result["passed"],
                "error": result.get("error"),
                "completion": completion,
            },
        )
        print(
            f"{name}: {index}/{len(problems)} "
            f"{problem['task_id']} {'PASS' if result['passed'] else 'FAIL'}",
            flush=True,
        )
    return passed, len(problems)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare base and loop-attention models on HumanEval pass@1."
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--loop-checkpoint", type=Path, default=DEFAULT_LOOP_CHECKPOINT)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--execution-timeout", type=int, default=5)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N problems.")
    parser.add_argument("--results", type=Path, default=Path("humaneval_results.jsonl"))
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")
    if args.execution_timeout < 1:
        parser.error("--execution-timeout must be positive.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    return args


def main() -> int:
    args = _parse_args()
    try:
        ensure_docker_available(args.docker_image)
        problems = load_humaneval(args.dataset, args.limit)
        import torch
        from transformers import AutoTokenizer

        device = _select_device(torch, args.device)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(
            args.base_model
        )
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text("", encoding="utf-8")
        _append_result(
            args.results,
            {
                "record_type": "metadata",
                "dataset": args.dataset,
                "base_model": args.base_model,
                "loop_checkpoint": str(args.loop_checkpoint),
                "max_new_tokens": args.max_new_tokens,
                "generation": "greedy",
                "loop_decoding": "full-prefix use_cache=False",
                "execution": "Docker isolated; one container per completion",
                "problem_count": len(problems),
            },
        )

        base_model = _load_base_model(args.base_model, device, dtype)
        base_passed, total = evaluate_model(
            "base", base_model, tokenizer, problems, device, args
        )
        del base_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        loop_model = _load_loop_model(
            args.base_model, args.loop_checkpoint, device, dtype
        )
        loop_passed, loop_total = evaluate_model(
            "loop", loop_model, tokenizer, problems, device, args
        )
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"HumanEval benchmark failed: {exc}", file=sys.stderr)
        return 1

    print(f"\nHumanEval pass@1 ({total} problems)")
    print(f"Base Qwen3-0.6B: {base_passed}/{total} = {base_passed / total:.4f}")
    print(
        f"Loop attention:  {loop_passed}/{loop_total} = "
        f"{loop_passed / loop_total:.4f}"
    )
    print(f"Per-problem results: {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
