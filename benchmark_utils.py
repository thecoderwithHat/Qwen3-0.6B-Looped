"""Shared model and output helpers for benchmark scripts."""

from pathlib import Path
from typing import Any


DEFAULT_BASE_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_LOOP_CHECKPOINT = Path(__file__).with_name(
    "Qwen3-0.6B-Looped-Run2-Final.bin"
)


def select_device(torch: Any, requested: str) -> Any:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def load_base_model(model_id: str, device: Any, dtype: Any) -> Any:
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
    ).to(device).eval()


def load_loop_model(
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


def append_result(path: Path, row: dict[str, Any]) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(row, ensure_ascii=False) + "\n")
        output.flush()
