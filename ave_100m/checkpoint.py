"""Rolling local checkpointing, resume, and clean base/instruct export."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
from paralelism import paralel

from .config import AveConfig
from .model import AveForCausalLM


def _clean_state_dict(model: AveForCausalLM) -> dict[str, torch.Tensor]:
    """Collect a clean CPU state_dict regardless of `paralelism` strategy."""
    raw = model.state_dict()
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        key = k[7:] if k.startswith("module.") else k
        cleaned[key] = v.detach().cpu()
    return cleaned


def save_training_checkpoint(
    checkpoint_dir: str | Path,
    *,
    model: AveForCausalLM,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    step: int,
    tokens_seen: int,
    stage: str,
    best_val_loss: float,
    keep_last: int = 3,
) -> Path:
    """Save a resumable training checkpoint and maintain `latest.pt` + rolling cleanup."""
    if not paralel.is_main_process():
        return Path(checkpoint_dir)

    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"step_{step:07d}.pt"
    tmp_path = ckpt_dir / f"step_{step:07d}.pt.tmp"

    payload: dict[str, Any] = {
        "stage": stage,
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "config": model.config.to_dict(),
        "model_state_dict": _clean_state_dict(model),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
    }
    # Atomic write via temporary file to protect against crashes or full disks.
    torch.save(payload, tmp_path)
    tmp_path.replace(ckpt_path)

    latest_path = ckpt_dir / "latest.pt"
    shutil.copy2(ckpt_path, latest_path)

    if keep_last > 0:
        existing = sorted(ckpt_dir.glob("step_*.pt"))
        for old in existing[:-keep_last]:
            try:
                old.unlink()
            except OSError:
                pass

    return ckpt_path


def load_training_checkpoint(
    checkpoint_path: str | Path,
    *,
    model: AveForCausalLM,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, Any]:
    """Load model weights (and optionally optimizer/scaler state) from a checkpoint."""
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return {
        "step": int(ckpt.get("step", 0)),
        "tokens_seen": int(ckpt.get("tokens_seen", 0)),
        "best_val_loss": float(ckpt.get("best_val_loss", float("inf"))),
        "stage": ckpt.get("stage", "base"),
    }


def export_model_bundle(
    model: AveForCausalLM,
    output_dir: str | Path,
    *,
    variant: str,
    tokenizer: Any | None = None,
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Export a clean inference/Hub-ready bundle (weights, config, tokenizer, metrics)."""
    out = Path(output_dir)
    if not paralel.is_main_process():
        return out

    out.mkdir(parents=True, exist_ok=True)
    model.config.save_json(out / "config.json")

    state_dict = _clean_state_dict(model)
    try:
        from safetensors.torch import save_file as save_safetensors

        save_safetensors(state_dict, str(out / "model.safetensors"))
    except ImportError:
        torch.save(state_dict, out / "pytorch_model.bin")

    if tokenizer is not None:
        tokenizer.save_pretrained(str(out))

    meta = {
        "variant": variant,
        "parameter_counts": model.parameter_counts(),
        "metrics": metrics or {},
    }
    with (out / "ave_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return out


def load_exported_model(bundle_dir: str | Path) -> AveForCausalLM:
    """Reload an exported Ave 100M bundle (safetensors or pytorch_model.bin)."""
    bundle = Path(bundle_dir)
    config = AveConfig.load_json(bundle / "config.json")
    model = AveForCausalLM(config)

    st_path = bundle / "model.safetensors"
    pt_path = bundle / "pytorch_model.bin"
    if st_path.exists():
        from safetensors.torch import load_file as load_safetensors

        state = load_safetensors(str(st_path), device="cpu")
    elif pt_path.exists():
        state = torch.load(pt_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin found in {bundle}")

    model.load_state_dict(state, strict=True)
    return model
