"""`paralelism` device & hardware setup helpers for Tesla M10 (4x8 GB Maxwell)."""

from __future__ import annotations

from typing import Sequence

import torch
from paralelism import ParalelDevice, paralel


def parse_gpu_ids(gpus: str | Sequence[int] | None) -> list[int] | str:
    if gpus is None or gpus == "all":
        return "all"
    if isinstance(gpus, str):
        parts = [p.strip() for p in gpus.split(",") if p.strip()]
        return [int(p) for p in parts]
    return [int(g) for g in gpus]


def create_paralel_device(
    *,
    gpus: str | Sequence[int] | None = "all",
    strategy: str = "pipeline",
    chunks: int | None = None,
    mixed_precision: str | None = None,
    verbose: bool = True,
) -> ParalelDevice:
    """Create and initialize a `paralelism` ParalelDevice.

    Defaults to `strategy="pipeline"` for Windows 4x8 GB Tesla M10 (layer
    sharding + concurrent GPipe micro-batch wavefronts without Windows `gloo`
    CPU-bounce overhead). Falls back cleanly to single GPU or CPU if fewer than
    2 CUDA GPUs are present.
    """
    n_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_cuda == 0:
        dev = paralel("cpu", strategy="auto")
        paralel.init(dev, verbose=verbose)
        return dev

    spec = parse_gpu_ids(gpus)
    if spec == "all":
        selected = list(range(n_cuda))
    else:
        selected = [i for i in spec if i < n_cuda] or [0]

    effective_strategy = strategy
    if len(selected) == 1 and strategy in ("pipeline", "fsdp", "ddp"):
        effective_strategy = "auto"

    pipe_chunks = chunks if chunks is not None else max(len(selected), 1)
    dev = paralel(
        selected,
        strategy=effective_strategy,
        chunks=pipe_chunks,
        mixed_precision=mixed_precision,
    )
    paralel.init(dev, verbose=verbose)
    return dev


def describe_hardware() -> dict[str, object]:
    """Inspect available CUDA devices and report Maxwell/M10 compatibility."""
    if not torch.cuda.is_available():
        return {"cuda": False, "count": 0, "gpus": []}

    gpus = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        gpus.append(
            {
                "index": i,
                "name": props.name,
                "vram_gb": round(props.total_memory / (1024**3), 2),
                "compute_cap": f"{props.major}.{props.minor}",
                "bf16_supported": bool(props.major >= 8),
            }
        )
    return {
        "cuda": True,
        "count": len(gpus),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpus": gpus,
    }
