"""Configuration dataclass for Ave 100M Reasoning MoE."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class AveConfig:
    """Architecture configuration for Ave 100M (DeepSeek-style MoE).

    Default values yield ~100M active parameters (~90M non-embedding active,
    ~114M including lm_head) and ~351M total parameters across 1 shared expert
    + 12 routed experts (top-2 active) over 12 Transformer-MoE layers.
    """

    model_name: str = "Ave-100M"
    vocab_size: int = 32064  # 32K base vocab + special tokens, padded to multiple of 64
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4  # GQA 3:1
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6

    # DeepSeek-style MoE FFN
    d_ff_shared: int = 1024
    d_ff_expert: int = 768
    n_routed_experts: int = 12
    top_k: int = 2
    router_bias_lr: float = 1e-3  # Aux-loss-free dynamic router bias update rate

    # Regularization & memory
    dropout: float = 0.0
    gradient_checkpointing: bool = True

    # Special token IDs (updated dynamically when tokenizer loads)
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    im_start_token_id: int = 32000
    im_end_token_id: int = 32001
    think_start_token_id: int = 32002
    think_end_token_id: int = 32003

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        return self.d_model // self.n_heads

    @classmethod
    def smoke_test(cls) -> "AveConfig":
        """Small config for fast smoke-testing on low-VRAM GPUs (e.g., 2 GB Quadro P620)."""
        return cls(
            model_name="Ave-100M-smoke",
            vocab_size=32064,
            d_model=192,
            n_layers=4,
            n_heads=6,
            n_kv_heads=2,
            max_seq_len=256,
            d_ff_shared=256,
            d_ff_expert=192,
            n_routed_experts=4,
            top_k=2,
            gradient_checkpointing=False,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path: str | Path) -> "AveConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)
