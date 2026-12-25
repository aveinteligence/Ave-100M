"""Hugging Face Hub upload utilities for `aveai/Ave-100M`.

Never embeds tokens in code — reads `HF_TOKEN` from environment variables or
the local `huggingface-cli login` cache. Always asks for confirmation unless
`confirm=False` is explicitly passed by the user.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_HUB_REPO = "aveai/Ave-100M"

MODEL_CARD_TEMPLATE = """---
license: apache-2.0
tags:
  - moe
  - reasoning
  - pytorch
  - paralelism
  - ave-100m
---

# Ave 100M

**Ave 100M** is a DeepSeek-style Reasoning Mixture-of-Experts (MoE) language model trained from scratch on an NVIDIA Tesla M10 (4×8 GB Maxwell) using [`paralelism`](https://github.com/prankapple/paralelism).

## Variants in this Repository
- **`base/`**: Pretrained base MoE model (~100M active / ~351M total parameters, 1 shared + 12 routed experts, top-2), including FP32 `model.safetensors` and GGUF quantizations (`gguf/ave-100m-base-q8_0.gguf`, `gguf/ave-100m-base-q4_k_m.gguf`).
- **`instruct/`**: Reasoning SFT model trained for general chat and instruction-following with `<think>...</think>` chain-of-thought traces, including FP32 `model.safetensors` and GGUF quantizations (`gguf/ave-100m-instruct-q8_0.gguf`, `gguf/ave-100m-instruct-q4_k_m.gguf`).

## Architecture
- `d_model`: 768, `n_layers`: 12, GQA (`12` Q heads / `4` KV heads), RoPE, RMSNorm, SwiGLU
- MoE: 1 shared expert (`d_ff=1024`) + 12 routed experts (`d_ff=768`, `top_k=2`) with aux-loss-free dynamic router bias balancing
- Context length: 1024 tokens
- Tokenizer: 32K vocab extended with `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<|pad|>`
"""


def get_hf_token() -> str | None:
    """Resolve Hugging Face token strictly from environment (or HF CLI cache if None)."""
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def push_variant_to_hub(
    local_dir: str | Path,
    *,
    variant: str,
    repo_id: str = DEFAULT_HUB_REPO,
    revision: str = "main",
    path_in_repo: str | None = None,
    confirm: bool = True,
) -> str:
    """Upload a `base` or `instruct` exported model folder to `aveai/Ave-100M`.

    By default, `base` uploads to `base/` and `instruct` uploads to `instruct/`
    on `repo_id` so both models coexist cleanly in `https://huggingface.co/aveai/Ave-100M`.
    """
    from huggingface_hub import HfApi

    local_path = Path(local_dir)
    if not local_path.exists():
        raise FileNotFoundError(f"Export directory does not exist: {local_path}")

    subfolder = path_in_repo if path_in_repo is not None else variant
    token = get_hf_token()

    if confirm:
        ans = input(
            f"[Ave-100M] Upload '{local_path}' to https://huggingface.co/{repo_id} "
            f"(path='{subfolder}', revision='{revision}')? [y/N]: "
        ).strip().lower()
        if ans not in ("y", "yes"):
            print("Upload cancelled by user.")
            return ""

    api = HfApi(token=token)
    # Create repo as private only if it does not already exist; existing repos keep their visibility.
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)

    commit_url = api.upload_folder(
        folder_path=str(local_path),
        repo_id=repo_id,
        path_in_repo=subfolder,
        revision=revision,
        commit_message=f"Upload Ave 100M ({variant})",
    )

    # Ensure top-level README.md documents both base/ and instruct/ variants.
    api.upload_file(
        path_or_fileobj=MODEL_CARD_TEMPLATE.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        revision=revision,
        commit_message="Update Ave 100M model card",
    )

    print(f"Uploaded Ave 100M ({variant}) -> https://huggingface.co/{repo_id}/tree/{revision}/{subfolder}")
    return str(commit_url)
