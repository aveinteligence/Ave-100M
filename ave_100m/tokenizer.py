"""Tokenizer utilities for Ave 100M.

Reuses a compact 32K-vocab tokenizer (default: TinyLlama/TinyLlama-1.1B-Chat-v1.0
SentencePiece 32K vocab) and adds Ave 100M chat & reasoning special tokens:
  <|im_start|>, <|im_end|>, <think>, </think>, <|pad|>
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import AveConfig

DEFAULT_BASE_TOKENIZER = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

SPECIAL_TOKENS = {
    "pad_token": "<|pad|>",
    "additional_special_tokens": [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
    ],
}


def load_ave_tokenizer(
    source: str | Path = DEFAULT_BASE_TOKENIZER,
    *,
    cache_dir: str | Path | None = None,
) -> Any:
    """Load and configure the Ave 100M tokenizer with reasoning/chat tokens."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(source), cache_dir=cache_dir, use_fast=True)
    tok.add_special_tokens(SPECIAL_TOKENS)
    return tok


def sync_config_with_tokenizer(config: AveConfig, tokenizer: Any) -> AveConfig:
    """Align vocab_size (padded to multiple of 64) and special token IDs."""
    raw_vocab = len(tokenizer)
    padded_vocab = ((raw_vocab + 63) // 64) * 64
    config.vocab_size = padded_vocab
    config.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    config.bos_token_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 1
    config.eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2
    config.im_start_token_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    config.im_end_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    config.think_start_token_id = tokenizer.convert_tokens_to_ids("<think>")
    config.think_end_token_id = tokenizer.convert_tokens_to_ids("</think>")
    return config


def format_reasoning_chat(
    user_prompt: str,
    thinking: str | None = None,
    answer: str | None = None,
    *,
    system_prompt: str = "You are Ave, a helpful reasoning assistant. Think step by step inside <think>...</think> before answering.",
) -> tuple[str, str]:
    """Return (prompt_part, assistant_completion_part) for SFT masking or inference."""
    prompt = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    if answer is None:
        return prompt, ""
    if thinking:
        completion = f"<think>\n{thinking.strip()}\n</think>\n{answer.strip()}<|im_end|>"
    else:
        completion = f"<think>\n</think>\n{answer.strip()}<|im_end|>"
    return prompt, completion
