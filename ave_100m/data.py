"""Streaming & packed dataset pipelines for Ave 100M Pretraining and Reasoning SFT.

Every pipeline provides deterministic train / validation / test splits using
document hashing so validation and test splits never leak into training.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Iterator

import torch
from torch.utils.data import Dataset, IterableDataset

from .tokenizer import format_reasoning_chat


def _split_bucket(text: str) -> int:
    """Deterministic bucket in [0, 99] from document content."""
    h = hashlib.blake2b(text[:512].encode("utf-8", errors="ignore"), digest_size=2).digest()
    return int.from_bytes(h, "little") % 100


def _matches_split(text: str, split: str, val_pct: int = 1, test_pct: int = 1) -> bool:
    bucket = _split_bucket(text)
    if split == "test":
        return bucket < test_pct
    if split == "val":
        return test_pct <= bucket < (test_pct + val_pct)
    return bucket >= (test_pct + val_pct)


class PackedPretrainStream(IterableDataset):
    """Streams Hugging Face text corpora, splits into train/val/test, and packs
    token sequences into fixed-length `seq_len` blocks separated by EOS."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        dataset_name: str = "HuggingFaceFW/fineweb-edu",
        dataset_config: str | None = "sample-10BT",
        split: str = "train",
        seq_len: int = 1024,
        text_field: str = "text",
        skip_docs: int = 0,
        max_blocks: int | None = None,
        val_pct: int = 1,
        test_pct: int = 1,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.split = split
        self.seq_len = seq_len
        self.text_field = text_field
        self.skip_docs = skip_docs
        self.max_blocks = max_blocks
        self.val_pct = val_pct
        self.test_pct = test_pct

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        from datasets import load_dataset

        ds = load_dataset(
            self.dataset_name,
            self.dataset_config,
            split="train",
            streaming=True,
        )
        eos_id = self.tokenizer.eos_token_id
        buf: list[int] = []
        blocks_yielded = 0
        seen_docs = 0

        for row in ds:
            text = row.get(self.text_field, "")
            if not text or not isinstance(text, str):
                continue
            if not _matches_split(text, self.split, self.val_pct, self.test_pct):
                continue
            seen_docs += 1
            if seen_docs <= self.skip_docs:
                continue

            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                continue
            buf.extend(ids)
            if eos_id is not None:
                buf.append(eos_id)

            while len(buf) >= self.seq_len:
                chunk = buf[: self.seq_len]
                buf = buf[self.seq_len :]
                tensor = torch.tensor(chunk, dtype=torch.long)
                yield {"input_ids": tensor, "labels": tensor.clone()}
                blocks_yielded += 1
                if self.max_blocks is not None and blocks_yielded >= self.max_blocks:
                    return


def _extract_reasoning_example(row: dict[str, Any]) -> tuple[str, str, str] | None:
    """Normalize common open reasoning datasets into (prompt, thinking, answer).

    Supports:
    - OpenThoughts / DeepSeek-R1 style (`conversations` or `messages` with `<think>...</think>`)
    - GSM8K style (`question`, `answer` with `#### final`)
    - Generic (`prompt`/`instruction`, `thought`/`reasoning`, `response`/`output`)
    """
    # 1. OpenThoughts / ShareGPT / messages format
    convs = row.get("conversations") or row.get("messages")
    if isinstance(convs, list) and len(convs) >= 2:
        user_msg = ""
        asst_msg = ""
        for m in convs:
            role = (m.get("from") or m.get("role") or "").lower()
            content = m.get("value") or m.get("content") or ""
            if role in ("human", "user") and not user_msg:
                user_msg = content
            elif role in ("gpt", "assistant") and user_msg and not asst_msg:
                asst_msg = content
                break
        if user_msg and asst_msg:
            m_think = re.search(
                r"<(?:think|thought|begin_of_thought)>(.*?)</(?:think|thought|end_of_thought)>",
                asst_msg,
                flags=re.DOTALL | re.IGNORECASE,
            )
            if m_think:
                thinking = m_think.group(1).strip()
                answer = asst_msg[m_think.end() :].strip()
                answer = re.sub(
                    r"</?(?:solution|begin_of_solution|end_of_solution)>",
                    "",
                    answer,
                    flags=re.IGNORECASE,
                ).strip()
                return user_msg, thinking, answer
            return user_msg, "", asst_msg.strip()

    # 2. GSM8K format
    if "question" in row and "answer" in row:
        q = str(row["question"]).strip()
        a_full = str(row["answer"]).strip()
        if "####" in a_full:
            thought, final = a_full.split("####", 1)
            return q, thought.strip(), f"The final answer is {final.strip()}."
        return q, "", a_full

    # 3. Generic instruction / reasoning / response columns
    prompt = row.get("prompt") or row.get("instruction") or row.get("input") or ""
    thinking = row.get("thinking") or row.get("reasoning") or row.get("thought") or ""
    answer = row.get("response") or row.get("output") or row.get("solution") or ""
    if prompt and answer:
        return str(prompt), str(thinking), str(answer)
    return None


class ReasoningSFTStream(IterableDataset):
    """Streams open reasoning datasets, formats with `<think>...</think>`, and
    masks prompt tokens with `-100` so SFT loss trains only on reasoning + answer."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        dataset_name: str = "open-thoughts/OpenThoughts-114k",
        dataset_config: str | None = "default",
        split: str = "train",
        seq_len: int = 1024,
        max_samples: int | None = None,
        val_pct: int = 2,
        test_pct: int = 2,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.split = split
        self.seq_len = seq_len
        self.max_samples = max_samples
        self.val_pct = val_pct
        self.test_pct = test_pct

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        from datasets import load_dataset

        kwargs: dict[str, Any] = {"split": "train", "streaming": True}
        if self.dataset_config:
            ds = load_dataset(self.dataset_name, self.dataset_config, **kwargs)
        else:
            ds = load_dataset(self.dataset_name, **kwargs)

        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        yielded = 0

        for row in ds:
            extracted = _extract_reasoning_example(row)
            if extracted is None:
                continue
            user_prompt, thinking, answer = extracted
            if not _matches_split(user_prompt, self.split, self.val_pct, self.test_pct):
                continue

            prompt_str, completion_str = format_reasoning_chat(user_prompt, thinking, answer)
            prompt_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
            comp_ids = self.tokenizer.encode(completion_str, add_special_tokens=False)

            full_ids = (prompt_ids + comp_ids)[: self.seq_len]
            prompt_len = min(len(prompt_ids), self.seq_len)
            if prompt_len >= len(full_ids) - 1:
                continue

            labels = [-100] * prompt_len + full_ids[prompt_len:]
            pad_len = self.seq_len - len(full_ids)
            if pad_len > 0:
                full_ids = full_ids + [pad_id] * pad_len
                labels = labels + [-100] * pad_len

            yield {
                "input_ids": torch.tensor(full_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }
            yielded += 1
            if self.max_samples is not None and yielded >= self.max_samples:
                return


class SyntheticTokenDataset(Dataset):
    """Deterministic offline dataset for smoke tests and hardware benchmarks."""

    def __init__(
        self,
        *,
        vocab_size: int,
        seq_len: int,
        num_samples: int = 128,
        seed: int = 42,
        mask_prefix: int = 0,
    ) -> None:
        g = torch.Generator().manual_seed(seed)
        self.data = torch.randint(3, vocab_size, (num_samples, seq_len), generator=g, dtype=torch.long)
        self.mask_prefix = mask_prefix

    def __len__(self) -> int:
        return self.data.size(0)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        x = self.data[idx]
        y = x.clone()
        if self.mask_prefix > 0:
            y[: self.mask_prefix] = -100
        return {"input_ids": x, "labels": y}
