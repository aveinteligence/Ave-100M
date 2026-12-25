"""Evaluate Ave 100M: held-out perplexity + GSM8K reasoning accuracy."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch
from paralelism import paralel
from torch.utils.data import DataLoader

from ave_100m.checkpoint import load_exported_model
from ave_100m.data import PackedPretrainStream
from ave_100m.parallel import create_paralel_device
from ave_100m.tokenizer import DEFAULT_BASE_TOKENIZER, format_reasoning_chat, load_ave_tokenizer
from ave_100m.trainer import evaluate_loader


def _extract_last_number(text: str) -> str | None:
    matches = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", text)
    if not matches:
        return None
    return matches[-1].replace(",", "")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Ave 100M perplexity & GSM8K reasoning")
    p.add_argument("--model-dir", type=Path, default=Path("exports/instruct"))
    p.add_argument("--gpus", default="all")
    p.add_argument("--strategy", default="pipeline", choices=["pipeline", "fsdp", "ddp", "data", "auto"])
    p.add_argument("--ppl-batches", type=int, default=20, help="Number of test batches for perplexity")
    p.add_argument("--gsm8k-samples", type=int, default=20, help="Number of GSM8K test questions to score")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--skip-ppl", action="store_true")
    p.add_argument("--skip-gsm8k", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = create_paralel_device(gpus=args.gpus, strategy=args.strategy, verbose=True)

    model = load_exported_model(args.model_dir)
    model.set_gradient_checkpointing(False)
    model.to(device)
    model.eval()

    tok_src = str(args.model_dir) if (args.model_dir / "tokenizer.json").exists() else DEFAULT_BASE_TOKENIZER
    tokenizer = load_ave_tokenizer(tok_src)

    if not args.skip_ppl:
        test_ds = PackedPretrainStream(
            tokenizer,
            split="test",
            seq_len=model.config.max_seq_len,
            max_blocks=args.ppl_batches * 4,
        )
        test_loader = DataLoader(test_ds, batch_size=4)
        res = evaluate_loader(model, test_loader, max_batches=args.ppl_batches, use_amp=True, is_cuda=device.is_cuda)
        print(f"[test perplexity] loss={res['loss']:.4f} | ppl={res['perplexity']:.2f} ({res['batches']} batches)")

    if not args.skip_gsm8k and args.gsm8k_samples > 0:
        from datasets import load_dataset

        gsm = load_dataset("openai/gsm8k", "main", split="test")
        correct = 0
        total = min(args.gsm8k_samples, len(gsm))

        for i in range(total):
            q = gsm[i]["question"]
            gold = _extract_last_number(gsm[i]["answer"].split("####")[-1])
            prompt, _ = format_reasoning_chat(q)
            ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], dtype=torch.long)
            out_ids = model.generate(
                ids,
                max_new_tokens=args.max_new_tokens,
                temperature=0.0,
                eos_token_id=model.config.eos_token_id,
                stop_token_ids=[model.config.im_end_token_id],
            )
            reply = tokenizer.decode(out_ids[0, ids.size(1) :].tolist(), skip_special_tokens=False)
            final_part = reply.split("</think>")[-1]
            pred = _extract_last_number(final_part)
            is_ok = pred is not None and pred == gold
            correct += int(is_ok)
            if i < 3:
                print(f"\n--- Sample {i+1} (gold={gold}, pred={pred}, ok={is_ok}) ---\n{reply[:400]}")

        print(f"\n[GSM8K] {correct}/{total} ({100.0 * correct / max(1, total):.1f}%)")

    paralel.shutdown()


if __name__ == "__main__":
    main()
