"""Interactive CLI chat for Ave 100M showing <think>...</think> reasoning traces."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch
from paralelism import paralel

from ave_100m.checkpoint import load_exported_model
from ave_100m.parallel import create_paralel_device
from ave_100m.tokenizer import DEFAULT_BASE_TOKENIZER, format_reasoning_chat, load_ave_tokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chat with Ave 100M")
    p.add_argument("--model-dir", type=Path, default=Path("exports/instruct"))
    p.add_argument("--gpus", default="all")
    p.add_argument("--strategy", default="pipeline", choices=["pipeline", "fsdp", "ddp", "data", "auto"])
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = create_paralel_device(gpus=args.gpus, strategy=args.strategy, verbose=False)

    model = load_exported_model(args.model_dir)
    model.set_gradient_checkpointing(False)
    model.to(device)
    model.eval()

    tok_src = str(args.model_dir) if (args.model_dir / "tokenizer.json").exists() else DEFAULT_BASE_TOKENIZER
    tokenizer = load_ave_tokenizer(tok_src)

    print(f"Ave 100M ready ({args.model_dir}). Type 'exit' or Ctrl+C to quit.\n")
    try:
        while True:
            user_input = input("You> ").strip()
            if not user_input or user_input.lower() in ("exit", "quit"):
                break

            prompt, _ = format_reasoning_chat(user_input)
            ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], dtype=torch.long)
            out_ids = model.generate(
                ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                eos_token_id=model.config.eos_token_id,
                stop_token_ids=[model.config.im_end_token_id],
            )
            raw = tokenizer.decode(out_ids[0, ids.size(1) :].tolist(), skip_special_tokens=False)
            raw = raw.split("<|im_end|>")[0].strip()

            m = re.search(r"<think>(.*?)</think>(.*)", raw, flags=re.DOTALL)
            if m:
                print(f"\n[Thinking]\n{m.group(1).strip()}\n")
                print(f"Ave> {m.group(2).strip()}\n")
            else:
                print(f"\nAve> {raw}\n")
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")
    finally:
        paralel.shutdown()


if __name__ == "__main__":
    main()
