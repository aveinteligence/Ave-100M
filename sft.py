"""Stage 2: Reasoning SFT for Ave 100M (instruct model with <think>...</think> CoT)."""

from __future__ import annotations

import argparse
from pathlib import Path

from paralelism import paralel
from torch.utils.data import DataLoader

from ave_100m.checkpoint import load_exported_model
from ave_100m.config import AveConfig
from ave_100m.data import ReasoningSFTStream, SyntheticTokenDataset
from ave_100m.gguf_export import export_gguf_quants
from ave_100m.hub import DEFAULT_HUB_REPO, push_variant_to_hub
from ave_100m.model import AveForCausalLM
from ave_100m.parallel import create_paralel_device, describe_hardware
from ave_100m.tokenizer import DEFAULT_BASE_TOKENIZER, load_ave_tokenizer, sync_config_with_tokenizer
from ave_100m.trainer import TrainArgs, run_training


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reasoning SFT for Ave 100M instruct model")
    p.add_argument("--base-dir", type=Path, default=Path("exports/base"), help="Exported Stage-1 base model dir")
    p.add_argument("--gpus", default="all")
    p.add_argument(
        "--strategy",
        default="pipeline",
        choices=["pipeline", "fsdp", "ddp", "data", "auto"],
    )
    p.add_argument("--chunks", type=int, default=4)
    p.add_argument("--dataset", default="open-thoughts/OpenThoughts-114k", help="HF reasoning SFT dataset")
    p.add_argument("--dataset-config", default="default", help="HF dataset config (empty string if none)")
    p.add_argument("--tokenizer", default=None, help="Tokenizer path (defaults to --base-dir or 32K base)")
    p.add_argument("--target-tokens", type=int, default=50_000_000, help="SFT token budget")
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr", type=float, default=5e-6)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--no-checkpointing", action="store_true")
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/instruct"))
    p.add_argument("--export-dir", type=Path, default=Path("exports/instruct"))
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--export-gguf", action="store_true", help="Also export GGUF Q8_0 and Q4_K_M into export_dir/gguf/")
    p.add_argument("--llama-quantize", type=Path, default=None, help="Path to llama-quantize.exe for Q4_K_M")
    p.add_argument("--push-to-hub", action="store_true", help="Push exported instruct/ bundle (incl. GGUF) to Hugging Face Hub")
    p.add_argument("--hub-repo", default=DEFAULT_HUB_REPO)
    p.add_argument("--yes", action="store_true", help="Skip interactive Hub upload confirmation")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    print(f"[hardware] {describe_hardware()}")

    device = create_paralel_device(
        gpus=args.gpus,
        strategy=args.strategy,
        chunks=args.chunks,
        verbose=True,
    )

    if args.base_dir.exists() and (args.base_dir / "config.json").exists():
        print(f"[sft] Loading Stage-1 base model from {args.base_dir}")
        model = load_exported_model(args.base_dir)
        model.set_gradient_checkpointing(not args.no_checkpointing and not args.smoke_test)
        config = model.config
    elif args.smoke_test:
        config = AveConfig.smoke_test()
        model = AveForCausalLM(config)
    else:
        raise FileNotFoundError(
            f"Stage-1 base model not found at {args.base_dir}. Run pretrain.py first or pass --base-dir."
        )

    if args.smoke_test or args.synthetic:
        tokenizer = None
        train_ds = SyntheticTokenDataset(
            vocab_size=config.vocab_size,
            seq_len=config.max_seq_len,
            num_samples=64,
            seed=11,
            mask_prefix=config.max_seq_len // 4,
        )
        val_ds = SyntheticTokenDataset(
            vocab_size=config.vocab_size,
            seq_len=config.max_seq_len,
            num_samples=16,
            seed=12,
            mask_prefix=config.max_seq_len // 4,
        )
        test_ds = SyntheticTokenDataset(
            vocab_size=config.vocab_size,
            seq_len=config.max_seq_len,
            num_samples=16,
            seed=13,
            mask_prefix=config.max_seq_len // 4,
        )
    else:
        tok_src = args.tokenizer or (str(args.base_dir) if (args.base_dir / "tokenizer.json").exists() else DEFAULT_BASE_TOKENIZER)
        tokenizer = load_ave_tokenizer(tok_src)
        sync_config_with_tokenizer(config, tokenizer)
        ds_cfg = args.dataset_config or None
        train_ds = ReasoningSFTStream(
            tokenizer,
            dataset_name=args.dataset,
            dataset_config=ds_cfg,
            split="train",
            seq_len=config.max_seq_len,
        )
        val_ds = ReasoningSFTStream(
            tokenizer,
            dataset_name=args.dataset,
            dataset_config=ds_cfg,
            split="val",
            seq_len=config.max_seq_len,
            max_samples=args.micro_batch_size * 16,
        )
        test_ds = ReasoningSFTStream(
            tokenizer,
            dataset_name=args.dataset,
            dataset_config=ds_cfg,
            split="test",
            seq_len=config.max_seq_len,
            max_samples=args.micro_batch_size * 16,
        )

    micro_bs = 4 if args.smoke_test else args.micro_batch_size
    grad_accum = 2 if args.smoke_test else args.grad_accum_steps
    target_tokens = 16_384 if args.smoke_test else args.target_tokens
    max_steps = 4 if args.smoke_test else args.max_steps

    train_loader = DataLoader(train_ds, batch_size=micro_bs, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=micro_bs, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=micro_bs, drop_last=False)

    summary = run_training(
        model=model,
        device=device,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        tokenizer=tokenizer,
        args=TrainArgs(
            stage="instruct",
            checkpoint_dir=args.checkpoint_dir,
            export_dir=args.export_dir,
            target_tokens=target_tokens,
            micro_batch_size=micro_bs,
            grad_accum_steps=grad_accum,
            lr=args.lr,
            min_lr=args.min_lr,
            warmup_steps=min(args.warmup_steps, max_steps or args.warmup_steps),
            use_amp=not args.fp32,
            log_every=1 if args.smoke_test else args.log_every,
            eval_every=2 if args.smoke_test else args.eval_every,
            eval_batches=2 if args.smoke_test else 16,
            save_every=2 if args.smoke_test else args.save_every,
            resume=args.resume,
            max_steps=max_steps,
        ),
    )

    paralel.shutdown()
    print(f"[done] Reasoning SFT summary: {summary}")

    if args.export_gguf or args.push_to_hub:
        export_gguf_quants(
            args.export_dir,
            variant="instruct",
            quants=("q8_0", "q4_k_m"),
            tokenizer=tokenizer,
            llama_quantize_bin=args.llama_quantize,
        )

    if args.push_to_hub:
        push_variant_to_hub(
            args.export_dir,
            variant="instruct",
            repo_id=args.hub_repo,
            confirm=not args.yes,
        )


if __name__ == "__main__":
    main()
