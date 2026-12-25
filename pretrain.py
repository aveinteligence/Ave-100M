"""Stage 1: Pretrain Ave 100M (base MoE) from scratch using `paralelism`."""

from __future__ import annotations

import argparse
from pathlib import Path

from paralelism import paralel
from torch.utils.data import DataLoader

from ave_100m.config import AveConfig
from ave_100m.data import PackedPretrainStream, SyntheticTokenDataset
from ave_100m.gguf_export import export_gguf_quants
from ave_100m.hub import DEFAULT_HUB_REPO, push_variant_to_hub
from ave_100m.model import AveForCausalLM
from ave_100m.parallel import create_paralel_device, describe_hardware
from ave_100m.tokenizer import DEFAULT_BASE_TOKENIZER, load_ave_tokenizer, sync_config_with_tokenizer
from ave_100m.trainer import TrainArgs, run_training


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pretrain Ave 100M base MoE with paralelism")
    p.add_argument("--gpus", default="all", help="GPU indices e.g. '0,1,2,3' or 'all'")
    p.add_argument(
        "--strategy",
        default="pipeline",
        choices=["pipeline", "fsdp", "ddp", "data", "auto"],
        help="paralelism strategy (default: pipeline for 4x8 GB Windows Tesla M10)",
    )
    p.add_argument("--chunks", type=int, default=4, help="Pipeline GPipe micro-batch chunks")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu", help="HF pretraining dataset")
    p.add_argument("--dataset-config", default="sample-10BT", help="HF dataset config/subset")
    p.add_argument("--tokenizer", default=DEFAULT_BASE_TOKENIZER, help="Base 32K tokenizer")
    p.add_argument("--target-tokens", type=int, default=600_000_000, help="Pretrain token budget")
    p.add_argument("--micro-batch-size", type=int, default=8, help="Batch size per step (split across chunks)")
    p.add_argument("--grad-accum-steps", type=int, default=4, help="Gradient accumulation steps")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--fp32", action="store_true", help="Disable FP16 AMP (run pure FP32)")
    p.add_argument("--no-checkpointing", action="store_true", help="Disable gradient checkpointing")
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/base"))
    p.add_argument("--export-dir", type=Path, default=Path("exports/base"))
    p.add_argument("--resume", type=Path, default=None, help="Path to checkpoint (e.g. checkpoints/base/latest.pt)")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--smoke-test", action="store_true", help="Fast offline smoke test (small config, synthetic data)")
    p.add_argument("--synthetic", action="store_true", help="Use offline synthetic tokens instead of HF streaming")
    p.add_argument("--export-gguf", action="store_true", help="Also export GGUF Q8_0 and Q4_K_M into export_dir/gguf/")
    p.add_argument("--llama-quantize", type=Path, default=None, help="Path to llama-quantize.exe for Q4_K_M")
    p.add_argument("--push-to-hub", action="store_true", help="Push exported base/ bundle (incl. GGUF) to Hugging Face Hub")
    p.add_argument("--hub-repo", default=DEFAULT_HUB_REPO, help="Target HF repo ID")
    p.add_argument("--yes", action="store_true", help="Skip interactive Hub upload confirmation")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    hw = describe_hardware()
    print(f"[hardware] {hw}")

    device = create_paralel_device(
        gpus=args.gpus,
        strategy=args.strategy,
        chunks=args.chunks,
        verbose=True,
    )

    if args.smoke_test:
        config = AveConfig.smoke_test()
        tokenizer = None
        train_ds = SyntheticTokenDataset(vocab_size=config.vocab_size, seq_len=config.max_seq_len, num_samples=64, seed=1)
        val_ds = SyntheticTokenDataset(vocab_size=config.vocab_size, seq_len=config.max_seq_len, num_samples=16, seed=2)
        test_ds = SyntheticTokenDataset(vocab_size=config.vocab_size, seq_len=config.max_seq_len, num_samples=16, seed=3)
        micro_bs = 4
        grad_accum = 2
        target_tokens = 16_384
        max_steps = 4
        eval_every = 2
        save_every = 2
        log_every = 1
        eval_batches = 2
    else:
        config = AveConfig(gradient_checkpointing=not args.no_checkpointing)
        if args.synthetic:
            tokenizer = None
            train_ds = SyntheticTokenDataset(vocab_size=config.vocab_size, seq_len=config.max_seq_len, num_samples=512, seed=1)
            val_ds = SyntheticTokenDataset(vocab_size=config.vocab_size, seq_len=config.max_seq_len, num_samples=64, seed=2)
            test_ds = SyntheticTokenDataset(vocab_size=config.vocab_size, seq_len=config.max_seq_len, num_samples=64, seed=3)
        else:
            tokenizer = load_ave_tokenizer(args.tokenizer)
            sync_config_with_tokenizer(config, tokenizer)
            train_ds = PackedPretrainStream(
                tokenizer,
                dataset_name=args.dataset,
                dataset_config=args.dataset_config,
                split="train",
                seq_len=config.max_seq_len,
            )
            val_ds = PackedPretrainStream(
                tokenizer,
                dataset_name=args.dataset,
                dataset_config=args.dataset_config,
                split="val",
                seq_len=config.max_seq_len,
                max_blocks=args.micro_batch_size * 20,
            )
            test_ds = PackedPretrainStream(
                tokenizer,
                dataset_name=args.dataset,
                dataset_config=args.dataset_config,
                split="test",
                seq_len=config.max_seq_len,
                max_blocks=args.micro_batch_size * 20,
            )
        micro_bs = args.micro_batch_size
        grad_accum = args.grad_accum_steps
        target_tokens = args.target_tokens
        max_steps = args.max_steps
        eval_every = args.eval_every
        save_every = args.save_every
        log_every = args.log_every
        eval_batches = 20

    train_loader = DataLoader(train_ds, batch_size=micro_bs, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=micro_bs, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=micro_bs, drop_last=False)

    model = AveForCausalLM(config)
    summary = run_training(
        model=model,
        device=device,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        tokenizer=tokenizer,
        args=TrainArgs(
            stage="base",
            checkpoint_dir=args.checkpoint_dir,
            export_dir=args.export_dir,
            target_tokens=target_tokens,
            micro_batch_size=micro_bs,
            grad_accum_steps=grad_accum,
            lr=args.lr,
            min_lr=args.min_lr,
            warmup_steps=min(args.warmup_steps, max_steps or args.warmup_steps),
            use_amp=not args.fp32,
            log_every=log_every,
            eval_every=eval_every,
            eval_batches=eval_batches,
            save_every=save_every,
            resume=args.resume,
            max_steps=max_steps,
        ),
    )

    paralel.shutdown()
    print(f"[done] Pretraining summary: {summary}")

    if args.export_gguf or args.push_to_hub:
        export_gguf_quants(
            args.export_dir,
            variant="base",
            quants=("q8_0", "q4_k_m"),
            tokenizer=tokenizer,
            llama_quantize_bin=args.llama_quantize,
        )

    if args.push_to_hub:
        push_variant_to_hub(
            args.export_dir,
            variant="base",
            repo_id=args.hub_repo,
            confirm=not args.yes,
        )


if __name__ == "__main__":
    main()
