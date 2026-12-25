"""Unified training & evaluation engine for Ave 100M using `paralelism`."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from paralelism import ParalelDevice, paralel
from torch.utils.data import DataLoader

from .checkpoint import (
    export_model_bundle,
    load_training_checkpoint,
    save_training_checkpoint,
)
from .model import AveForCausalLM, compute_lm_loss


@dataclass
class TrainArgs:
    stage: str  # "base" or "instruct"
    checkpoint_dir: Path
    export_dir: Path
    target_tokens: int
    micro_batch_size: int = 8
    grad_accum_steps: int = 4
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    warmup_steps: int = 200
    max_grad_norm: float = 1.0
    use_amp: bool = True
    log_every: int = 10
    eval_every: int = 250
    eval_batches: int = 20
    save_every: int = 500
    keep_last: int = 3
    resume: Path | None = None
    max_steps: int | None = None


def _lr_at_step(step: int, total_steps: int, lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (lr - min_lr) * cosine


def build_optimizer(model: AveForCausalLM, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


@torch.no_grad()
def evaluate_loader(
    model: AveForCausalLM,
    loader: DataLoader,
    *,
    max_batches: int = 20,
    use_amp: bool = True,
    is_cuda: bool = True,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    count = 0

    for batch in loader:
        input_ids = batch["input_ids"]
        labels = batch["labels"]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(use_amp and is_cuda)):
            logits = model(input_ids)
            loss = compute_lm_loss(logits, labels)
        total_loss += float(loss.item())
        count += 1
        if count >= max_batches:
            break

    if was_training:
        model.train()

    avg_loss = total_loss / max(1, count)
    ppl = math.exp(min(avg_loss, 20.0))
    return {"loss": avg_loss, "perplexity": ppl, "batches": count}


def run_training(
    *,
    model: AveForCausalLM,
    device: ParalelDevice,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader | None,
    tokenizer: Any | None,
    args: TrainArgs,
) -> dict[str, Any]:
    """Run training with `paralelism`, logging loss, throughput, ETA, and checkpoints."""
    is_cuda = device.is_cuda
    use_amp = bool(args.use_amp and is_cuda)

    # Load resume checkpoint on CPU before attaching `paralelism` device hooks.
    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    resume_state: dict[str, Any] | None = None
    if args.resume is not None and args.resume.exists():
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(resume_state["model_state_dict"], strict=True)
        start_step = int(resume_state.get("step", 0))
        tokens_seen = int(resume_state.get("tokens_seen", 0))
        best_val_loss = float(resume_state.get("best_val_loss", float("inf")))
        if paralel.is_main_process():
            print(f"[resume] Loaded {args.resume} (step={start_step}, tokens={tokens_seen:,})")

    # Attach `paralelism` strategy (pipeline / fsdp / ddp / data / auto) to the model.
    model.to(device)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if resume_state is not None:
        if resume_state.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        if resume_state.get("scaler_state_dict") is not None:
            scaler.load_state_dict(resume_state["scaler_state_dict"])
        resume_state = None

    tokens_per_step = args.micro_batch_size * args.grad_accum_steps * model.config.max_seq_len
    total_steps = max(1, math.ceil(args.target_tokens / max(1, tokens_per_step)))
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)

    if paralel.is_main_process():
        counts = model.parameter_counts()
        print(
            f"[Ave-100M:{args.stage}] total_params={counts['total']/1e6:.2f}M | "
            f"active_non_embed={counts['active_non_embed']/1e6:.2f}M | "
            f"active_with_head={counts['active_with_lm_head']/1e6:.2f}M"
        )
        stages = paralel.stages_of(model)
        if stages:
            print(f"[Ave-100M:{args.stage}] pipeline stages: { {k: str(v) for k, v in stages.items()} }")
        print(
            f"[Ave-100M:{args.stage}] target_tokens={args.target_tokens:,} | "
            f"tokens/step={tokens_per_step:,} | total_steps={total_steps:,} | "
            f"amp_fp16={use_amp} | grad_ckpt={model.config.gradient_checkpointing}"
        )

    model.train()
    train_iter = iter(train_loader)
    step = start_step
    t_start = time.perf_counter()
    t_window = t_start
    window_tokens = 0
    last_train_loss = float("nan")
    last_val = {"loss": float("nan"), "perplexity": float("nan")}

    while step < total_steps:
        lr = _lr_at_step(step, total_steps, args.lr, args.min_lr, args.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        step_tokens = 0

        for _ in range(args.grad_accum_steps):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            input_ids = batch["input_ids"]
            labels = batch["labels"]
            step_tokens += int(input_ids.numel())

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids)
                loss = compute_lm_loss(logits, labels) / args.grad_accum_steps

            scaler.scale(loss).backward()
            accum_loss += float(loss.item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()

        imbalance = model.update_router_biases()
        step += 1
        tokens_seen += step_tokens
        window_tokens += step_tokens
        last_train_loss = accum_loss

        if paralel.is_main_process() and (step % args.log_every == 0 or step == 1 or step == total_steps):
            now = time.perf_counter()
            dt = max(1e-6, now - t_window)
            tok_s = window_tokens / dt
            rem_tokens = max(0, args.target_tokens - tokens_seen)
            eta_hrs = (rem_tokens / max(1.0, tok_s)) / 3600.0
            print(
                f"step {step:>6}/{total_steps} | loss {last_train_loss:.4f} | "
                f"lr {lr:.2e} | router_imb {imbalance:.2f}x | "
                f"{tok_s:,.0f} tok/s | tokens {tokens_seen:,} | ETA {eta_hrs:.2f}h"
            )
            t_window = now
            window_tokens = 0

        if step % args.eval_every == 0 or step == total_steps:
            last_val = evaluate_loader(
                model,
                val_loader,
                max_batches=args.eval_batches,
                use_amp=use_amp,
                is_cuda=is_cuda,
            )
            if paralel.is_main_process():
                print(
                    f"[val step {step}] val_loss={last_val['loss']:.4f} | "
                    f"val_ppl={last_val['perplexity']:.2f}"
                )
            if last_val["loss"] < best_val_loss:
                best_val_loss = last_val["loss"]

        if step % args.save_every == 0 or step == total_steps:
            ckpt_path = save_training_checkpoint(
                args.checkpoint_dir,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                step=step,
                tokens_seen=tokens_seen,
                stage=args.stage,
                best_val_loss=best_val_loss,
                keep_last=args.keep_last,
            )
            if paralel.is_main_process():
                print(f"[checkpoint] Saved {ckpt_path}")

    test_metrics: dict[str, float] = {}
    if test_loader is not None:
        test_metrics = evaluate_loader(
            model,
            test_loader,
            max_batches=args.eval_batches,
            use_amp=use_amp,
            is_cuda=is_cuda,
        )
        if paralel.is_main_process():
            print(
                f"[test] test_loss={test_metrics['loss']:.4f} | "
                f"test_ppl={test_metrics['perplexity']:.2f}"
            )

    elapsed = time.perf_counter() - t_start
    avg_tok_s = (tokens_seen - (0 if start_step == 0 else start_step * tokens_per_step)) / max(1e-6, elapsed)
    summary = {
        "stage": args.stage,
        "steps": step,
        "tokens_seen": tokens_seen,
        "final_train_loss": last_train_loss,
        "val": last_val,
        "test": test_metrics,
        "avg_tokens_per_sec": avg_tok_s,
        "elapsed_sec": elapsed,
        "projected_full_run_hours": (args.target_tokens / max(1.0, avg_tok_s)) / 3600.0,
    }

    export_path = export_model_bundle(
        model,
        args.export_dir,
        variant=args.stage,
        tokenizer=tokenizer,
        metrics=summary,
    )
    if paralel.is_main_process():
        print(f"[export] Saved clean {args.stage} bundle to {export_path}")

    return summary
