"""Ave 100M DeepSeek-style MoE architecture designed for `paralelism`.

`AveForCausalLM` subclasses `nn.Sequential` so `paralelism`'s
`PipelineParallelEngine` automatically shards stages across the 4x8 GB Tesla M10
GPUs AND activates concurrent GPipe micro-batch wavefronts over per-GPU CUDA
streams, while also working seamlessly with `fsdp`, `ddp`, `data`, and single-GPU.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .config import AveConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        norm = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    """Per-block RoPE cache so every pipeline stage owns its local-device buffers."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_len = 0
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_cached = emb.cos()[None, None, :, :]
        self.sin_cached = emb.sin()[None, None, :, :]
        self._cached_len = seq_len

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self._cached_len or self.cos_cached.device != device:
            self._build_cache(max(seq_len, self._cached_len), device)
        return (
            self.cos_cached[:, :, :seq_len, :].to(dtype=dtype),
            self.sin_cached[:, :, :seq_len, :].to(dtype=dtype),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: AveConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, config.max_seq_len, config.rope_theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(T, x.device, q.dtype)
        q, k = apply_rope(q, k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # PyTorch SDPA automatically picks the best kernel for Maxwell (sm_50 math/mem-efficient).
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(attn_out)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DeepSeekMoE(nn.Module):
    """DeepSeek-style MoE: 1 shared expert + N routed experts (top-k) with
    aux-loss-free dynamic bias balancing (DeepSeek-V3 style).
    """

    def __init__(self, config: AveConfig) -> None:
        super().__init__()
        self.n_routed_experts = config.n_routed_experts
        self.top_k = config.top_k
        self.router_bias_lr = config.router_bias_lr

        self.shared_expert = SwiGLU(config.d_model, config.d_ff_shared)
        self.gate = nn.Linear(config.d_model, config.n_routed_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLU(config.d_model, config.d_ff_expert) for _ in range(config.n_routed_experts)]
        )
        self.register_buffer("expert_bias", torch.zeros(config.n_routed_experts, dtype=torch.float32))
        self._accum_counts: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared_out = self.shared_expert(x)

        B, T, D = x.shape
        x_flat = x.reshape(-1, D)  # [N, D]
        N = x_flat.shape[0]

        # Compute routing scores in FP32 for numerical stability under FP16 AMP on Maxwell.
        router_logits = self.gate(x_flat.float())
        scores = torch.sigmoid(router_logits)

        # Aux-loss-free biased selection, unbiased gating weights.
        biased_scores = scores + self.expert_bias.unsqueeze(0)
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)  # [N, K]
        topk_weights = torch.gather(scores, dim=-1, index=topk_idx)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-6)
        topk_weights = topk_weights.to(x.dtype)

        if self.training:
            with torch.no_grad():
                counts = torch.bincount(
                    topk_idx.reshape(-1), minlength=self.n_routed_experts
                ).to(dtype=torch.float32)
                if self._accum_counts is None or self._accum_counts.device != counts.device:
                    self._accum_counts = counts
                else:
                    self._accum_counts = self._accum_counts + counts

        routed_out = torch.zeros_like(x_flat)
        for expert_id, expert in enumerate(self.experts):
            token_idx, slot_idx = torch.where(topk_idx == expert_id)
            if token_idx.numel() == 0:
                continue
            expert_in = x_flat.index_select(0, token_idx)
            expert_out = expert(expert_in)
            w = topk_weights[token_idx, slot_idx].unsqueeze(-1)
            routed_out.index_add_(0, token_idx, (expert_out * w).to(routed_out.dtype))

        return shared_out + routed_out.view(B, T, D)

    @torch.no_grad()
    def update_router_bias(self) -> dict[str, float]:
        """Update per-expert bias based on accumulated routing counts."""
        if self._accum_counts is None or self._accum_counts.sum() == 0:
            return {"imbalance": 0.0}
        counts = self._accum_counts
        avg = counts.mean()
        # Positive sign when underloaded -> increase bias; negative when overloaded -> decrease.
        delta = torch.sign(avg - counts)
        self.expert_bias.add_(delta.to(self.expert_bias.device) * self.router_bias_lr)
        self.expert_bias.clamp_(-2.0, 2.0)
        imbalance = float((counts.max() / (avg + 1e-6)).item())
        self._accum_counts = None
        return {"imbalance": imbalance}


class AveMoEBlock(nn.Module):
    def __init__(self, config: AveConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.gradient_checkpointing = config.gradient_checkpointing
        self.attn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.moe = DeepSeekMoE(config)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.moe(self.ffn_norm(x))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training and x.requires_grad:
            return grad_checkpoint(self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


class EmbeddingStage(nn.Module):
    def __init__(self, config: AveConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.embed_tokens(input_ids))


class LMHeadStage(nn.Module):
    def __init__(self, config: AveConfig) -> None:
        super().__init__()
        self.norm = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.norm(x))


class AveForCausalLM(nn.Sequential):
    """Ave 100M Causal Language Model.

    Subclasses `nn.Sequential` with 14 stages:
      [embed, layer_0, ..., layer_{L-1}, lm_head]
    so `paralelism`'s `PipelineParallelEngine` enables concurrent GPipe
    micro-batch wavefronts across all 4 Tesla M10 GPUs automatically.
    """

    def __init__(self, config: AveConfig) -> None:
        stages: list[tuple[str, nn.Module]] = [("embed", EmbeddingStage(config))]
        for i in range(config.n_layers):
            stages.append((f"layer_{i}", AveMoEBlock(config, layer_idx=i)))
        stages.append(("lm_head", LMHeadStage(config)))

        super().__init__()
        self.config = config
        for name, mod in stages:
            self.add_module(name, mod)

        self.apply(self._init_weights)
        # Scale residual projections by 1/sqrt(2*n_layers) for stable deep training.
        resid_std = 0.02 / math.sqrt(2.0 * config.n_layers)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=resid_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.config.gradient_checkpointing = enabled
        for mod in self.modules():
            if isinstance(mod, AveMoEBlock):
                mod.gradient_checkpointing = enabled

    def update_router_biases(self) -> float:
        """Apply DeepSeek-V3 aux-loss-free router bias updates across all MoE layers.

        Returns mean max/avg routing imbalance across layers (1.0 = perfectly balanced).
        """
        imbalances: list[float] = []
        for mod in self.modules():
            if isinstance(mod, DeepSeekMoE):
                info = mod.update_router_bias()
                if info["imbalance"] > 0:
                    imbalances.append(info["imbalance"])
        return sum(imbalances) / len(imbalances) if imbalances else 1.0

    def parameter_counts(self) -> dict[str, int]:
        """Compute exact total, non-embedding, and active-per-token parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        embed_params = sum(p.numel() for p in self.embed.parameters())
        lm_head_params = sum(p.numel() for p in self.lm_head.parameters())

        # Routed experts contribute only top_k / n_routed_experts per token.
        routed_inactive = 0
        for mod in self.modules():
            if isinstance(mod, DeepSeekMoE):
                expert_params = sum(p.numel() for p in mod.experts.parameters())
                inactive_frac = (mod.n_routed_experts - mod.top_k) / mod.n_routed_experts
                routed_inactive += int(round(expert_params * inactive_frac))

        active_with_head = total - routed_inactive - embed_params
        active_non_embed = active_with_head - lm_head_params
        return {
            "total": total,
            "active_non_embed": active_non_embed,
            "active_with_lm_head": active_with_head,
            "embed": embed_params,
            "lm_head": lm_head_params,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        eos_token_id: int | None = None,
        stop_token_ids: list[int] | None = None,
    ) -> torch.Tensor:
        """Autoregressive sampling loop compatible with single-GPU and `paralelism`."""
        was_training = self.training
        self.eval()
        stop_ids = set(stop_token_ids or [])
        if eos_token_id is not None:
            stop_ids.add(eos_token_id)

        first_param = next(self.parameters())
        generated = input_ids.to(first_param.device)

        for _ in range(max_new_tokens):
            ctx = generated[:, -self.config.max_seq_len :]
            logits = self(ctx)
            next_logits = logits[:, -1, :].float()

            if temperature <= 0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k > 0 and top_k < next_logits.size(-1):
                    vals, _ = torch.topk(next_logits, top_k)
                    next_logits = next_logits.masked_fill(next_logits < vals[:, [-1]], float("-inf"))
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_remove = cum_probs > top_p
                    sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
                    sorted_remove[..., 0] = False
                    remove = sorted_remove.scatter(1, sorted_idx, sorted_remove)
                    next_logits = next_logits.masked_fill(remove, float("-inf"))
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            next_token = next_token.to(generated.device)
            generated = torch.cat([generated, next_token], dim=1)
            if generated.size(0) == 1 and int(next_token.item()) in stop_ids:
                break

        if was_training:
            self.train()
        return generated


def compute_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Standard shifted cross-entropy loss with ignore_index=-100."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous().to(shift_logits.device)
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )
