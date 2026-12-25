"""GGUF exporter for Ave 100M (F16, Q8_0, and Q4_K_M).

Exports `AveForCausalLM` using the standard `deepseek` GGUF architecture
(1 shared expert + 12 routed experts, GQA, RoPE, RMSNorm, SwiGLU):
  - F16  : written directly via `gguf.GGUFWriter`
  - Q8_0 : quantized via `llama-quantize` if available, else pure-Python `gguf.quants`
  - Q4_K_M : quantized via `llama-quantize` (from llama.cpp)
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .checkpoint import load_exported_model
from .config import AveConfig
from .model import AveForCausalLM


def _find_llama_quantize(explicit_path: str | Path | None = None) -> Path | None:
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return p
    for name in ("llama-quantize", "llama-quantize.exe", "quantize", "quantize.exe"):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def _write_gguf(
    model: AveForCausalLM,
    out_path: Path,
    *,
    variant: str,
    quant: str,
    tokenizer: Any | None = None,
) -> Path:
    """Write Ave 100M directly to GGUF (`f16` or `q8_0`) using `gguf.GGUFWriter`."""
    import gguf
    from gguf import GGMLQuantizationType, GGUFWriter, LlamaFileType

    cfg: AveConfig = model.config
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(str(out_path), arch="deepseek")

    writer.add_name(f"Ave-100M-{variant}")
    writer.add_vocab_size(cfg.vocab_size)
    writer.add_context_length(cfg.max_seq_len)
    writer.add_embedding_length(cfg.d_model)
    writer.add_block_count(cfg.n_layers)
    writer.add_feed_forward_length(cfg.d_ff_shared)
    writer.add_head_count(cfg.n_heads)
    writer.add_head_count_kv(cfg.n_kv_heads)
    writer.add_layer_norm_rms_eps(cfg.norm_eps)
    writer.add_rope_dimension_count(cfg.head_dim)
    writer.add_rope_freq_base(cfg.rope_theta)

    # DeepSeekMoE metadata
    writer.add_leading_dense_block_count(0)
    writer.add_expert_count(cfg.n_routed_experts)
    writer.add_expert_used_count(cfg.top_k)
    writer.add_expert_feed_forward_length(cfg.d_ff_expert)
    writer.add_expert_shared_count(1)
    writer.add_expert_shared_feed_forward_length(cfg.d_ff_shared)
    writer.add_expert_weights_norm(True)
    if hasattr(gguf, "ExpertGatingFuncType") and hasattr(gguf.ExpertGatingFuncType, "SIGMOID"):
        writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)

    writer.add_bos_token_id(cfg.bos_token_id)
    writer.add_eos_token_id(cfg.eos_token_id)
    writer.add_pad_token_id(cfg.pad_token_id)

    if tokenizer is not None:
        vocab = tokenizer.get_vocab()
        id_to_tok = {idx: tok for tok, idx in vocab.items()}
        tokens = [id_to_tok.get(i, f"<extra_token_{i}>") for i in range(cfg.vocab_size)]
        writer.add_tokenizer_model("llama")
        writer.add_token_list(tokens)
        writer.add_token_scores([0.0] * cfg.vocab_size)
        writer.add_token_types([gguf.TokenType.NORMAL] * cfg.vocab_size)

    if quant == "q8_0":
        writer.add_file_type(LlamaFileType.MOSTLY_Q8_0)
    else:
        writer.add_file_type(LlamaFileType.MOSTLY_F16)

    state = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}

    def _add_tensor(gguf_name: str, arr: np.ndarray, *, allow_quant: bool = True) -> None:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if not allow_quant or arr.ndim == 1:
            writer.add_tensor(gguf_name, arr, raw_dtype=GGMLQuantizationType.F32)
            return
        if quant == "q8_0" and arr.shape[-1] % 32 == 0:
            qdata = gguf.quants.quantize(arr, GGMLQuantizationType.Q8_0)
            writer.add_tensor(gguf_name, qdata, raw_dtype=GGMLQuantizationType.Q8_0)
        else:
            writer.add_tensor(gguf_name, arr.astype(np.float16), raw_dtype=GGMLQuantizationType.F16)

    _add_tensor("token_embd.weight", state["embed.embed_tokens.weight"], allow_quant=(quant == "q8_0"))
    _add_tensor("output_norm.weight", state["lm_head.norm.weight"], allow_quant=False)
    _add_tensor("output.weight", state["lm_head.lm_head.weight"], allow_quant=(quant == "q8_0"))

    for i in range(cfg.n_layers):
        p = f"layer_{i}"
        _add_tensor(f"blk.{i}.attn_norm.weight", state[f"{p}.attn_norm.weight"], allow_quant=False)
        _add_tensor(f"blk.{i}.attn_q.weight", state[f"{p}.attn.q_proj.weight"])
        _add_tensor(f"blk.{i}.attn_k.weight", state[f"{p}.attn.k_proj.weight"])
        _add_tensor(f"blk.{i}.attn_v.weight", state[f"{p}.attn.v_proj.weight"])
        _add_tensor(f"blk.{i}.attn_output.weight", state[f"{p}.attn.o_proj.weight"])

        _add_tensor(f"blk.{i}.ffn_norm.weight", state[f"{p}.ffn_norm.weight"], allow_quant=False)
        _add_tensor(f"blk.{i}.ffn_gate_inp.weight", state[f"{p}.moe.gate.weight"], allow_quant=False)

        # Shared expert
        _add_tensor(f"blk.{i}.ffn_gate_shexp.weight", state[f"{p}.moe.shared_expert.gate_proj.weight"])
        _add_tensor(f"blk.{i}.ffn_up_shexp.weight", state[f"{p}.moe.shared_expert.up_proj.weight"])
        _add_tensor(f"blk.{i}.ffn_down_shexp.weight", state[f"{p}.moe.shared_expert.down_proj.weight"])

        # Stacked routed experts: [n_experts, out_dim, in_dim]
        gate_exps = np.stack([state[f"{p}.moe.experts.{e}.gate_proj.weight"] for e in range(cfg.n_routed_experts)], axis=0)
        up_exps = np.stack([state[f"{p}.moe.experts.{e}.up_proj.weight"] for e in range(cfg.n_routed_experts)], axis=0)
        down_exps = np.stack([state[f"{p}.moe.experts.{e}.down_proj.weight"] for e in range(cfg.n_routed_experts)], axis=0)
        _add_tensor(f"blk.{i}.ffn_gate_exps.weight", gate_exps)
        _add_tensor(f"blk.{i}.ffn_up_exps.weight", up_exps)
        _add_tensor(f"blk.{i}.ffn_down_exps.weight", down_exps)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return out_path


def export_gguf_quants(
    bundle_dir: str | Path,
    *,
    variant: str,
    quants: tuple[str, ...] = ("q8_0", "q4_k_m"),
    output_dir: str | Path | None = None,
    tokenizer: Any | None = None,
    llama_quantize_bin: str | Path | None = None,
    keep_f16: bool = False,
) -> dict[str, Path | None]:
    """Export GGUF quantizations (default: `q8_0` and `q4_k_m`) from a saved bundle.

    Saves files inside `<output_dir>` (default: `<bundle_dir>/gguf/`):
      - `ave-100m-{variant}-q8_0.gguf`
      - `ave-100m-{variant}-q4_k_m.gguf`
    """
    bundle = Path(bundle_dir)
    out_dir = Path(output_dir) if output_dir is not None else (bundle / "gguf")
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_exported_model(bundle)
    if tokenizer is None and (bundle / "tokenizer.json").exists():
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(bundle), use_fast=True)

    quant_bin = _find_llama_quantize(llama_quantize_bin)
    results: dict[str, Path | None] = {}

    need_f16 = keep_f16 or any(q.lower() not in ("q8_0",) for q in quants) or (quant_bin is not None)
    f16_path = out_dir / f"ave-100m-{variant}-f16.gguf"
    if need_f16:
        _write_gguf(model, f16_path, variant=variant, quant="f16", tokenizer=tokenizer)
        if keep_f16:
            results["f16"] = f16_path

    for q in quants:
        q_low = q.lower()
        q_upper = q.upper()
        target = out_dir / f"ave-100m-{variant}-{q_low}.gguf"

        if quant_bin is not None:
            cmd = [str(quant_bin), str(f16_path), str(target), q_upper]
            subprocess.run(cmd, check=True)
            results[q_low] = target
            print(f"[gguf] Quantized {q_upper} via llama-quantize -> {target}")
        elif q_low == "q8_0":
            _write_gguf(model, target, variant=variant, quant="q8_0", tokenizer=tokenizer)
            results[q_low] = target
            print(f"[gguf] Exported Q8_0 (pure-Python gguf) -> {target}")
        else:
            results[q_low] = None
            print(
                f"[gguf] WARNING: '{q_upper}' requires `llama-quantize` from llama.cpp "
                f"(not found on PATH). Kept F16 source at: {f16_path}\n"
                f"       Download prebuilt Windows llama.cpp binaries and run:\n"
                f"       llama-quantize.exe \"{f16_path}\" \"{target}\" {q_upper}"
            )
            keep_f16 = True  # Preserve F16 so the user can quantize immediately.

    if not keep_f16 and f16_path.exists():
        try:
            f16_path.unlink()
        except OSError:
            pass

    return results
