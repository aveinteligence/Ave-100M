"""Push Ave 100M base and/or instruct exports to https://huggingface.co/aveai/Ave-100M."""

from __future__ import annotations

import argparse
from pathlib import Path

from ave_100m.gguf_export import export_gguf_quants
from ave_100m.hub import DEFAULT_HUB_REPO, push_variant_to_hub


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Push Ave 100M base & instruct models (safetensors + GGUF Q8_0/Q4_K_M) to HF Hub")
    p.add_argument("--repo-id", default=DEFAULT_HUB_REPO, help="Target HF repo ID")
    p.add_argument("--variant", choices=["base", "instruct", "both"], default="both")
    p.add_argument("--base-dir", type=Path, default=Path("exports/base"))
    p.add_argument("--instruct-dir", type=Path, default=Path("exports/instruct"))
    p.add_argument("--revision", default="main")
    p.add_argument("--skip-gguf", action="store_true", help="Skip GGUF Q8_0/Q4_K_M export before pushing")
    p.add_argument("--llama-quantize", type=Path, default=None, help="Path to llama-quantize.exe for Q4_K_M")
    p.add_argument("--yes", action="store_true", help="Skip interactive confirmation prompt")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    targets: list[tuple[str, Path]] = []
    if args.variant in ("base", "both"):
        targets.append(("base", args.base_dir))
    if args.variant in ("instruct", "both"):
        targets.append(("instruct", args.instruct_dir))

    for variant, folder in targets:
        if not args.skip_gguf:
            export_gguf_quants(
                folder,
                variant=variant,
                quants=("q8_0", "q4_k_m"),
                llama_quantize_bin=args.llama_quantize,
            )
        push_variant_to_hub(
            folder,
            variant=variant,
            repo_id=args.repo_id,
            revision=args.revision,
            confirm=not args.yes,
        )


if __name__ == "__main__":
    main()
