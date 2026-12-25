"""Export Ave 100M base and/or instruct models to GGUF (Q8_0 and Q4_K_M)."""

from __future__ import annotations

import argparse
from pathlib import Path

from ave_100m.gguf_export import export_gguf_quants


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export Ave 100M to GGUF Q8_0 and Q4_K_M")
    p.add_argument("--variant", choices=["base", "instruct", "both"], default="both")
    p.add_argument("--base-dir", type=Path, default=Path("exports/base"))
    p.add_argument("--instruct-dir", type=Path, default=Path("exports/instruct"))
    p.add_argument("--quants", nargs="+", default=["q8_0", "q4_k_m"], help="GGUF quant types (e.g. q8_0 q4_k_m)")
    p.add_argument("--llama-quantize", type=Path, default=None, help="Optional path to llama-quantize.exe")
    p.add_argument("--keep-f16", action="store_true", help="Keep intermediate F16 GGUF")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    targets: list[tuple[str, Path]] = []
    if args.variant in ("base", "both"):
        targets.append(("base", args.base_dir))
    if args.variant in ("instruct", "both"):
        targets.append(("instruct", args.instruct_dir))

    for variant, folder in targets:
        if not folder.exists():
            print(f"[skip] {folder} does not exist yet.")
            continue
        res = export_gguf_quants(
            folder,
            variant=variant,
            quants=tuple(args.quants),
            llama_quantize_bin=args.llama_quantize,
            keep_f16=args.keep_f16,
        )
        print(f"[gguf:{variant}] {res}")


if __name__ == "__main__":
    main()
