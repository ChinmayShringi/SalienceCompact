#!/usr/bin/env python3
"""Run the DRAM warm-tier KV prototype on synthetic long-context workloads."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prototype.dram_kv import simulate_mode


def parse_modes(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def write_csv(path: pathlib.Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modes",
        default="unique,system_prompt_reuse,aggressive_prefix_reuse",
        help="Comma-separated synthetic workload modes to simulate.",
    )
    parser.add_argument("--gpu-capacity-blocks", type=int, default=96)
    parser.add_argument("--dram-capacity-blocks", type=int, default=512)
    parser.add_argument("--block-bytes", type=int, default=256 * 1024)
    parser.add_argument("--output-dir", default="prototype-results")
    args = parser.parse_args()

    rows = [
        simulate_mode(
            mode=mode,
            gpu_capacity_blocks=args.gpu_capacity_blocks,
            dram_capacity_blocks=args.dram_capacity_blocks,
            block_bytes=args.block_bytes,
        )
        for mode in parse_modes(args.modes)
    ]

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "dram-warm-tier-simulation.csv", rows)
    (out_dir / "dram-warm-tier-simulation.json").write_text(
        json.dumps(rows, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print(
        "| Mode | Baseline latency (ms) | Warm-tier latency (ms) | Latency reduction | Baseline recomputes | Warm-tier recomputes | DRAM hits |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(
            "| {mode} | {baseline_latency_ms} | {warm_tier_latency_ms} | {latency_reduction_pct}% | {baseline_recomputes} | {warm_tier_recomputes} | {warm_tier_dram_hits} |".format(
                **row
            )
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
