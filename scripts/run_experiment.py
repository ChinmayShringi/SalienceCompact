"""Run the SalienceCompact mode comparison and write results JSON.

Usage:
  python scripts/run_experiment.py [--trials N] [--modes A,B,C,D] [--budget T]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from saliencecompact.config import Config  # noqa: E402
from saliencecompact.experiment import run_experiment  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--modes", type=str, default="B,C,D")
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument(
        "--trajectory",
        type=str,
        default=str(ROOT / "data" / "trajectories" / "auth_debug.json"),
    )
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "experiment.json"))
    args = parser.parse_args()

    cfg = Config()
    if args.budget is not None:
        cfg = cfg.with_overrides(context_budget_tokens=args.budget)

    modes = tuple(m.strip().upper() for m in args.modes.split(",") if m.strip())
    print(f"Running modes {modes} x {args.trials} trials; budget={cfg.context_budget_tokens}")
    print(f"Scorer={cfg.scorer_model}  Consumer={cfg.consumer_model}")

    results = run_experiment(cfg, args.trajectory, modes=modes, trials=args.trials)

    out_path = Path(args.out)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_path}")

    print(f"\nOriginal history tokens: {results['original_tokens']}")
    header = f"{'mode':<12}{'success':>9}{'needle':>8}{'tot_tok':>9}{'comp_tok':>9}{'succ/1k':>9}"
    print(header)
    for mode, s in results["summaries"].items():
        print(
            f"{s['mode']:<12}{s['success_rate']:>9.2f}{s['needle_lexical_rate']:>8.2f}"
            f"{s['mean_total_tokens']:>9.0f}{s['mean_compacted_tokens']:>9.0f}"
            f"{s['success_per_1k_tokens']:>9.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
