"""Run the needle-preservation probe and write results JSON.

Usage:
  python scripts/run_needle.py [--trials N] [--modes B,C,D] [--noise K] [--budget T]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from saliencecompact.config import Config  # noqa: E402
from saliencecompact.needle import run_needle  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--modes", type=str, default="B,C,D")
    parser.add_argument("--noise", type=int, default=16)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument(
        "--needle", type=str, default=str(ROOT / "data" / "needles" / "auth_needle.json")
    )
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "needle.json"))
    args = parser.parse_args()

    cfg = Config()
    if args.budget is not None:
        cfg = cfg.with_overrides(context_budget_tokens=args.budget)

    modes = tuple(m.strip().upper() for m in args.modes.split(",") if m.strip())
    print(f"Needle probe: modes {modes} x {args.trials} trials, noise={args.noise}")
    print(f"Budget={cfg.context_budget_tokens}  Scorer={cfg.scorer_model}")

    results = run_needle(cfg, args.needle, modes=modes, trials=args.trials, n_noise=args.noise)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nWrote {args.out}\n")

    print(f"{'mode':<8}{'lexical':>10}{'recall':>10}{'tot_tok':>10}")
    for mode, s in results["summaries"].items():
        print(
            f"{s['mode']:<8}{s['lexical_preservation_rate']:>10.2f}"
            f"{s['consumer_recall_rate']:>10.2f}{s['mean_total_tokens']:>10.0f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
