"""Validate a completed predictions JSONL run.

Rules (plan.md Section 12.5):
  - empty answer rate > 5%  -> INVALID
  - mean answer tokens < 2  -> INVALID
  - any model_error field   -> INVALID

Prints a table per (method, budget) and exits with code 1 if any run is invalid.

Usage:
  python scripts/health_check.py --predictions results/predictions/smoke_qwen7b.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from salience.tokens import count_tokens


def check(predictions_path: str) -> bool:
    """Return True if all runs pass. Print a table regardless."""
    rows = []
    with open(predictions_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        print("No predictions found.", file=sys.stderr)
        return False

    # Group by (method, budget).
    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["budget"])].append(r)

    all_valid = True
    header = f"{'method':<12} {'budget':>8} {'n':>6} {'empty%':>8} {'avg_len':>8} {'status':>10}"
    print(header)
    print("-" * len(header))

    for (method, budget), group in sorted(groups.items()):
        n = len(group)
        empty_count = sum(1 for r in group if r.get("empty_answer", False))
        empty_rate = empty_count / n if n else 0.0
        avg_len = sum(count_tokens(r.get("prediction", "")) for r in group) / n if n else 0.0
        has_error = any("model_error" in r for r in group)

        invalid_reasons = []
        if empty_rate > 0.05:
            invalid_reasons.append(f"empty_rate={empty_rate:.1%}")
        if avg_len < 2:
            invalid_reasons.append(f"avg_len={avg_len:.1f}")
        if has_error:
            invalid_reasons.append("model_error")

        status = "INVALID: " + ", ".join(invalid_reasons) if invalid_reasons else "OK"
        if invalid_reasons:
            all_valid = False

        print(f"{method:<12} {budget:>8} {n:>6} {empty_rate:>7.1%} {avg_len:>8.1f} {status:>10}")

    if not all_valid:
        print("\nSome runs are INVALID. Fix model server before proceeding.", file=sys.stderr)
    else:
        print("\nAll runs passed health check.")
    return all_valid


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    args = p.parse_args()
    ok = check(args.predictions)
    sys.exit(0 if ok else 1)
