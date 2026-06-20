"""Preflight check: confirm the LM Studio endpoint and resolve a live scorer.

Tries the preferred scorer model; if it fails to load, falls back to the
configured fallback. Prints the resolved model and a sample JSON score so we
gate the rest of the build on one green call.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from saliencecompact.config import Config  # noqa: E402
from saliencecompact.llm import LLMClient  # noqa: E402
from saliencecompact.scorer import resolve_scorer_model, score_segment  # noqa: E402


def main() -> int:
    cfg = Config()
    client = LLMClient(cfg)

    print(f"Endpoint: {cfg.base_url}")
    print(f"Preferred scorer: {cfg.scorer_model}")
    print(f"Fallback scorer:  {cfg.scorer_fallback_model}")

    try:
        scorer_model = resolve_scorer_model(client, cfg)
    except RuntimeError as error:
        print(f"FAIL: {error}")
        return 1
    print(f"Resolved scorer model: {scorer_model}")

    if not client.model_available(cfg.consumer_model):
        print(f"WARN: consumer model {cfg.consumer_model} did not load")
    else:
        print(f"Consumer model OK: {cfg.consumer_model}")

    sample = "Root cause: db_session fixture mismatch in conftest.py caused the 401s."
    result = score_segment(
        client,
        cfg.with_overrides(scorer_model=scorer_model),
        task="Fix the failing 401 login test.",
        segment_text=sample,
    )
    print("Sample score:")
    print(f"  importance={result.importance:.2f} action={result.action}")
    print(f"  reason={result.reason}")
    print("PREFLIGHT OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
