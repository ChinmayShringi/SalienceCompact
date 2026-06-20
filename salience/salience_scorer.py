"""Question-agnostic salience scorer for LoCoMo dialogue chunks.

Reuses the JSON parsing machinery from saliencecompact/scorer.py, but the
scoring prompt takes only {segment} - no {task}. This is the core design
difference: compaction happens before future questions are known.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace

from saliencecompact.scorer import ScoreResult  # reuse the dataclass

from .config import ACTIONS, BenchConfig, action_for_score
from .llm_client import LLMClient
from .prompts import SALIENCE_SCORING_PROMPT

_DEFAULT_IMPORTANCE = 0.5
_DEFAULT_ACTION = "summarize"

# ---------------------------------------------------------------------------
# JSON parsing (copied from saliencecompact/scorer.py - pure logic, no deps)
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> dict | None:
    """Pull the first JSON object out of arbitrary model text."""
    if not text:
        return None
    cleaned = re.sub(r"^```(?:json)?", "", text.strip()).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        next_start = -1
        for index in range(start, len(cleaned)):
            char = cleaned[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start: index + 1]
                    try:
                        obj = json.loads(candidate)
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    next_start = cleaned.find("{", index + 1)
                    break
        if next_start == -1:
            break
        start = next_start
    return None


def _extract_json_array(text: str):
    """Pull the first JSON array out of arbitrary model text, or None."""
    if not text:
        return None
    cleaned = re.sub(r"^```(?:json)?", "", text.strip()).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    start = cleaned.find("[")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(cleaned)):
        if cleaned[i] == "[":
            depth += 1
        elif cleaned[i] == "]":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(cleaned[start: i + 1])
                    return obj if isinstance(obj, list) else None
                except json.JSONDecodeError:
                    return None
    return None


def _coerce(obj: dict, cfg: BenchConfig) -> ScoreResult:
    """Validate and normalize a parsed JSON object into a ScoreResult."""
    try:
        importance = float(obj.get("importance"))
    except (TypeError, ValueError):
        importance = _DEFAULT_IMPORTANCE
    importance = max(0.0, min(1.0, importance))

    action = str(obj.get("action", "")).strip().lower()
    if action not in ACTIONS:
        action = next(
            (tok for tok in re.split(r"[\s|/,]+", action) if tok in ACTIONS), ""
        )
    if action not in ACTIONS:
        action = action_for_score(cfg, importance)

    reason = str(obj.get("reason", "")).strip()
    compressed = str(obj.get("compressed", "")).strip()
    return ScoreResult(
        importance=importance,
        action=action,
        reason=reason,
        compressed=compressed,
        parsed_ok=True,
    )


def _parse_score(text: str, cfg: BenchConfig) -> ScoreResult:
    """Parse raw model text into a ScoreResult, safe default on failure."""
    obj = _extract_json(text)
    if obj is None:
        return ScoreResult(
            importance=_DEFAULT_IMPORTANCE,
            action=_DEFAULT_ACTION,
            reason="unparseable scorer output; defaulted",
            compressed="",
            parsed_ok=False,
        )
    return _coerce(obj, cfg)


# ---------------------------------------------------------------------------
# Batch prompt (question-agnostic - no {task})
# ---------------------------------------------------------------------------
_BATCH_PROMPT = """\
Rate how important EACH numbered conversation segment is for long-term memory.
Score by general future usefulness, not by any specific question.

High(0.85-1.0): durable facts, names, dates, relationships, decisions, plans
Mid(0.30-0.85): useful context, compressible background
Low(0.0-0.30): greetings, filler, repeated info, resolved logistics

Segments:
{segments}

Return ONLY a JSON array of {n} objects in order, each:
{{"id": <int>, "importance": 0-1, \
"action": "discard|compress|summarize|preserve_exact", \
"compressed": "short compressed version or empty"}}"""


def score_chunks(
    client: LLMClient,
    cfg: BenchConfig,
    chunks: list,
) -> tuple:
    """Score a list of DialogueChunks, returns (list[ScoreResult], overhead_tokens).

    Uses batch scoring to amortize the fixed prompt cost. Falls back to
    per-chunk scoring when the model returns a malformed array.
    """
    texts = [ch.text for ch in chunks]
    results: list = [None] * len(texts)
    overhead = 0
    batch_size = cfg.scorer_batch_size

    for batch_start in range(0, len(texts), batch_size):
        group_texts = texts[batch_start: batch_start + batch_size]
        numbered = "\n".join(f"[{i}] {t}" for i, t in enumerate(group_texts))
        prompt = _BATCH_PROMPT.format(segments=numbered, n=len(group_texts))

        out = client.chat(
            model=cfg.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=cfg.scorer_temperature,
            max_tokens=min(cfg.scorer_max_tokens, 60 * len(group_texts) + 80),
        )
        overhead += out.total_tokens
        arr = _extract_json_array(out.text)

        if isinstance(arr, list) and len(arr) == len(group_texts):
            for i, obj in enumerate(arr):
                results[batch_start + i] = _coerce(
                    obj if isinstance(obj, dict) else {}, cfg
                )
        else:
            # Per-chunk fallback for this batch.
            for i, text in enumerate(group_texts):
                single_prompt = SALIENCE_SCORING_PROMPT.format(segment=text)
                single_out = client.chat(
                    model=cfg.model,
                    messages=[{"role": "user", "content": single_prompt}],
                    temperature=cfg.scorer_temperature,
                    max_tokens=cfg.scorer_max_tokens,
                )
                overhead += single_out.total_tokens
                parsed = _parse_score(single_out.text, cfg)
                # One repair retry on parse failure.
                if not parsed.parsed_ok:
                    retry_out = client.chat(
                        model=cfg.model,
                        messages=[
                            {"role": "user", "content": single_prompt},
                            {"role": "assistant", "content": single_out.text},
                            {"role": "user", "content": "Return ONLY the JSON object."},
                        ],
                        temperature=cfg.scorer_temperature,
                        max_tokens=cfg.scorer_max_tokens,
                    )
                    overhead += retry_out.total_tokens
                    parsed = _parse_score(retry_out.text, cfg)
                results[batch_start + i] = replace(parsed, overhead_tokens=0)

    for i, r in enumerate(results):
        if r is None:
            results[i] = ScoreResult(0.5, "summarize", "missing", "", False)

    return results, overhead
