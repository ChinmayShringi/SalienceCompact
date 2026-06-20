"""Importance scorer: the heart of SalienceCompact.

A cheap model rates each history segment 0.0-1.0 for importance to the rest of
the current task and proposes a compaction action. Output is strict JSON, parsed
defensively because small local models often wrap JSON in prose or code fences.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace

from .config import ACTIONS, Config, action_for_score
from .llm import LLMClient

# Compact prompt: the instruction text is re-sent on every per-segment call, so
# its length is the dominant scorer cost. Kept terse on purpose (plan.md Section 8
# intent preserved). High=root cause/constraint/goal/fix; low=noise/dead-ends.
SCORING_PROMPT = """Rate how important this segment is to FINISHING the task. JSON only.
High(0.8-1)=root cause, the task goal, constraints, the fix, and any config/code/fixture \
that REVEALS WHY the bug happens (even a raw file dump or a comment pointing at the cause).
Low(0-0.2)=duplicate logs, linter/format noise, version checks, abandoned dead-ends, \
distractions already ruled out.
Mid(0.3-0.7)=helpful background -> compress.
Task: {task}
Segment: {segment}
JSON (reason<=8 words, compressed<=15 words):
{{"importance":0-1,"action":"discard|compress|summarize|preserve_exact","reason":"","compressed":""}}"""

# Safe default when parsing fails entirely: keep the content as a summary so we
# never silently drop something we could not score.
_DEFAULT_IMPORTANCE = 0.5
_DEFAULT_ACTION = "summarize"


@dataclass(frozen=True)
class ScoreResult:
    """Immutable scorer output for a single segment."""

    importance: float
    action: str
    reason: str
    compressed: str
    parsed_ok: bool
    overhead_tokens: int = 0


def _extract_json(text: str) -> dict | None:
    """Pull the first JSON object out of arbitrary model text.

    Handles code fences and surrounding prose. Returns None if nothing parses.
    """
    if not text:
        return None
    cleaned = text.strip()
    # Strip markdown code fences.
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    # Fast path.
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Find the first balanced {...} block; if it fails to parse, resume the
    # search AFTER its closing brace (not one char past the open) so a later
    # valid object is not missed.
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
                    candidate = cleaned[start : index + 1]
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


def _coerce(obj: dict, cfg: Config) -> ScoreResult:
    """Validate and normalize a parsed JSON object into a ScoreResult."""
    try:
        importance = float(obj.get("importance"))
    except (TypeError, ValueError):
        importance = _DEFAULT_IMPORTANCE
    importance = max(0.0, min(1.0, importance))

    action = str(obj.get("action", "")).strip().lower()
    # Some models return multi-word or piped actions; take the first valid token.
    if action not in ACTIONS:
        action = next((tok for tok in re.split(r"[\s|/,]+", action) if tok in ACTIONS), "")
    # If the model gave no valid action, derive it from the score (keeps policy
    # consistent with the importance number it reported).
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


def parse_score(text: str, cfg: Config) -> ScoreResult:
    """Parse raw model text into a ScoreResult, with a safe default on failure."""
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


def score_segment(
    client: LLMClient,
    cfg: Config,
    task: str,
    segment_text: str,
) -> ScoreResult:
    """Score one segment via the cheap model. One repair retry on parse failure."""
    prompt = SCORING_PROMPT.format(task=task, segment=segment_text)
    messages = [{"role": "user", "content": prompt}]

    result = client.chat(
        model=cfg.scorer_model,
        messages=messages,
        temperature=cfg.scorer_temperature,
        max_tokens=cfg.scorer_max_tokens,
    )
    overhead = result.total_tokens
    parsed = parse_score(result.text, cfg)
    if parsed.parsed_ok:
        return replace(parsed, overhead_tokens=overhead)

    # One repair retry: explicitly demand JSON only.
    repair_messages = messages + [
        {"role": "assistant", "content": result.text},
        {"role": "user", "content": "Return ONLY the JSON object, no prose, no code fences."},
    ]
    retry = client.chat(
        model=cfg.scorer_model,
        messages=repair_messages,
        temperature=cfg.scorer_temperature,
        max_tokens=cfg.scorer_max_tokens,
    )
    overhead += retry.total_tokens
    return replace(parse_score(retry.text, cfg), overhead_tokens=overhead)


_BATCH_PROMPT = """Rate how important EACH numbered segment is to FINISHING the task.
High(0.8-1)=root cause, task goal, constraints, the fix, and any config/code/fixture that \
REVEALS WHY the bug happens. Low(0-0.2)=duplicate logs, linter/format noise, version checks, \
abandoned dead-ends, distractions ruled out. Mid(0.3-0.7)=helpful background.
Task: {task}

Segments:
{segments}

Return ONLY a JSON array of {n} objects in order, each:
{{"id":<int>,"importance":0-1,"action":"discard|compress|summarize|preserve_exact","compressed":"<=15 words"}}"""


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
                    obj = json.loads(cleaned[start : i + 1])
                    return obj if isinstance(obj, list) else None
                except json.JSONDecodeError:
                    return None
    return None


def score_segments(client: LLMClient, cfg: Config, task: str, segment_texts):
    """Score many segments per call to amortize the prompt (cheap overhead).

    Returns (list[ScoreResult], overhead_tokens). Falls back to per-segment
    scoring for any batch the model fails to return cleanly, so a malformed
    array never loses segments.
    """
    texts = list(segment_texts)
    results: list = [None] * len(texts)
    overhead = 0
    batch_size = cfg.scorer_batch_size

    for start in range(0, len(texts), batch_size):
        group = texts[start : start + batch_size]
        numbered = "\n".join(f"[{i}] {t}" for i, t in enumerate(group))
        prompt = _BATCH_PROMPT.format(task=task, segments=numbered, n=len(group))
        # Output budget scales with batch size; ~40 tokens per object.
        out = client.chat(
            model=cfg.scorer_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=cfg.scorer_temperature,
            max_tokens=min(cfg.scorer_max_tokens, 60 * len(group) + 80),
        )
        overhead += out.total_tokens
        arr = _extract_json_array(out.text)
        if isinstance(arr, list) and len(arr) == len(group):
            for i, obj in enumerate(arr):
                results[start + i] = _coerce(obj if isinstance(obj, dict) else {}, cfg)
        else:
            # Fallback: score this group one segment at a time.
            for i, t in enumerate(group):
                single = score_segment(client, cfg, task, t)
                overhead += single.overhead_tokens
                results[start + i] = single

    # Guard against any None (shouldn't happen) with a safe default.
    for i, r in enumerate(results):
        if r is None:
            results[i] = ScoreResult(0.5, "summarize", "missing", "", False)
    return results, overhead


def resolve_scorer_model(client: LLMClient, cfg: Config) -> str:
    """Return the preferred scorer model if it loads, else the fallback.

    Raises RuntimeError if neither loads, so preflight fails loudly.
    """
    if client.model_available(cfg.scorer_model):
        return cfg.scorer_model
    if client.model_available(cfg.scorer_fallback_model):
        return cfg.scorer_fallback_model
    raise RuntimeError(
        f"Neither scorer '{cfg.scorer_model}' nor fallback "
        f"'{cfg.scorer_fallback_model}' could be loaded at {cfg.base_url}"
    )
