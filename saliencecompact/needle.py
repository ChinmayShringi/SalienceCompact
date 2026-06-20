"""Needle-preservation probe (plan.md Section 7).

Plant a known critical fact early, pad the history with noise until it overflows,
compact with each mode, then ask "what was the root cause?". Measure how often
each mode preserves the needle. This is fast, runs many trials, and yields a
clean believability number even if full task runs are flaky.
"""

from __future__ import annotations

import json
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

from .compactors import (
    mode_A_none,
    mode_B_naive_summary,
    mode_C_recency_cut,
    mode_D_salience,
)
from .config import Config
from .llm import LLMClient
from .metrics import ask_consumer, keyword_hit
from .trajectory import Segment


@dataclass(frozen=True)
class NeedleConfig:
    task: str
    probe_question: str
    needle: Segment
    needle_keywords: tuple
    noise_pool: tuple


def load_needle(path: str | Path) -> NeedleConfig:
    data = json.loads(Path(path).read_text())
    for key in ("task", "probe_question", "needle", "noise_pool"):
        if key not in data:
            raise ValueError(f"needle config missing required key {key!r}")
    nd = data["needle"]
    if "content" not in nd:
        raise ValueError("needle config 'needle' missing 'content'")
    if not isinstance(data["noise_pool"], list) or not data["noise_pool"]:
        raise ValueError("needle config 'noise_pool' must be a non-empty list")
    needle = Segment(
        id=0,
        role=str(nd.get("role", "assistant")),
        type=str(nd.get("type", "fix")),
        content=str(nd["content"]),
    )
    noise = tuple(
        Segment(id=i + 1, role=str(n.get("role", "user")), type=str(n["type"]), content=str(n["content"]))
        for i, n in enumerate(data["noise_pool"])
    )
    return NeedleConfig(
        task=str(data["task"]),
        probe_question=str(data["probe_question"]),
        needle=needle,
        needle_keywords=tuple(data.get("needle_keywords", [])),
        noise_pool=noise,
    )


def build_history(nc: NeedleConfig, n_noise: int, seed: int):
    """Place the needle early, then n_noise noise segments in a seeded order.

    The needle sits at index 1 (after one lead-in noise segment) so it is firmly
    in the "old" region that recency-based cutting discards.
    """
    if n_noise < 1:
        raise ValueError(f"n_noise must be >= 1, got {n_noise}")
    if not nc.noise_pool:
        raise ValueError("noise_pool is empty; cannot build history")
    rng = random.Random(seed)
    pool = list(nc.noise_pool)
    chosen = [rng.choice(pool) for _ in range(n_noise)]
    lead = chosen[:1]
    rest = chosen[1:]
    ordered = lead + [nc.needle] + rest
    # Reassign ids in order for stable logging.
    return [Segment(id=i, role=s.role, type=s.type, content=s.content) for i, s in enumerate(ordered)]


def _compact(client, cfg, nc, history, mode):
    if mode == "A":
        return mode_A_none(history)
    if mode == "B":
        return mode_B_naive_summary(client, cfg, nc.task, history)
    if mode == "C":
        return mode_C_recency_cut(cfg, history)
    if mode == "D":
        return mode_D_salience(client, cfg, nc.task, history)
    raise ValueError(f"unknown mode {mode!r}")


@dataclass(frozen=True)
class MultiNeedleConfig:
    task: str
    probe_question: str
    needles: tuple  # tuple of (key, Segment)
    noise_pool: tuple


def load_multi_needle(path: str | Path) -> MultiNeedleConfig:
    data = json.loads(Path(path).read_text())
    for key in ("task", "needles", "noise_pool"):
        if key not in data:
            raise ValueError(f"multi-needle config missing required key {key!r}")
    if not isinstance(data["needles"], list) or not data["needles"]:
        raise ValueError("'needles' must be a non-empty list")
    if not isinstance(data["noise_pool"], list) or not data["noise_pool"]:
        raise ValueError("'noise_pool' must be a non-empty list")
    needles = tuple(
        (str(n["key"]), Segment(id=i, role="assistant", type=str(n.get("type", "reasoning")), content=str(n["content"])))
        for i, n in enumerate(data["needles"])
    )
    noise = tuple(
        Segment(id=1000 + i, role=str(n.get("role", "user")), type=str(n["type"]), content=str(n["content"]))
        for i, n in enumerate(data["noise_pool"])
    )
    return MultiNeedleConfig(
        task=str(data["task"]),
        probe_question=str(data.get("probe_question", "")),
        needles=needles,
        noise_pool=noise,
    )


def build_multi_history(mc: MultiNeedleConfig, n_noise: int, seed: int):
    """Interleave the K needles among n_noise noise segments in a seeded order.

    Needles are spread across the EARLY and MIDDLE of the history (not the tail),
    so recency cutting drops them and uniform summary must compress all of them
    together. Returns the ordered Segment list.
    """
    if n_noise < len(mc.needles):
        raise ValueError("n_noise must be >= number of needles")
    rng = random.Random(seed)
    noise = [rng.choice(mc.noise_pool) for _ in range(n_noise)]
    # Insert needles at evenly spaced positions within the first 70% of history.
    items = list(noise)
    span = int(len(items) * 0.7) or 1
    step = max(1, span // len(mc.needles))
    for idx, (_, seg) in enumerate(mc.needles):
        pos = min(len(items), idx * step + 1)
        items.insert(pos, seg)
    return [Segment(id=i, role=s.role, type=s.type, content=s.content) for i, s in enumerate(items)]


def run_multi_needle(
    cfg: Config,
    path: str,
    modes=("B", "C", "D"),
    trials: int = 6,
    n_noise: int = 24,
) -> dict:
    """Measure multi-fact preservation: fraction of K distinct needles retained.

    This is a deterministic lexical measure (no consumer call): for each mode we
    compact the history and count how many of the K needle key-phrases survive.
    Uniform summary must compress all facts together and tends to shed some;
    SalienceCompact preserves each high-scoring segment verbatim.
    """
    client = LLMClient(cfg)
    mc = load_multi_needle(path)
    keys = [k for k, _ in mc.needles]

    class _NC:  # adapter so _compact can reuse the single-needle dispatcher
        task = mc.task

    per_mode = {m: {"frac": [], "tokens": []} for m in modes}
    for trial in range(trials):
        history = build_multi_history(mc, n_noise=n_noise, seed=2000 + trial)
        for mode in modes:
            result = _compact(client, cfg, _NC, history, mode)
            retained = sum(1 for k in keys if k.lower() in result.compacted_text.lower())
            per_mode[mode]["frac"].append(retained / len(keys))
            per_mode[mode]["tokens"].append(result.overhead_tokens + result.compacted_tokens)

    summaries = {}
    for mode, d in per_mode.items():
        n = len(d["frac"])
        summaries[mode] = {
            "mode": mode,
            "trials": n,
            "needles": len(keys),
            "mean_preservation_fraction": round(sum(d["frac"]) / n, 3),
            "mean_total_tokens": round(statistics.mean(d["tokens"]), 1),
        }
    return {
        "config": path,
        "context_budget": cfg.context_budget_tokens,
        "scorer_model": cfg.scorer_model,
        "trials": trials,
        "n_noise": n_noise,
        "num_needles": len(keys),
        "summaries": summaries,
    }


def run_needle(
    cfg: Config,
    needle_path: str,
    modes=("B", "C", "D"),
    trials: int = 10,
    n_noise: int = 16,
) -> dict:
    """Run the needle probe across many trials and aggregate per-mode rates."""
    client = LLMClient(cfg)
    nc = load_needle(needle_path)

    per_mode = {m: {"lexical": [], "consumer": [], "tokens": []} for m in modes}
    for trial in range(trials):
        history = build_history(nc, n_noise=n_noise, seed=1000 + trial)
        for mode in modes:
            result = _compact(client, cfg, nc, history, mode)
            lexical = keyword_hit(result.compacted_text, nc.needle_keywords)
            verdict = ask_consumer(
                client,
                cfg,
                compacted_text=result.compacted_text,
                task=nc.task,
                probe_question=nc.probe_question,
                needle_keywords=nc.needle_keywords,
                distraction_keywords=(),
            )
            per_mode[mode]["lexical"].append(1 if lexical else 0)
            per_mode[mode]["consumer"].append(1 if verdict.needle_retained else 0)
            per_mode[mode]["tokens"].append(result.overhead_tokens + verdict.tokens)

    summaries = {}
    for mode, data in per_mode.items():
        n = len(data["lexical"])
        summaries[mode] = {
            "mode": mode,
            "trials": n,
            "lexical_preservation_rate": round(sum(data["lexical"]) / n, 3),
            "consumer_recall_rate": round(sum(data["consumer"]) / n, 3),
            "mean_total_tokens": round(statistics.mean(data["tokens"]), 1),
        }

    return {
        "needle": needle_path,
        "context_budget": cfg.context_budget_tokens,
        "scorer_model": cfg.scorer_model,
        "consumer_model": cfg.consumer_model,
        "trials": trials,
        "n_noise": n_noise,
        "summaries": summaries,
    }
