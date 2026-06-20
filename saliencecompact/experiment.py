"""Run all compaction modes over a trajectory and collect comparable metrics.

For each mode we compact the (overflowing) history, ask the consumer model the
probe question on the compacted history, and record cost and success. Cost is
compaction overhead plus downstream consumer tokens, so a mode pays both for
expensive scoring and for a bloated compacted history.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from .compactors import (
    CompactionResult,
    decisions_to_dicts,
    mode_A_none,
    mode_B_naive_summary,
    mode_C_recency_cut,
    mode_D_salience,
)
from .config import Config
from .llm import LLMClient
from .metrics import ask_consumer, compression_ratio, keyword_coverage, keyword_hit
from .trajectory import Trajectory, load_trajectory


@dataclass(frozen=True)
class TrialResult:
    """One mode, one trial."""

    mode: str
    compacted_tokens: int
    overhead_tokens: int
    consumer_tokens: int
    total_tokens: int
    needle_lexical_present: bool
    needle_coverage: float
    success: bool
    distraction_avoided: bool
    answer: str


@dataclass(frozen=True)
class ModeSummary:
    """Aggregated metrics for a mode across trials."""

    mode: str
    trials: int
    success_rate: float
    needle_lexical_rate: float
    mean_total_tokens: float
    stdev_total_tokens: float
    mean_compacted_tokens: float
    mean_overhead_tokens: float
    compression_ratio: float
    success_per_1k_tokens: float
    sample_answer: str
    decisions: list = field(default_factory=list)


def _compact(client, cfg, traj, mode) -> CompactionResult:
    history = traj.probe_segments
    if mode == "A":
        return mode_A_none(history)
    if mode == "B":
        return mode_B_naive_summary(client, cfg, traj.task, history)
    if mode == "C":
        return mode_C_recency_cut(cfg, history)
    if mode == "D":
        return mode_D_salience(client, cfg, traj.task, history)
    raise ValueError(f"unknown mode {mode!r}")


def run_mode(
    client: LLMClient,
    cfg: Config,
    traj: Trajectory,
    mode: str,
    trials: int,
    original_tokens: int,
):
    """Run one mode for ``trials`` trials. Returns (ModeSummary, [TrialResult])."""
    trial_results = []
    last_decisions = []
    for _ in range(trials):
        compaction = _compact(client, cfg, traj, mode)
        if compaction.decisions:
            last_decisions = decisions_to_dicts(compaction.decisions)
        verdict = ask_consumer(
            client,
            cfg,
            compacted_text=compaction.compacted_text,
            task=traj.task,
            probe_question=traj.probe_question,
            needle_keywords=traj.needle_keywords,
            distraction_keywords=traj.distraction_keywords,
        )
        compacted_tokens = compaction.compacted_tokens
        total = compaction.overhead_tokens + verdict.tokens
        trial_results.append(
            TrialResult(
                mode=compaction.mode,
                compacted_tokens=compacted_tokens,
                overhead_tokens=compaction.overhead_tokens,
                consumer_tokens=verdict.tokens,
                total_tokens=total,
                needle_lexical_present=keyword_hit(
                    compaction.compacted_text, traj.needle_keywords
                ),
                needle_coverage=keyword_coverage(
                    compaction.compacted_text, traj.needle_keywords
                ),
                success=verdict.success,
                distraction_avoided=verdict.distraction_avoided,
                answer=verdict.answer,
            )
        )

    summary = _summarize(trial_results, original_tokens, last_decisions)
    return summary, trial_results


def _summarize(trials, original_tokens, decisions) -> ModeSummary:
    n = len(trials)
    totals = [t.total_tokens for t in trials]
    success_rate = sum(1 for t in trials if t.success) / n
    mean_total = statistics.mean(totals)
    mean_compacted = statistics.mean(t.compacted_tokens for t in trials)
    return ModeSummary(
        mode=trials[0].mode,
        trials=n,
        success_rate=success_rate,
        needle_lexical_rate=sum(1 for t in trials if t.needle_lexical_present) / n,
        mean_total_tokens=mean_total,
        stdev_total_tokens=statistics.stdev(totals) if n > 1 else 0.0,
        mean_compacted_tokens=mean_compacted,
        mean_overhead_tokens=statistics.mean(t.overhead_tokens for t in trials),
        compression_ratio=compression_ratio(original_tokens, int(mean_compacted)),
        success_per_1k_tokens=(success_rate / mean_total * 1000) if mean_total else 0.0,
        sample_answer=trials[0].answer,
        decisions=decisions,
    )


def run_experiment(
    cfg: Config,
    trajectory_path: str,
    modes=("B", "C", "D"),
    trials: int = 3,
) -> dict:
    """Run the full comparison and return a JSON-serializable results dict."""
    from .tokens import count_tokens
    from .trajectory import segments_to_text

    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")

    client = LLMClient(cfg)
    traj = load_trajectory(trajectory_path)
    original_tokens = count_tokens(segments_to_text(traj.probe_segments))

    summaries = {}
    per_trial = {}
    for mode in modes:
        summary, trial_results = run_mode(client, cfg, traj, mode, trials, original_tokens)
        summaries[mode] = summary
        per_trial[mode] = trial_results

    return {
        "trajectory": trajectory_path,
        "task": traj.task,
        "original_tokens": original_tokens,
        "context_budget": cfg.context_budget_tokens,
        "scorer_model": cfg.scorer_model,
        "consumer_model": cfg.consumer_model,
        "trials": trials,
        "summaries": {m: _summary_to_dict(s) for m, s in summaries.items()},
        "per_trial": {m: [_trial_to_dict(t) for t in ts] for m, ts in per_trial.items()},
    }


def _summary_to_dict(s: ModeSummary) -> dict:
    return {
        "mode": s.mode,
        "trials": s.trials,
        "success_rate": round(s.success_rate, 3),
        "needle_lexical_rate": round(s.needle_lexical_rate, 3),
        "mean_total_tokens": round(s.mean_total_tokens, 1),
        "stdev_total_tokens": round(s.stdev_total_tokens, 1),
        "mean_compacted_tokens": round(s.mean_compacted_tokens, 1),
        "mean_overhead_tokens": round(s.mean_overhead_tokens, 1),
        "compression_ratio": round(s.compression_ratio, 3),
        "success_per_1k_tokens": round(s.success_per_1k_tokens, 4),
        "sample_answer": s.sample_answer,
        "decisions": s.decisions,
    }


def _trial_to_dict(t: TrialResult) -> dict:
    return {
        "mode": t.mode,
        "compacted_tokens": t.compacted_tokens,
        "overhead_tokens": t.overhead_tokens,
        "consumer_tokens": t.consumer_tokens,
        "total_tokens": t.total_tokens,
        "needle_lexical_present": t.needle_lexical_present,
        "needle_coverage": round(t.needle_coverage, 3),
        "success": t.success,
        "distraction_avoided": t.distraction_avoided,
        "answer": t.answer,
    }
