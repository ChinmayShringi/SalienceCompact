"""Main evaluation loop for the LoCoMo benchmark.

For each (method, budget, conversation), builds or loads a cached memory,
then answers all QA items from that fixed memory. Writes one JSONL row per
QA item with prediction, F1, exact match, and evidence coverage metrics.

Usage:
  python eval/answer_runner.py \
    --data data/locomo10.json \
    --config configs/debug_qwen7b.yaml \
    --methods recency uniform salience \
    --budgets 2000 \
    --categories 1 4 \
    --out results/predictions/smoke_qwen7b.jsonl \
    --max-convs 1 \
    --max-qa-per-conv 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.recency import RecencyBuilder
from baselines.summary import SummaryBuilder
from baselines.uniform import UniformBuilder
from eval.cache import load_memory, memory_path, save_memory
from eval.locomo_loader import load_locomo
from eval.metrics import (
    evidence_source_coverage,
    evidence_verbatim_coverage,
    exact_match,
    token_f1,
)
from salience.compactors import ContextBuilder, SalienceCompactBuilder
from salience.config import BenchConfig, load_config
from salience.llm_client import LLMClient
from salience.prompts import ANSWER_PROMPT_TEMPLATE
from salience.tokens import count_tokens


class RunInvalidError(RuntimeError):
    """Raised when health check detects an invalid model server response."""


def _build_builder(method: str, client: LLMClient, cfg: BenchConfig) -> ContextBuilder:
    if method == "recency":
        return RecencyBuilder()
    if method == "uniform":
        return UniformBuilder()
    if method == "summary":
        return SummaryBuilder(client, cfg)
    if method == "salience":
        return SalienceCompactBuilder(client, cfg)
    raise ValueError(f"Unknown method: {method!r}. Choose from recency, uniform, summary, salience.")


def _call_answer_model(client: LLMClient, cfg: BenchConfig, memory: str, question: str) -> str:
    prompt = ANSWER_PROMPT_TEMPLATE.format(memory=memory, question=question)
    result = client.chat(
        model=cfg.model,
        messages=[{"role": "user", "content": prompt}],
        temperature=cfg.answer_temperature,
        max_tokens=cfg.answer_max_tokens,
    )
    return result.text.strip()


def _health_check(batch: list[dict], method: str, budget: int) -> None:
    """Raise RunInvalidError if the batch shows signs of a broken model server."""
    if not batch:
        return
    empty_count = sum(1 for r in batch if r["empty_answer"])
    empty_rate = empty_count / len(batch)
    if empty_rate > 0.05:
        raise RunInvalidError(
            f"[{method}/{budget}] empty answer rate {empty_rate:.1%} > 5% "
            f"after {len(batch)} answers - run invalid"
        )
    avg_len = sum(count_tokens(r["prediction"]) for r in batch) / len(batch)
    if avg_len < 2:
        raise RunInvalidError(
            f"[{method}/{budget}] mean answer length {avg_len:.1f} tokens < 2 "
            f"- model may not be responding"
        )


def run_answers(
    data_path: str,
    config_path: str,
    methods: list[str],
    budgets: list[int],
    out_path: str,
    categories: list[int] | None = None,
    results_dir: str = "results",
    max_convs: int | None = None,
    max_qa_per_conv: int | None = None,
) -> None:
    cfg = load_config(config_path)
    client = LLMClient(cfg)  # type: ignore[arg-type]
    results_path = Path(results_dir)
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    conversations = load_locomo(data_path)
    if max_convs:
        conversations = conversations[:max_convs]

    total_written = 0

    with out_file.open("w", encoding="utf-8") as fout:
        for method in methods:
            builder = _build_builder(method, client, cfg)

            for budget in budgets:
                print(f"\n[{method}/{budget}] starting", flush=True)
                health_batch: list[dict] = []

                for conv in conversations:
                    # Build or load cached memory (question-agnostic).
                    cache_p = memory_path(results_path, cfg.model, method, budget, conv.conversation_id)
                    memory = load_memory(cache_p)
                    if memory is None:
                        print(f"  building memory for {conv.conversation_id}...", flush=True)
                        memory = builder.build_memory(conv, budget)
                        save_memory(cache_p, memory)
                    else:
                        print(f"  loaded cached memory for {conv.conversation_id}", flush=True)

                    # Retrieve dia_id tracking from SalienceCompactBuilder if available.
                    preserved_ids: frozenset = frozenset()
                    compressed_ids: frozenset = frozenset()
                    if isinstance(builder, SalienceCompactBuilder):
                        preserved_ids = builder.last_preserved_dia_ids
                        compressed_ids = builder.last_compressed_dia_ids

                    # Filter QA items by category.
                    qa_items = list(conv.qa_items)
                    if categories:
                        qa_items = [q for q in qa_items if q.category in categories]
                    if max_qa_per_conv:
                        qa_items = qa_items[:max_qa_per_conv]

                    final_tokens = count_tokens(memory)

                    for qa in qa_items:
                        prediction = _call_answer_model(client, cfg, memory, qa.question)
                        is_empty = not prediction or prediction.lower() in {"", "i don't know", "i don't know."}

                        f1 = token_f1(prediction, qa.answer)
                        em = exact_match(prediction, qa.answer)
                        src_cov = evidence_source_coverage(
                            preserved_ids, compressed_ids, qa.evidence_dia_ids
                        )
                        verb_cov = evidence_verbatim_coverage(preserved_ids, qa.evidence_dia_ids)

                        row = {
                            "method": method,
                            "budget": budget,
                            "conversation_id": conv.conversation_id,
                            "question_id": qa.question_id,
                            "category": qa.category,
                            "category_name": qa.category_name,
                            "question": qa.question,
                            "gold_answer": qa.answer,
                            "prediction": prediction,
                            "f1": round(f1, 4),
                            "exact_match": em,
                            "evidence_source_coverage": round(src_cov, 4) if src_cov >= 0 else -1.0,
                            "evidence_verbatim_coverage": round(verb_cov, 4) if verb_cov >= 0 else -1.0,
                            "final_context_tokens": final_tokens,
                            "empty_answer": is_empty,
                            "selected_chunk_ids": [],
                            "preserved_dia_ids": sorted(preserved_ids),
                            "compressed_dia_ids": sorted(compressed_ids),
                            "model": cfg.model,
                        }
                        fout.write(json.dumps(row) + "\n")
                        total_written += 1
                        health_batch.append(row)

                        # Health check every 20 answers.
                        if len(health_batch) >= 20:
                            _health_check(health_batch, method, budget)
                            health_batch = []

                # Final health check for the tail of this method/budget run.
                if health_batch:
                    _health_check(health_batch, method, budget)

    print(f"\nDone. {total_written} rows written to {out_path}", flush=True)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoCoMo answer runner")
    p.add_argument("--data", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--methods", nargs="+", default=["recency", "uniform", "salience"])
    p.add_argument("--budgets", nargs="+", type=int, default=[2000])
    p.add_argument("--categories", nargs="+", type=int, default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--max-convs", type=int, default=None)
    p.add_argument("--max-qa-per-conv", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_answers(
        data_path=args.data,
        config_path=args.config,
        methods=args.methods,
        budgets=args.budgets,
        out_path=args.out,
        categories=args.categories,
        results_dir=args.results_dir,
        max_convs=args.max_convs,
        max_qa_per_conv=args.max_qa_per_conv,
    )
