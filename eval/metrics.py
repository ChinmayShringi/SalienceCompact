"""Evaluation metrics for the LoCoMo benchmark.

Implements F1, exact match, and evidence coverage following the LoCoMo
evaluation rubric. The token F1 algorithm matches SQuAD / LoCoMo conventions.

TODO: once external/LoCoMo is cloned, swap normalize_answer and token_f1 with
the official implementations from external/LoCoMo/task_eval/evaluate_qa.py.
"""

from __future__ import annotations

import re
import string
from collections import Counter


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------

_ARTICLES = {"a", "an", "the"}


def normalize_answer(text: str) -> str:
    """Lowercase, remove punctuation and articles, collapse whitespace."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = [w for w in text.split() if w not in _ARTICLES]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Token F1 (SQuAD-style)
# ---------------------------------------------------------------------------

def token_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-overlap F1 between a prediction and a ground truth answer."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


# ---------------------------------------------------------------------------
# Exact match
# ---------------------------------------------------------------------------

def exact_match(prediction: str, ground_truth: str) -> bool:
    """Normalized exact match (order-agnostic token set comparison)."""
    pred_set = set(normalize_answer(prediction).split())
    gold_set = set(normalize_answer(ground_truth).split())
    return pred_set == gold_set


# ---------------------------------------------------------------------------
# Evidence coverage
# ---------------------------------------------------------------------------

def evidence_source_coverage(
    preserved_dia_ids: frozenset,
    compressed_dia_ids: frozenset,
    gold_dia_ids: tuple,
) -> float:
    """Fraction of gold evidence dia_ids that appear in memory (verbatim OR compressed).

    Returns -1.0 if gold_dia_ids is empty (metric not applicable).
    """
    if not gold_dia_ids:
        return -1.0
    covered = sum(
        1 for d in gold_dia_ids
        if d in preserved_dia_ids or d in compressed_dia_ids
    )
    return covered / len(gold_dia_ids)


def evidence_verbatim_coverage(
    preserved_dia_ids: frozenset,
    gold_dia_ids: tuple,
) -> float:
    """Fraction of gold evidence dia_ids preserved exactly (verbatim).

    Returns -1.0 if gold_dia_ids is empty.
    """
    if not gold_dia_ids:
        return -1.0
    covered = sum(1 for d in gold_dia_ids if d in preserved_dia_ids)
    return covered / len(gold_dia_ids)
