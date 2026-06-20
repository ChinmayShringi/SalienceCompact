"""Tests for answer_runner, health_check, and aggregate - no model calls."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.answer_runner import _health_check, RunInvalidError
from eval.aggregate import aggregate
import pytest


# --------------------------------------------------------------------------- #
# _health_check                                                                #
# --------------------------------------------------------------------------- #

def _row(prediction="Boston Massachusetts", empty=False):
    return {"prediction": prediction, "empty_answer": empty, "f1": 0.5, "exact_match": False}


def test_health_check_passes_clean_batch():
    batch = [_row("Boston Massachusetts") for _ in range(20)]
    _health_check(batch, "recency", 2000)  # should not raise


def test_health_check_raises_on_high_empty_rate():
    batch = [_row("", empty=True) for _ in range(10)] + [_row() for _ in range(10)]
    with pytest.raises(RunInvalidError, match="empty answer rate"):
        _health_check(batch, "recency", 2000)


def test_health_check_raises_on_short_answers():
    batch = [_row("x") for _ in range(20)]  # 1 token each
    with pytest.raises(RunInvalidError, match="mean answer length"):
        _health_check(batch, "recency", 2000)


def test_health_check_empty_batch_passes():
    _health_check([], "recency", 2000)  # no data -> no error


# --------------------------------------------------------------------------- #
# aggregate                                                                    #
# --------------------------------------------------------------------------- #

def _write_predictions(rows: list[dict]) -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False, mode="w")
    for r in rows:
        tmp.write(json.dumps(r) + "\n")
    tmp.close()
    return tmp.name


def _make_row(method="recency", budget=2000, category=4, f1=0.5, em=True):
    return {
        "method": method,
        "budget": budget,
        "category": category,
        "category_name": "open_domain",
        "question_id": "q0",
        "conversation_id": "conv_0",
        "question": "q",
        "gold_answer": "Boston",
        "prediction": "Boston",
        "f1": f1,
        "exact_match": em,
        "evidence_source_coverage": 1.0,
        "evidence_verbatim_coverage": 0.5,
        "final_context_tokens": 100,
        "empty_answer": False,
        "selected_chunk_ids": [],
        "preserved_dia_ids": [],
        "compressed_dia_ids": [],
        "model": "Qwen/Qwen2.5-7B-Instruct",
    }


def test_aggregate_writes_csv_and_md():
    rows = [_make_row("recency", 2000, 4, 0.5), _make_row("salience", 2000, 4, 0.8)]
    pred_path = _write_predictions(rows)
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = f"{tmpdir}/summary.csv"
        md_path = f"{tmpdir}/summary.md"
        aggregate(pred_path, csv_path, md_path)
        assert Path(csv_path).exists()
        assert Path(md_path).exists()
        csv_text = Path(csv_path).read_text()
        assert "recency" in csv_text
        assert "salience" in csv_text


def test_aggregate_computes_mean_f1():
    rows = [
        _make_row(f1=0.6),
        _make_row(f1=0.4),
    ]
    pred_path = _write_predictions(rows)
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = f"{tmpdir}/summary.csv"
        md_path = f"{tmpdir}/summary.md"
        aggregate(pred_path, csv_path, md_path)
        csv_text = Path(csv_path).read_text()
        assert "0.5" in csv_text  # mean of 0.6 and 0.4


def test_aggregate_includes_all_category_row():
    rows = [_make_row(category=1, f1=0.7), _make_row(category=4, f1=0.3)]
    pred_path = _write_predictions(rows)
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = f"{tmpdir}/summary.csv"
        md_path = f"{tmpdir}/summary.md"
        aggregate(pred_path, csv_path, md_path)
        csv_text = Path(csv_path).read_text()
        assert "all" in csv_text


def test_aggregate_multiple_methods_and_budgets():
    rows = (
        [_make_row("recency", 1000, 4, 0.3)] +
        [_make_row("recency", 2000, 4, 0.5)] +
        [_make_row("salience", 1000, 4, 0.4)] +
        [_make_row("salience", 2000, 4, 0.7)]
    )
    pred_path = _write_predictions(rows)
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = f"{tmpdir}/summary.csv"
        md_path = f"{tmpdir}/summary.md"
        aggregate(pred_path, csv_path, md_path)
        lines = Path(csv_path).read_text().strip().split("\n")
        # header + 4 category rows + 4 "all" rows = 9 lines
        assert len(lines) >= 5
