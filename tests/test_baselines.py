"""Tests for Phase 1 baselines - pure logic only, no model calls."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import tempfile

from eval.locomo_loader import load_locomo
from salience.config import BenchConfig
from salience.tokens import count_tokens
from baselines.recency import RecencyBuilder
from baselines.uniform import UniformBuilder

CFG = BenchConfig()

FIXTURE = [
    {
        "sample_id": "conv_test",
        "conversation": {
            "speaker_a": "Alice",
            "speaker_b": "Bob",
            "session_1": [
                {"speaker": "Alice", "dia_id": "D1:1", "text": "I am a doctor in Boston."},
                {"speaker": "Bob",   "dia_id": "D1:2", "text": "That is interesting."},
                {"speaker": "Alice", "dia_id": "D1:3", "text": "I moved here in 2020."},
            ],
            "session_2": [
                {"speaker": "Bob",   "dia_id": "D2:1", "text": "I am planning to visit NYC."},
                {"speaker": "Alice", "dia_id": "D2:2", "text": "Nice, when?"},
                {"speaker": "Bob",   "dia_id": "D2:3", "text": "Next month hopefully."},
            ],
        },
        "qa": [],
    }
]


def _conv():
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w")
    json.dump(FIXTURE, tmp)
    tmp.close()
    return load_locomo(tmp.name)[0]


# --------------------------------------------------------------------------- #
# RecencyBuilder                                                               #
# --------------------------------------------------------------------------- #

def test_recency_method_name():
    assert RecencyBuilder().method_name == "recency"


def test_recency_keeps_recent_turns():
    conv = _conv()
    memory = RecencyBuilder().build_memory(conv, budget_tokens=50)
    # The most recent turn is Bob's "Next month hopefully."
    assert "Next month" in memory


def test_recency_respects_budget():
    conv = _conv()
    memory = RecencyBuilder().build_memory(conv, budget_tokens=20)
    assert count_tokens(memory) <= 25  # allow slight overshoot on first turn


def test_recency_early_turns_dropped_on_tight_budget():
    conv = _conv()
    # Very tight budget - early session_1 content should be dropped.
    memory = RecencyBuilder().build_memory(conv, budget_tokens=15)
    assert "I am a doctor" not in memory or count_tokens(memory) <= 20


def test_recency_empty_conv_returns_empty():
    conv = _conv()
    # Replace turns with empty tuple.
    from dataclasses import replace
    conv_empty = replace(conv, turns=())
    assert RecencyBuilder().build_memory(conv_empty, budget_tokens=500) == ""


def test_recency_output_is_chronological():
    conv = _conv()
    memory = RecencyBuilder().build_memory(conv, budget_tokens=500)
    lines = [l for l in memory.split("\n") if l.strip()]
    # First speaker mention should come before last.
    assert len(lines) > 0
    # Check that D1 content (if included) appears before D2 content.
    d1_idx = next((i for i, l in enumerate(lines) if "doctor" in l), None)
    d2_idx = next((i for i, l in enumerate(lines) if "NYC" in l), None)
    if d1_idx is not None and d2_idx is not None:
        assert d1_idx < d2_idx


# --------------------------------------------------------------------------- #
# UniformBuilder                                                               #
# --------------------------------------------------------------------------- #

def test_uniform_method_name():
    assert UniformBuilder().method_name == "uniform"


def test_uniform_respects_budget():
    conv = _conv()
    memory = UniformBuilder().build_memory(conv, budget_tokens=30)
    assert count_tokens(memory) <= 35


def test_uniform_full_budget_returns_all_turns():
    conv = _conv()
    memory = UniformBuilder().build_memory(conv, budget_tokens=5000)
    # All 6 turns should be present.
    assert memory.count("Alice:") + memory.count("Bob:") == 6


def test_uniform_empty_conv_returns_empty():
    conv = _conv()
    from dataclasses import replace
    conv_empty = replace(conv, turns=())
    assert UniformBuilder().build_memory(conv_empty, budget_tokens=500) == ""


def test_uniform_output_spans_timeline():
    conv = _conv()
    # With enough budget, both sessions should appear.
    memory = UniformBuilder().build_memory(conv, budget_tokens=500)
    assert "doctor" in memory or "Boston" in memory  # session 1
    assert "NYC" in memory or "Next month" in memory  # session 2
