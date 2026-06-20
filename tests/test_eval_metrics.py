"""Tests for eval/metrics.py and eval/cache.py."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.metrics import (
    normalize_answer,
    token_f1,
    exact_match,
    evidence_source_coverage,
    evidence_verbatim_coverage,
)
from eval.cache import memory_path, load_memory, save_memory


# --------------------------------------------------------------------------- #
# normalize_answer                                                             #
# --------------------------------------------------------------------------- #

def test_normalize_lowercases():
    assert normalize_answer("BOSTON") == "boston"


def test_normalize_removes_articles():
    assert normalize_answer("a cat sat on the mat") == "cat sat on mat"


def test_normalize_removes_punctuation():
    assert normalize_answer("Boston, MA.") == "boston ma"


# --------------------------------------------------------------------------- #
# token_f1                                                                     #
# --------------------------------------------------------------------------- #

def test_f1_perfect_match():
    assert token_f1("Boston", "Boston") == 1.0


def test_f1_no_overlap():
    assert token_f1("Boston", "London") == 0.0


def test_f1_partial_overlap():
    f1 = token_f1("Boston in March", "Boston")
    assert 0.0 < f1 < 1.0


def test_f1_both_empty():
    assert token_f1("", "") == 1.0


def test_f1_prediction_empty():
    assert token_f1("", "Boston") == 0.0


def test_f1_ground_truth_empty():
    assert token_f1("Boston", "") == 0.0


def test_f1_ignores_articles():
    assert token_f1("the cat", "a cat") == 1.0


# --------------------------------------------------------------------------- #
# exact_match                                                                  #
# --------------------------------------------------------------------------- #

def test_em_exact():
    assert exact_match("Boston", "Boston") is True


def test_em_normalized():
    assert exact_match("the Boston.", "Boston") is True


def test_em_order_agnostic():
    assert exact_match("March Boston", "Boston March") is True


def test_em_partial_fails():
    assert exact_match("Boston in March", "Boston") is False


# --------------------------------------------------------------------------- #
# evidence coverage                                                            #
# --------------------------------------------------------------------------- #

def test_source_coverage_full():
    preserved = frozenset({"D1:1", "D1:2"})
    compressed = frozenset({"D2:1"})
    gold = ("D1:1", "D2:1")
    assert evidence_source_coverage(preserved, compressed, gold) == 1.0


def test_source_coverage_partial():
    preserved = frozenset({"D1:1"})
    compressed = frozenset()
    gold = ("D1:1", "D2:1")
    assert evidence_source_coverage(preserved, compressed, gold) == 0.5


def test_source_coverage_none():
    assert evidence_source_coverage(frozenset(), frozenset(), ("D1:1",)) == 0.0


def test_source_coverage_empty_gold():
    assert evidence_source_coverage(frozenset({"D1:1"}), frozenset(), ()) == -1.0


def test_verbatim_coverage_full():
    preserved = frozenset({"D1:1", "D1:2"})
    gold = ("D1:1", "D1:2")
    assert evidence_verbatim_coverage(preserved, gold) == 1.0


def test_verbatim_coverage_partial():
    preserved = frozenset({"D1:1"})
    gold = ("D1:1", "D1:2")
    assert evidence_verbatim_coverage(preserved, gold) == 0.5


def test_verbatim_coverage_empty_gold():
    assert evidence_verbatim_coverage(frozenset(), ()) == -1.0


# --------------------------------------------------------------------------- #
# cache                                                                        #
# --------------------------------------------------------------------------- #

def test_cache_path_structure():
    p = memory_path(Path("/results"), "meta-llama/Llama-3.1-70B-Instruct", "salience", 2000, "conv_0")
    assert "meta_llama_Llama_3_1_70B_Instruct" in str(p)
    assert "salience" in str(p)
    assert "2000" in str(p)
    assert "conv_0.txt" in str(p)


def test_cache_roundtrip():
    with tempfile.TemporaryDirectory() as tmpdir:
        p = memory_path(Path(tmpdir), "Qwen/Qwen2.5-7B", "recency", 1000, "conv_1")
        assert load_memory(p) is None
        save_memory(p, "hello memory")
        assert load_memory(p) == "hello memory"


def test_cache_creates_parent_dirs():
    with tempfile.TemporaryDirectory() as tmpdir:
        p = memory_path(Path(tmpdir), "model", "uniform", 4000, "conv_5")
        save_memory(p, "content")
        assert p.exists()
