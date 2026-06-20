"""Unit tests for SalienceCompact pure logic (no model calls).

Covers config thresholds, JSON parsing, chunker merging, override rules, policy
assembly, and metrics. The scorer's model call is exercised separately with a
fake client in test_scorer_fake.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from saliencecompact.config import Config, action_for_score
from saliencecompact.chunker import chunk
from saliencecompact.metrics import (
    compression_ratio,
    keyword_coverage,
    keyword_hit,
)
from saliencecompact.policy import assemble, decide, render_segment
from saliencecompact.rules import force_action
from saliencecompact.scorer import ScoreResult, parse_score
from saliencecompact.tokens import count_tokens
from saliencecompact.trajectory import Segment

CFG = Config()


# --- config thresholds -------------------------------------------------------

def test_action_for_score_boundaries():
    assert action_for_score(CFG, 0.0) == "discard"
    assert action_for_score(CFG, 0.19) == "discard"
    assert action_for_score(CFG, 0.20) == "compress"
    assert action_for_score(CFG, 0.49) == "compress"
    assert action_for_score(CFG, 0.50) == "summarize"
    assert action_for_score(CFG, 0.79) == "summarize"
    assert action_for_score(CFG, 0.80) == "preserve_exact"
    assert action_for_score(CFG, 1.0) == "preserve_exact"


def test_with_overrides_is_immutable():
    c2 = CFG.with_overrides(context_budget_tokens=999)
    assert c2.context_budget_tokens == 999
    assert CFG.context_budget_tokens != 999  # original untouched


# --- scorer JSON parsing -----------------------------------------------------

def test_parse_clean_json():
    r = parse_score('{"importance":0.9,"action":"preserve_exact","reason":"x","compressed":""}', CFG)
    assert r.parsed_ok
    assert r.importance == 0.9
    assert r.action == "preserve_exact"


def test_parse_code_fenced_json():
    text = '```json\n{"importance":0.1,"action":"discard","reason":"noise","compressed":""}\n```'
    r = parse_score(text, CFG)
    assert r.parsed_ok
    assert r.action == "discard"


def test_parse_json_with_prose_prefix():
    text = 'Here is the result: {"importance":0.6,"action":"summarize","reason":"ok","compressed":"y"}'
    r = parse_score(text, CFG)
    assert r.parsed_ok
    assert r.action == "summarize"
    assert r.compressed == "y"


def test_parse_clamps_importance():
    r = parse_score('{"importance":5,"action":"preserve_exact"}', CFG)
    assert r.importance == 1.0


def test_parse_piped_action_token():
    r = parse_score('{"importance":0.1,"action":"discard | compress"}', CFG)
    assert r.action == "discard"


def test_parse_invalid_action_derives_from_score():
    r = parse_score('{"importance":0.85,"action":"keepit"}', CFG)
    assert r.action == "preserve_exact"  # derived from 0.85


def test_parse_recovers_valid_object_after_malformed_one():
    # First {...} is malformed; a valid object follows. Parser must find it.
    text = '{bad: , } then {"importance":0.3,"action":"compress","reason":"r","compressed":"c"}'
    r = parse_score(text, CFG)
    assert r.parsed_ok
    assert r.action == "compress"


def test_parse_garbage_returns_safe_default():
    r = parse_score("not json at all", CFG)
    assert not r.parsed_ok
    assert r.action == "summarize"
    assert r.importance == 0.5


# --- chunker -----------------------------------------------------------------

def _seg(i, t, c):
    return Segment(id=i, role="user", type=t, content=c)


def test_chunk_merges_call_and_result():
    segs = [
        _seg(0, "user_task", "do it"),
        _seg(1, "tool_call", "$ run"),
        _seg(2, "tool_result", "output"),
    ]
    merged = chunk(segs)
    assert len(merged) == 2
    assert merged[1].type == "tool_call"
    assert "output" in merged[1].content
    # original list not mutated
    assert len(segs) == 3


def test_chunk_no_merge_when_disabled():
    segs = [_seg(0, "tool_call", "a"), _seg(1, "tool_result", "b")]
    assert len(chunk(segs, merge_call_result=False)) == 2


def test_chunk_lone_tool_call_kept():
    segs = [_seg(0, "tool_call", "a"), _seg(1, "reasoning", "b")]
    merged = chunk(segs)
    assert len(merged) == 2


# --- rules -------------------------------------------------------------------

def test_rule_preserves_user_task_and_constraint():
    assert force_action(_seg(0, "user_task", "anything")) == "preserve_exact"
    assert force_action(_seg(0, "constraint", "must use X")) == "preserve_exact"
    assert force_action(_seg(0, "fix", "the fix")) == "preserve_exact"


def test_rule_preserves_root_cause_phrase():
    assert force_action(_seg(0, "reasoning", "Root cause: db mismatch")) == "preserve_exact"


def test_rule_crushes_deadend():
    assert force_action(_seg(0, "tool_result", "No change. did not fix the 401")) == "compress"
    assert force_action(_seg(0, "reasoning", "dead end; reverting")) == "compress"


def test_rule_crushes_noise():
    assert force_action(_seg(0, "tool_result", "reformatted 2 files")) == "compress"


def test_rule_no_opinion_returns_none():
    assert force_action(_seg(0, "reasoning", "let me check the router")) is None


# --- policy ------------------------------------------------------------------

def test_render_discard_is_empty():
    s = ScoreResult(0.1, "discard", "", "", True)
    assert render_segment(_seg(0, "tool_result", "junk"), "discard", s) == ""


def test_render_preserve_keeps_content():
    s = ScoreResult(0.9, "preserve_exact", "", "", True)
    out = render_segment(_seg(0, "reasoning", "important detail"), "preserve_exact", s)
    assert "important detail" in out


def test_render_compress_uses_compressed_then_fallback():
    s_with = ScoreResult(0.3, "compress", "", "short", True)
    assert "short" in render_segment(_seg(0, "tool_result", "long text here"), "compress", s_with)
    s_without = ScoreResult(0.3, "compress", "", "", True)
    out = render_segment(_seg(0, "tool_result", "a b c d e f g h i j k l m n o p"), "compress", s_without)
    assert out.startswith("[note]")


def test_decide_rule_overrides_model():
    # model says preserve, but it is a formatting-noise segment -> rule compresses
    s = ScoreResult(0.95, "preserve_exact", "", "", True)
    d, rendered = decide(CFG, _seg(0, "tool_result", "reformatted app.py"), s)
    assert d.model_action == "preserve_exact"
    assert d.threshold_action == "preserve_exact"
    assert d.rule_override == "compress"
    assert d.final_action == "compress"
    assert rendered.startswith("[note]")


def test_assemble_preserves_order_and_drops_discards():
    scored = [
        (_seg(0, "user_task", "task"), ScoreResult(1.0, "preserve_exact", "", "", True)),
        (_seg(1, "tool_result", "noise"), ScoreResult(0.05, "discard", "", "", True)),
        (_seg(2, "reasoning", "Root cause: X"), ScoreResult(0.05, "discard", "", "", True)),
    ]
    text, decisions = assemble(CFG, scored)
    assert "task" in text
    assert "noise" not in text  # discarded
    # root-cause phrase forces preserve despite low model score
    assert "Root cause: X" in text
    assert decisions[2].final_action == "preserve_exact"


# --- metrics -----------------------------------------------------------------

def test_keyword_hit_and_coverage():
    assert keyword_hit("the DB_session broke", ["db_session"])
    assert not keyword_hit("nothing here", ["db_session"])
    assert keyword_coverage("db_session and conftest", ["db_session", "conftest", "fixture"]) == 2 / 3


def test_compression_ratio():
    assert compression_ratio(100, 25) == 0.25
    assert compression_ratio(0, 10) == 1.0


def test_count_tokens_nonzero():
    assert count_tokens("hello world") > 0
    assert count_tokens("") == 0
