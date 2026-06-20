"""Tests for the question-agnostic salience scorer - pure logic only, no model calls."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from salience.config import BenchConfig, action_for_score
from salience.salience_scorer import (
    ScoreResult,
    _coerce,
    _extract_json,
    _extract_json_array,
    _parse_score,
    score_chunks,
)
from salience.chunking import DialogueChunk

CFG = BenchConfig()


# --------------------------------------------------------------------------- #
# _extract_json                                                                #
# --------------------------------------------------------------------------- #

def test_extract_clean_json():
    obj = _extract_json('{"importance": 0.9, "action": "preserve_exact"}')
    assert obj is not None
    assert obj["importance"] == 0.9


def test_extract_code_fenced():
    text = '```json\n{"importance": 0.1, "action": "discard"}\n```'
    obj = _extract_json(text)
    assert obj is not None
    assert obj["action"] == "discard"


def test_extract_prose_prefix():
    text = 'Here is the result: {"importance": 0.6, "action": "summarize", "reason": "ok", "compressed": ""}'
    obj = _extract_json(text)
    assert obj is not None
    assert obj["action"] == "summarize"


def test_extract_recovers_after_malformed():
    text = '{bad: ,} then {"importance": 0.3, "action": "compress", "reason": "r", "compressed": "c"}'
    obj = _extract_json(text)
    assert obj is not None
    assert obj["action"] == "compress"


def test_extract_returns_none_on_garbage():
    assert _extract_json("not json at all") is None
    assert _extract_json("") is None


# --------------------------------------------------------------------------- #
# _extract_json_array                                                          #
# --------------------------------------------------------------------------- #

def test_extract_array_clean():
    arr = _extract_json_array('[{"id":0,"importance":0.9},{"id":1,"importance":0.2}]')
    assert arr is not None
    assert len(arr) == 2


def test_extract_array_fenced():
    text = '```json\n[{"id":0,"importance":0.5}]\n```'
    arr = _extract_json_array(text)
    assert arr is not None
    assert len(arr) == 1


def test_extract_array_none_on_object():
    assert _extract_json_array('{"key": "val"}') is None


# --------------------------------------------------------------------------- #
# _coerce                                                                      #
# --------------------------------------------------------------------------- #

def test_coerce_clamps_importance():
    r = _coerce({"importance": 5.0, "action": "preserve_exact"}, CFG)
    assert r.importance == 1.0


def test_coerce_derives_action_from_score_when_invalid():
    r = _coerce({"importance": 0.9, "action": "keepit"}, CFG)
    assert r.action == "preserve_exact"


def test_coerce_piped_action_takes_first_valid():
    r = _coerce({"importance": 0.1, "action": "discard | compress"}, CFG)
    assert r.action == "discard"


# --------------------------------------------------------------------------- #
# _parse_score                                                                 #
# --------------------------------------------------------------------------- #

def test_parse_score_clean():
    r = _parse_score('{"importance":0.9,"action":"preserve_exact","reason":"x","compressed":""}', CFG)
    assert r.parsed_ok
    assert r.importance == 0.9


def test_parse_score_garbage_returns_default():
    r = _parse_score("not json", CFG)
    assert not r.parsed_ok
    assert r.importance == 0.5
    assert r.action == "summarize"


# --------------------------------------------------------------------------- #
# action_for_score thresholds (BenchConfig uses 0.85/0.60/0.30)              #
# --------------------------------------------------------------------------- #

def test_thresholds():
    assert action_for_score(CFG, 0.90) == "preserve_exact"
    assert action_for_score(CFG, 0.85) == "preserve_exact"
    assert action_for_score(CFG, 0.84) == "summarize"
    assert action_for_score(CFG, 0.60) == "summarize"
    assert action_for_score(CFG, 0.59) == "compress"
    assert action_for_score(CFG, 0.30) == "compress"
    assert action_for_score(CFG, 0.29) == "discard"
    assert action_for_score(CFG, 0.0) == "discard"


# --------------------------------------------------------------------------- #
# score_chunks with a fake client                                              #
# --------------------------------------------------------------------------- #

class _FakeResult:
    def __init__(self, text):
        self.text = text
        self.total_tokens = 10


class _FakeClient:
    """Returns a fixed valid JSON array for batch, or single JSON for fallback."""

    def __init__(self, batch_response=None, single_responses=None):
        self._batch = batch_response
        self._single = single_responses or []
        self._call_count = 0

    def chat(self, model, messages, temperature=0.0, max_tokens=256):
        response = self._batch if self._call_count == 0 and self._batch else (
            self._single[self._call_count] if self._call_count < len(self._single) else
            '{"importance":0.5,"action":"summarize","reason":"","compressed":""}'
        )
        self._call_count += 1
        return _FakeResult(response)


def _make_chunks(n=3):
    return [
        DialogueChunk(
            chunk_id=f"conv_test_session_1_turns_{i}_{i}",
            conversation_id="conv_test",
            session_id="session_1",
            session_num=1,
            turn_start=i,
            turn_end=i,
            dia_ids=(f"D1:{i+1}",),
            speaker_names=("Alice",),
            text=f"Alice: turn {i}",
        )
        for i in range(n)
    ]


def test_score_chunks_batch_success():
    batch_json = (
        '[{"id":0,"importance":0.9,"action":"preserve_exact","compressed":""},'
        '{"id":1,"importance":0.2,"action":"discard","compressed":""},'
        '{"id":2,"importance":0.6,"action":"summarize","compressed":"short"}]'
    )
    client = _FakeClient(batch_response=batch_json)
    chunks = _make_chunks(3)
    results, overhead = score_chunks(client, CFG, chunks)
    assert len(results) == 3
    assert results[0].action == "preserve_exact"
    assert results[1].action == "discard"
    assert results[2].action == "summarize"
    assert overhead > 0


def test_score_chunks_falls_back_on_wrong_length():
    # Batch returns only 1 item for 3 chunks -> fallback to per-chunk.
    batch_json = '[{"id":0,"importance":0.9,"action":"preserve_exact","compressed":""}]'
    single = '{"importance":0.5,"action":"summarize","reason":"","compressed":""}'
    client = _FakeClient(batch_response=batch_json, single_responses=[single] * 10)
    chunks = _make_chunks(3)
    results, overhead = score_chunks(client, CFG, chunks)
    assert len(results) == 3
    assert all(r is not None for r in results)


def test_score_chunks_empty_list():
    client = _FakeClient()
    results, overhead = score_chunks(client, CFG, [])
    assert results == []
    assert overhead == 0
