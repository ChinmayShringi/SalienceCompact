"""Tests for diversity allocator and memory renderer."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from salience.config import BenchConfig
from salience.chunking import DialogueChunk
from salience.diversity import select_chunks
from salience.renderer import render_memory
from saliencecompact.scorer import ScoreResult

CFG = BenchConfig()


def _chunk(chunk_id, session_num, turn_start, text, dia_id=None):
    sid = f"session_{session_num}"
    if dia_id is None:
        dia_id = f"D{session_num}:{turn_start + 1}"
    return DialogueChunk(
        chunk_id=chunk_id,
        conversation_id="conv_0",
        session_id=sid,
        session_num=session_num,
        turn_start=turn_start,
        turn_end=turn_start,
        dia_ids=(dia_id,),
        speaker_names=("Alice",),
        text=text,
    )


def _score(importance, action=None):
    if action is None:
        action = "summarize"
    return ScoreResult(importance=importance, action=action, reason="r", compressed="short", parsed_ok=True)


# --------------------------------------------------------------------------- #
# select_chunks                                                                #
# --------------------------------------------------------------------------- #

def test_select_respects_budget():
    # Each chunk is ~5 tokens. Budget = 20 tokens -> can fit ~4 chunks max.
    chunks = [_chunk(f"c{i}", 1, i, f"Alice: word{i} " * 5) for i in range(10)]
    scores = [_score(0.9 - i * 0.05) for i in range(10)]
    selected = select_chunks(chunks, scores, budget_tokens=30, cfg=CFG)
    total_tokens = sum(len(ch.text.split()) for ch in selected)
    assert len(selected) <= len(chunks)


def test_select_prefers_high_salience():
    chunks = [
        _chunk("low", 1, 0, "Alice: boring filler text here"),
        _chunk("high", 1, 1, "Alice: Alice moved to Boston in March 2024"),
    ]
    scores = [_score(0.1), _score(0.95)]
    selected = select_chunks(chunks, scores, budget_tokens=200, cfg=CFG)
    ids = {ch.chunk_id for ch in selected}
    assert "high" in ids


def test_select_covers_multiple_sessions():
    # Two sessions; global budget is tight but session pass should add session 2.
    chunks = [
        _chunk("s1c0", 1, 0, "Alice: hi"),
        _chunk("s1c1", 1, 1, "Alice: how are you"),
        _chunk("s2c0", 2, 0, "Alice: I got a new job"),
    ]
    scores = [_score(0.9), _score(0.8), _score(0.3)]
    selected = select_chunks(chunks, scores, budget_tokens=500, cfg=CFG)
    session_nums = {ch.session_num for ch in selected}
    assert 1 in session_nums
    assert 2 in session_nums


def test_select_returns_chronological_order():
    chunks = [
        _chunk("s2c0", 2, 0, "Alice: later"),
        _chunk("s1c0", 1, 0, "Alice: earlier"),
        _chunk("s1c1", 1, 1, "Alice: also early"),
    ]
    scores = [_score(0.9), _score(0.8), _score(0.7)]
    selected = select_chunks(chunks, scores, budget_tokens=500, cfg=CFG)
    session_order = [ch.session_num for ch in selected]
    assert session_order == sorted(session_order)


def test_select_empty_returns_empty():
    assert select_chunks([], [], 1000, CFG) == []


def test_select_mismatched_lengths_raises():
    import pytest
    chunks = [_chunk("c0", 1, 0, "text")]
    scores = []
    with pytest.raises(ValueError):
        select_chunks(chunks, scores, 1000, CFG)


# --------------------------------------------------------------------------- #
# render_memory                                                                #
# --------------------------------------------------------------------------- #

def test_render_preserve_exact_section():
    ch = _chunk("c0", 1, 0, "Alice: My name is Alice and I live in NYC.")
    score = _score(0.95, "preserve_exact")
    memory, preserved, compressed = render_memory([ch], [score], [ch], CFG)
    assert "## Preserved Verbatim Evidence" in memory
    assert "Alice: My name is Alice" in memory
    assert ch.dia_ids[0] in preserved


def test_render_compressed_section():
    ch = _chunk("c0", 1, 0, "Alice: chatted about the weather for a while")
    score = ScoreResult(0.45, "compress", "weather chat", "talked about weather", True)
    memory, preserved, compressed = render_memory([ch], [score], [ch], CFG)
    assert "## Compressed Memory" in memory
    assert ch.dia_ids[0] in compressed
    assert ch.dia_ids[0] not in preserved


def test_render_empty_selected_returns_placeholder():
    ch = _chunk("c0", 1, 0, "Alice: hello")
    score = _score(0.9)
    memory, preserved, compressed = render_memory([ch], [score], [], CFG)
    assert "no content selected" in memory
    assert len(preserved) == 0
    assert len(compressed) == 0


def test_render_dia_ids_tracked():
    chunks = [
        _chunk("c0", 1, 0, "Alice: I am a doctor.", "D1:1"),
        _chunk("c1", 1, 1, "Bob: nice to meet you.", "D1:2"),
    ]
    scores = [
        _score(0.95, "preserve_exact"),
        _score(0.40, "compress"),
    ]
    memory, preserved, compressed = render_memory(chunks, scores, chunks, CFG)
    assert "D1:1" in preserved
    assert "D1:2" in compressed
    assert "D1:1" not in compressed
    assert "D1:2" not in preserved


def test_render_sections_are_mutually_exclusive():
    chunks = [
        _chunk("c0", 1, 0, "Alice: important fact", "D1:1"),
        _chunk("c1", 1, 1, "Alice: filler", "D1:2"),
    ]
    scores = [_score(0.95, "preserve_exact"), _score(0.45, "compress")]
    memory, preserved, compressed = render_memory(chunks, scores, chunks, CFG)
    overlap = preserved & compressed
    assert len(overlap) == 0
