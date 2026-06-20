"""Unit tests for LoCoMo loader and dialogue chunker."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.locomo_loader import (
    CATEGORY_NAMES,
    DialogueTurn,
    LoCoMoConversation,
    QAItem,
    load_locomo,
)
from salience.chunking import DialogueChunk, chunk_conversation

# --------------------------------------------------------------------------- #
# Minimal synthetic LoCoMo fixture                                            #
# --------------------------------------------------------------------------- #

FIXTURE = [
    {
        "sample_id": "conv_test",
        "conversation": {
            "speaker_a": "Alice",
            "speaker_b": "Bob",
            "session_1": [
                {"speaker": "Alice", "dia_id": "D1:1", "text": "Hey Bob!"},
                {"speaker": "Bob",   "dia_id": "D1:2", "text": "Hey Alice!"},
                {"speaker": "Alice", "dia_id": "D1:3", "text": "How are you?"},
            ],
            "session_2": [
                {"speaker": "Bob",   "dia_id": "D2:1", "text": "I moved to Boston."},
                {"speaker": "Alice", "dia_id": "D2:2", "text": "That's far!"},
            ],
        },
        "qa": [
            {
                "question": "Where did Bob move?",
                "answer": "Boston",
                "evidence": ["D2:1"],
                "category": 4,
            },
            {
                "question": "What is Bob's plan?",
                "answer": "unknown",
                "evidence": [],
                "category": 1,
            },
        ],
        "session_summary": {
            "session_1_summary": "Alice and Bob greeted each other.",
        },
    }
]


def _write_fixture(data) -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w")
    json.dump(data, tmp)
    tmp.close()
    return tmp.name


# --------------------------------------------------------------------------- #
# Loader tests                                                                 #
# --------------------------------------------------------------------------- #

def test_load_returns_one_conversation():
    path = _write_fixture(FIXTURE)
    convs = load_locomo(path)
    assert len(convs) == 1


def test_conversation_id_uses_sample_id():
    path = _write_fixture(FIXTURE)
    conv = load_locomo(path)[0]
    assert conv.conversation_id == "conv_test"


def test_speaker_names_resolved():
    path = _write_fixture(FIXTURE)
    conv = load_locomo(path)[0]
    speakers = {t.speaker for t in conv.turns}
    assert "Alice" in speakers
    assert "Bob" in speakers
    assert "speaker_a" not in speakers


def test_turn_count():
    path = _write_fixture(FIXTURE)
    conv = load_locomo(path)[0]
    assert len(conv.turns) == 5  # 3 in session_1 + 2 in session_2


def test_dia_ids_parsed():
    path = _write_fixture(FIXTURE)
    conv = load_locomo(path)[0]
    dia_ids = {t.dia_id for t in conv.turns}
    assert dia_ids == {"D1:1", "D1:2", "D1:3", "D2:1", "D2:2"}


def test_session_num_on_turns():
    path = _write_fixture(FIXTURE)
    conv = load_locomo(path)[0]
    s1_turns = [t for t in conv.turns if t.session_num == 1]
    s2_turns = [t for t in conv.turns if t.session_num == 2]
    assert len(s1_turns) == 3
    assert len(s2_turns) == 2


def test_qa_items_count():
    path = _write_fixture(FIXTURE)
    conv = load_locomo(path)[0]
    assert len(conv.qa_items) == 2


def test_qa_evidence_dia_ids():
    path = _write_fixture(FIXTURE)
    conv = load_locomo(path)[0]
    q0 = conv.qa_items[0]
    assert q0.evidence_dia_ids == ("D2:1",)
    assert q0.answer == "Boston"
    assert q0.category == 4
    assert q0.category_name == "open_domain"


def test_category_names_complete():
    assert set(CATEGORY_NAMES.keys()) == {1, 2, 3, 4, 5}


def test_session_summaries_loaded():
    path = _write_fixture(FIXTURE)
    conv = load_locomo(path)[0]
    assert "session_1_summary" in conv.session_summaries


def test_dict_format_also_supported():
    dict_fixture = {"entry_0": FIXTURE[0]}
    path = _write_fixture(dict_fixture)
    convs = load_locomo(path)
    assert len(convs) == 1


# --------------------------------------------------------------------------- #
# Chunker tests                                                                #
# --------------------------------------------------------------------------- #

def _conv() -> LoCoMoConversation:
    path = _write_fixture(FIXTURE)
    return load_locomo(path)[0]


def test_chunk_default_one_turn_per_chunk():
    conv = _conv()
    chunks = chunk_conversation(conv, turns_per_chunk=1)
    assert len(chunks) == 5  # one per turn


def test_chunk_dia_id_invariant():
    conv = _conv()
    chunks = chunk_conversation(conv, turns_per_chunk=1)
    all_chunk_dia_ids = {d for ch in chunks for d in ch.dia_ids}
    all_turn_dia_ids = {t.dia_id for t in conv.turns}
    assert all_chunk_dia_ids == all_turn_dia_ids


def test_chunk_no_cross_session():
    conv = _conv()
    chunks = chunk_conversation(conv, turns_per_chunk=10)  # large window
    for ch in chunks:
        session_nums = {int(d.split(":")[0][1:]) for d in ch.dia_ids}
        assert len(session_nums) == 1, f"chunk {ch.chunk_id} crosses sessions"


def test_chunk_multi_turn_window():
    conv = _conv()
    chunks = chunk_conversation(conv, turns_per_chunk=2)
    # session_1 has 3 turns -> 2 chunks (2+1); session_2 has 2 turns -> 1 chunk
    assert len(chunks) == 3


def test_chunk_text_format():
    conv = _conv()
    chunks = chunk_conversation(conv, turns_per_chunk=1)
    first = chunks[0]
    assert ":" in first.text
    assert first.text.startswith(first.speaker_names[0])


def test_chunk_id_format():
    conv = _conv()
    chunks = chunk_conversation(conv, turns_per_chunk=1)
    for ch in chunks:
        assert conv.conversation_id in ch.chunk_id
        assert ch.session_id in ch.chunk_id
