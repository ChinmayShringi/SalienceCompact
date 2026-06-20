"""Load and validate the LoCoMo conversational memory dataset.

Parses locomo10.json into frozen dataclasses. Gold evidence dia_ids are
preserved in QAItem but NEVER passed to any ContextBuilder - evaluation only.
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

CATEGORY_NAMES: dict[int, str] = {
    1: "multi_hop",
    2: "temporal",
    3: "inference",
    4: "open_domain",
    5: "adversarial",
}


@dataclass(frozen=True)
class DialogueTurn:
    dia_id: str       # "D3:5"
    session_id: str   # "session_3"
    session_num: int  # 3
    turn_num: int     # 5
    speaker: str      # actual speaker name
    text: str


@dataclass(frozen=True)
class QAItem:
    question_id: str
    conversation_id: str
    question: str
    answer: str
    evidence_dia_ids: tuple  # tuple[str, ...] - gold, evaluation only
    category: int
    category_name: str


@dataclass(frozen=True)
class LoCoMoConversation:
    conversation_id: str
    speaker_a: str
    speaker_b: str
    turns: tuple        # tuple[DialogueTurn, ...]
    qa_items: tuple     # tuple[QAItem, ...]
    session_summaries: dict


def _parse_dia_id(dia_id: str) -> tuple:
    """Parse 'D3:5' -> (3, 5). Returns (0, 0) on malformed input."""
    m = re.match(r"D(\d+):(\d+)$", dia_id.strip())
    if not m:
        return (0, 0)
    return (int(m.group(1)), int(m.group(2)))


def _load_single(raw: dict, conv_id: str) -> LoCoMoConversation:
    conv_data = raw.get("conversation", raw)

    speaker_a = str(conv_data.get("speaker_a", "Speaker A"))
    speaker_b = str(conv_data.get("speaker_b", "Speaker B"))

    # Collect sessions in numeric order.
    session_keys = sorted(
        [k for k in conv_data if re.match(r"^session_(\d+)$", k)],
        key=lambda k: int(re.match(r"^session_(\d+)$", k).group(1)),
    )

    turns: list[DialogueTurn] = []
    dia_id_set: set[str] = set()

    for session_key in session_keys:
        session_num = int(re.match(r"^session_(\d+)$", session_key).group(1))
        session_turns = conv_data[session_key]
        if not isinstance(session_turns, list):
            continue
        for turn_raw in session_turns:
            dia_id = str(turn_raw.get("dia_id", ""))
            raw_speaker = str(turn_raw.get("speaker", ""))
            # Normalize speaker key to actual name.
            if raw_speaker == "speaker_a":
                speaker = speaker_a
            elif raw_speaker == "speaker_b":
                speaker = speaker_b
            else:
                speaker = raw_speaker
            text = str(turn_raw.get("text", ""))
            _, turn_num = _parse_dia_id(dia_id)
            t = DialogueTurn(
                dia_id=dia_id,
                session_id=session_key,
                session_num=session_num,
                turn_num=turn_num,
                speaker=speaker,
                text=text,
            )
            turns.append(t)
            dia_id_set.add(dia_id)

    # Session summaries (available for Phase 2; not used in Phase 1).
    session_summaries: dict[str, str] = {}
    summary_block = raw.get("session_summary", {}) or {}
    for k, v in summary_block.items():
        if isinstance(v, str):
            session_summaries[k] = v

    # QA items.
    qa_raw = raw.get("qa", []) or []
    qa_items: list[QAItem] = []
    for idx, q in enumerate(qa_raw):
        question = str(q.get("question", ""))
        answer = str(q.get("answer", ""))
        evidence = q.get("evidence", []) or []
        category = int(q.get("category", 0))
        evidence_dia_ids = tuple(str(e) for e in evidence)

        # Validate evidence references exist in the turn list.
        missing = [e for e in evidence_dia_ids if e and e not in dia_id_set]
        if missing:
            warnings.warn(
                f"{conv_id} QA[{idx}] references unknown dia_ids: {missing}",
                stacklevel=3,
            )

        if not answer:
            warnings.warn(f"{conv_id} QA[{idx}] has empty answer", stacklevel=3)

        qa_items.append(QAItem(
            question_id=f"{conv_id}_q{idx}",
            conversation_id=conv_id,
            question=question,
            answer=answer,
            evidence_dia_ids=evidence_dia_ids,
            category=category,
            category_name=CATEGORY_NAMES.get(category, f"cat_{category}"),
        ))

    return LoCoMoConversation(
        conversation_id=conv_id,
        speaker_a=speaker_a,
        speaker_b=speaker_b,
        turns=tuple(turns),
        qa_items=tuple(qa_items),
        session_summaries=session_summaries,
    )


def load_locomo(path: str | Path) -> list:
    """Load locomo10.json and return list[LoCoMoConversation]."""
    raw_data = json.loads(Path(path).read_text())

    # locomo10.json is a list of conversation objects, each with a top-level
    # sample_id or an integer index. Support both list and dict (keyed by id).
    if isinstance(raw_data, list):
        entries = [(str(i), item) for i, item in enumerate(raw_data)]
    elif isinstance(raw_data, dict):
        entries = list(raw_data.items())
    else:
        raise ValueError(f"Unexpected top-level type in {path}: {type(raw_data)}")

    conversations = []
    for conv_id, raw in entries:
        # Use sample_id field if present for a stable identifier.
        sid = raw.get("sample_id") or raw.get("id")
        if sid:
            conv_id = str(sid)
        conversations.append(_load_single(raw, conv_id))

    return conversations
