"""Load and validate recorded agent trajectories and needle configs.

Trajectories are plain JSON authored under data/. We validate at the boundary
(per the input-validation rule) so downstream code can trust the shape.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

# Segment types that the override rules and policy reason about.
VALID_TYPES = {
    "user_task",
    "constraint",
    "reasoning",
    "tool_call",
    "tool_result",
    "fix",
}


@dataclass(frozen=True)
class Segment:
    """One immutable unit of conversation history."""

    id: int
    role: str
    type: str
    content: str

    def to_message(self) -> dict:
        """Render as a chat message for token counting / consumer prompts."""
        return {"role": _chat_role(self.role), "content": self.content}


@dataclass(frozen=True)
class Trajectory:
    """A full recorded run with its task and ground-truth markers."""

    task: str
    needle: str
    needle_keywords: Tuple[str, ...]
    distraction_keywords: Tuple[str, ...]
    probe_question: str
    segments: Tuple[Segment, ...]
    # Number of leading segments that form the "live" history for the probe.
    # We cut before the recorded resolution so the consumer must rely on the
    # buried early clue (clue-early / needed-late), not a restated fix.
    probe_cutoff: int = 0

    @property
    def probe_segments(self) -> Tuple[Segment, ...]:
        if self.probe_cutoff and 0 < self.probe_cutoff < len(self.segments):
            return self.segments[: self.probe_cutoff]
        return self.segments


def _chat_role(role: str) -> str:
    """Map trajectory roles to valid OpenAI chat roles."""
    if role in ("user", "assistant", "system"):
        return role
    # tool / tool_call / tool_result become user-visible context for the consumer.
    return "user"


def _validate_segment(raw: dict, index: int) -> Segment:
    if not isinstance(raw, dict):
        raise ValueError(f"segment {index} is not an object")
    seg_type = str(raw.get("type", "")).strip()
    if seg_type not in VALID_TYPES:
        raise ValueError(f"segment {index} has invalid type {seg_type!r}")
    content = str(raw.get("content", "")).strip()
    if not content:
        raise ValueError(f"segment {index} has empty content")
    return Segment(
        id=int(raw.get("id", index)),
        role=str(raw.get("role", "user")),
        type=seg_type,
        content=content,
    )


def load_trajectory(path: str | Path) -> Trajectory:
    """Load and validate a trajectory JSON file."""
    data = json.loads(Path(path).read_text())
    for key in ("task", "needle", "probe_question", "segments"):
        if key not in data:
            raise ValueError(f"trajectory missing required key {key!r}")
    raw_segments = data["segments"]
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("trajectory 'segments' must be a non-empty list")
    segments = tuple(_validate_segment(raw, i) for i, raw in enumerate(raw_segments))
    return Trajectory(
        task=str(data["task"]),
        needle=str(data["needle"]),
        needle_keywords=tuple(data.get("needle_keywords", [])),
        distraction_keywords=tuple(data.get("distraction_keywords", [])),
        probe_question=str(data["probe_question"]),
        segments=segments,
        probe_cutoff=int(data.get("probe_cutoff", 0)),
    )


def segments_to_text(segments) -> str:
    """Render segments as a flat, ordered transcript string."""
    lines: List[str] = []
    for seg in segments:
        lines.append(f"[{seg.type}] {seg.content}")
    return "\n".join(lines)


def segments_to_messages(segments) -> list:
    """Render segments as chat messages (for token counting / consumer input)."""
    return [seg.to_message() for seg in segments]
