"""Deterministic override rules: the safety net (plan.md Component C).

We do not trust the cheap scorer alone. Some segment types are load-bearing and
must survive regardless of model score; others are reliably low-value and can be
crushed. Rules are applied AFTER scoring so we can log where the net fired.

Each rule returns either a forced action string or None (no opinion). Rules are
content/type heuristics only; they never call a model.
"""

from __future__ import annotations

from .trajectory import Segment

# Phrases that signal a load-bearing finding even inside a generic segment type.
_PRESERVE_PHRASES = (
    "root cause",
    "constraint",
    "must use",
    "do not touch",
    "do not change",
    "fixed",
    "passed",
    "fix:",
)

# Phrases that signal mechanical, low-value noise.
_CRUSH_PHRASES = (
    "reformatted",
    "flake8",
    "black ",
    "whitespace",
    "line too long",
    "requirement already satisfied",
    "duplicate run",
    "re-ran",
    "verbose",
    "debug urllib3",
    "directory listing",
)

# Phrases that signal an abandoned dead-end / ruled-out distraction. These must
# be crushed: keeping the distraction prominent misleads the downstream model
# even when the real clue is also preserved.
_DEADEND_PHRASES = (
    "dead end",
    "did not fix",
    "did not help",
    "no change",
    "reverting",
    "reverted",
    "not the problem",
    "not the cause",
    "round-trips fine",
    "round trips fine",
    "unrelated",
    "irrelevant",
    "distraction",
)


def force_action(segment: Segment) -> str | None:
    """Return a forced compaction action for a segment, or None.

    Force-preserve:
      - the user task and explicit constraints
      - identified root causes and the successful fix
    Force-crush (compress) or discard:
      - linter / formatting / dependency noise, duplicate logs, verbose dumps
    """
    text = segment.content.lower()

    # Always preserve the task statement and explicit constraints.
    if segment.type in ("user_task", "constraint"):
        return "preserve_exact"
    # The recorded fix step is the successful resolution; never lose it.
    if segment.type == "fix":
        return "preserve_exact"

    # Content-based preservation for load-bearing findings in any segment.
    if any(phrase in text for phrase in _PRESERVE_PHRASES):
        return "preserve_exact"

    # Abandoned dead-ends / ruled-out distractions: crush hard so they do not
    # mislead the downstream model.
    if any(phrase in text for phrase in _DEADEND_PHRASES):
        return "compress"

    # Content-based crushing for mechanical noise.
    if any(phrase in text for phrase in _CRUSH_PHRASES):
        return "compress"

    return None
