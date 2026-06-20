"""Scorer tests with a fake LLM client (no real model calls).

Verifies the retry-on-bad-parse path and overhead accounting without touching
the network.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from saliencecompact.config import Config
from saliencecompact.llm import LLMResult
from saliencecompact.scorer import score_segment

CFG = Config()


class FakeClient:
    """Returns queued responses in order, recording how many calls were made."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def chat(self, model, messages, temperature=0.0, max_tokens=256):
        self.calls += 1
        if self._responses:
            return self._responses.pop(0)
        return LLMResult(text="", prompt_tokens=10, completion_tokens=0)


def test_score_segment_parses_first_try():
    client = FakeClient(
        [LLMResult('{"importance":0.9,"action":"preserve_exact","reason":"r","compressed":""}', 50, 10)]
    )
    r = score_segment(client, CFG, "task", "segment")
    assert client.calls == 1
    assert r.importance == 0.9
    assert r.overhead_tokens == 60  # prompt + completion


def test_score_segment_retries_on_bad_json_then_succeeds():
    client = FakeClient(
        [
            LLMResult("totally not json", 40, 5),
            LLMResult('{"importance":0.1,"action":"discard","reason":"x","compressed":""}', 30, 5),
        ]
    )
    r = score_segment(client, CFG, "task", "segment")
    assert client.calls == 2
    assert r.action == "discard"
    # overhead accumulates across both calls
    assert r.overhead_tokens == 40 + 5 + 30 + 5


def test_score_segment_both_attempts_bad_returns_default():
    client = FakeClient(
        [LLMResult("nope", 10, 2), LLMResult("still nope", 10, 2)]
    )
    r = score_segment(client, CFG, "task", "segment")
    assert client.calls == 2
    assert not r.parsed_ok
    assert r.action == "summarize"  # safe default
