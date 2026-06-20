"""Prompt templates for the LoCoMo benchmark.

All prompts are module-level constants so they can be frozen before the final
run. No {task} variable in SALIENCE_SCORING_PROMPT - this is the key difference
from the MVP scorer: scoring is question-agnostic.
"""

# ---------------------------------------------------------------------------
# Salience scoring prompt (plan.md Section 7.2)
# ---------------------------------------------------------------------------
# Takes only {segment}. No task context is passed - the scorer must judge
# general future memory usefulness without knowing future questions.
SALIENCE_SCORING_PROMPT = """\
You are maintaining long-term memory for a conversational assistant.

The future questions are unknown. Score whether this conversation segment \
should be preserved in a compact memory that will help answer future \
questions about the people, events, preferences, plans, relationships, \
and facts in the conversation.

High importance (0.85-1.0):
- Durable personal facts: names, relationships, occupations, home locations
- Dates, places, events, plans, commitments, decisions
- Preferences, goals, recurring topics, emotional milestones
- Facts that connect multiple sessions or explain later references
- Conflicts, resolutions, agreements

Medium importance (0.30-0.85):
- Useful context that can be compressed safely
- Recurring topics that do not need verbatim text
- Background that helps interpret other facts

Low importance (0.0-0.30):
- Greetings, pleasantries, filler ("how are you", "sounds good")
- Small talk with no durable facts
- Repeated information already captured elsewhere
- Resolved logistics unlikely to matter later (scheduling noise)

Conversation segment:
{segment}

Return valid JSON only, no prose, no code fences:
{{"importance": 0.0, "action": "discard | compress | summarize | preserve_exact", \
"reason": "short reason under 10 words", \
"compressed": "compressed version if action is compress or summarize, else empty"}}"""

# ---------------------------------------------------------------------------
# Answer prompt (plan.md Section 12.4)
# ---------------------------------------------------------------------------
ANSWER_PROMPT_TEMPLATE = """\
You are answering questions about a long conversation.
Use only the provided compact memory.
If the answer is not present in the memory, say "I don't know".
Answer briefly and directly.

Compact memory:
{memory}

Question:
{question}

Answer:"""

# ---------------------------------------------------------------------------
# Naive summary prompt (for SummaryBuilder baseline)
# ---------------------------------------------------------------------------
NAIVE_SUMMARY_PROMPT_TEMPLATE = """\
You are summarizing a long conversation into a compact memory of at most \
{budget_tokens} tokens.

Preserve: names, relationships, key events, dates, plans, preferences, \
decisions, and any facts that could be asked about later.

Drop: greetings, filler, small talk, repeated information, and resolved \
logistics.

Full conversation transcript:
{transcript}

Write the compact memory now. Do not exceed the token budget. \
No preamble, no meta-commentary - just the memory content."""
