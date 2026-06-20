# SalienceCompact — Importance-Aware Context Compaction for Long-Horizon LLM Agents

## 0. What changed from the previous plan (read this first)

The earlier plan ("TraceRank / MemoryDCA") drifted into **cross-run memory**: distilling a
finished task into durable skills/anti-skills, storing them, and retrieving them for the *next*
task. That is a different problem, and it lands in the most crowded part of the field
(MemGPT/Letta, Voyager skill libraries, the RL memory-policy papers). The novelty we verified
does **not** cover that setting.

This plan returns to the idea we actually validated against the literature:

> **Inside a single long-horizon run**, when the conversation history outgrows the context
> window, don't compact everything uniformly. **Score each segment of history by how important
> it is to the current task, then spend compaction effort proportionally** — crush low-value
> segments, preserve high-value ones — and show this beats fixed-effort compaction on
> task-success-versus-cost.

Everything below is scoped to that claim and to **16 hours**.

## 1. Core hypothesis

A long-horizon agent's conversation history is full of low-signal material: repeated logs,
linter fixes, formatting edits, failed commands, verbose tool dumps, dead-end reasoning. When
the history exceeds the context window, current systems compact it one of three ways:

1. Keep everything (hits the wall, "context rot" degrades reasoning).
2. Summarize everything uniformly (lossy; crushes critical detail at the same rate as noise).
3. Cut by recency / fixed schedule (drops old-but-important context blindly).

SalienceCompact tests a different idea:

> Every segment of the history has a different value to the current task. Compaction effort
> should be allocated by that value, not spread uniformly or by recency.

For each segment we compute an **importance score**, then map it to one of four compaction
actions:

1. Discard
2. Compress heavily
3. Summarize
4. Preserve exact

This is **intra-run** (one task, history overflows mid-task) and **black-box / training-free**
(API or local model, no attention weights, no fine-tuning).

## 2. Why this is the defensible gap (one paragraph)

A skeptical deep-research pass placed this in a clear gap between named neighbors:
**ACON** is black-box and agent-side but optimizes one *global* compression guideline, not
per-segment effort. **ZipRL / ContextBudget / Memory-as-Action / the RL memory papers** vary
compression adaptively but are *trained* policies, not training-free. **ACC-RAG / LLMLingua**
adapt the rate but for *RAG documents*, not agent conversation history. **H2O / SnapKV / TOVA /
OBCache** score importance but *white-box*, inside the model. **The PSU parallel-compaction
paper** and **Focus** both explicitly name "adapt effort per segment by content" and "predict
which content is safe to compress" as future work they did not build. SalienceCompact is the
intersection none of them occupy: **training-free + black-box + per-segment effort allocation +
agent conversation history + benchmarked on task-success-vs-cost.**

## 3. MVP goal

Run one long coding task whose history overflows a (deliberately small) context budget, compact
the overflowing history with SalienceCompact, and show the task completes **with higher success
and/or lower token cost than fixed-effort compaction baselines.**

The MVP must demonstrate:

* High-value segments (root cause, constraints, the actual fix) survive compaction.
* Low-value segments (linter noise, duplicate logs, formatting edits) are crushed or dropped.
* The agent completes the task using fewer tokens at equal-or-better success than baselines.
* Critical facts are not lost (measured explicitly — see needle preservation).

## 4. System architecture (intentionally small)

```text
Coding agent run (single task)
        |
   history grows past the context budget  --> triggers compaction
        |
   Chunker (split overflowing history into segments)
        |
   Importance scorer (cheap model, the novel piece)
        |
   Deterministic override rules (safety net)
        |
   Compaction policy (score -> action)
        |
   Compacted history replaces the old history; agent continues
        |
   Evaluation: task success + tokens, vs. baselines
```

No SQLite store. No retrieval layer. No cross-run feedback loop. No memory tiers. Those belong
to a different (more crowded) project.

### Components

#### A. Chunker

Splits the overflowing portion of the history into segments small enough for the cheap scorer to
judge reliably (e.g. one tool-call + its result, one reasoning step, one user turn). Prefer
cutting on natural boundaries (a user message, a complete tool call) rather than mid-block.

#### B. Importance scorer (the heart — this is what's yours to invent)

Use a cheap model (local Gemma, or a small API model) to score each segment. Three candidate
signals; start with the first, add others only if time allows:

1. **Direct rating (start here):** ask the cheap model to rate the segment's importance to the
   current task, 0.0–1.0, with a short reason, returning strict JSON.
2. **Goal relevance:** embed the segment and the current task/goal, score similarity.
3. **Drop-and-test (ablation, most principled, slowest):** remove the segment, ask the model its
   next step, measure how much the answer changes; big change = load-bearing.

Strict JSON output per segment:

```json
{
  "importance": 0.86,
  "action": "preserve_exact",
  "reason": "Identifies the actual root cause needed to finish the task.",
  "compressed": "Root cause: db_session fixture mismatch in conftest.py (not the JWT parser)."
}
```

The point is the **score and the action it drives** — not just producing a summary.

#### C. Deterministic override rules (safety net)

Do not trust the small model alone. Force-preserve segment types whose loss would break the
task, regardless of model score:

```text
always preserve:
  - the user's task / requirements
  - identified root causes
  - explicit constraints ("don't touch X", "must use Y")
  - the successful fix / final passing result
  - irreversible actions taken
  - security-relevant findings

usually crush or drop:
  - repeated/duplicate command output
  - linter / formatting-only noise
  - verbose tool dumps already summarized
  - dead-end logs the agent moved past
```

This directly mitigates the biggest risk (small model mis-scores a critical segment) and is
cheap to implement.

#### D. Compaction policy (score -> action)

Simple thresholds for the MVP:

```text
0.00 - 0.20  discard
0.20 - 0.50  compress heavily (1-line)
0.50 - 0.80  summarize (few sentences)
0.80 - 1.00  preserve exact
```

The compacted history = [preserved-exact segments] + [summaries] + [1-line compressions], in
original order, replacing the overflowing raw history.

## 5. Experiment design

### Baselines (compare on the same tasks)

```text
Mode A: No compaction (full history; will hit the budget / degrade) — reference
Mode B: Naive uniform summarization (the standard single-pass compaction)
Mode C: Recency cut (keep last N tokens raw, drop the rest) — the pi/Claude-Code style baseline
Mode D: SalienceCompact (ours)
```

If time is short, compare only **B (naive summary) vs. C (recency cut) vs. D (ours)**.

### The single graph that is the whole project

X-axis: tokens used (cost). Y-axis: task success. Plot each mode as a point/line. The result you
want: **D sits above B and C** — same or better success at the same or lower cost.

### Task setup

Use small repos with a planted bug whose **critical clue appears early** and is **needed late**,
forcing a long enough trajectory that the history overflows your (small) context budget mid-task.
Set the context budget small on purpose so compaction actually fires several times.

Task family A — Auth debugging:
```text
Bug: 401 login test failure.
Actual cause: db_session fixture mismatch (clue surfaces early).
Distraction: JWT parser (the obvious-but-wrong path).
Long trajectory: exploration generates lots of low-value logs before the fix.
```

This is intra-run: the clue and the fix are in the *same* task; the question is whether
compaction keeps the clue alive in the window long enough to finish.

## 6. Evaluation metrics

### Compaction quality
```text
Original history tokens
Compacted history tokens
Compression ratio
Critical-fact preservation (needle test): is the planted clue still present post-compaction?
Noise removed (% of low-value segments dropped/crushed)
```

### Task / agent performance
```text
Task success (tests pass in the harness)
Tokens used (total, incl. compaction overhead)
Tool calls used
Wrong-path edits (did it chase the JWT distraction?)
```

### Most important single metric

```text
Task success per 1k tokens  -> this is the point on your graph.
```

And the qualitative kill-shot for the demo: **did the agent retain the early clue and avoid the
distraction, where naive/recency compaction lost it?**

## 7. Needle-preservation test (cheap, high-credibility)

Independently of full task runs, do a controlled probe: plant a known critical fact early, pad
the history with noise until it overflows, compact with each mode, then ask "what was the root
cause?" Measure how often each mode preserves the needle. This is fast, runs many trials, and
produces a clean believability number even if full task runs are flaky.

## 8. Scoring prompt (for the cheap model)

```text
You score whether one segment of an agent's conversation history is worth preserving for the
REST OF THE CURRENT TASK. Return valid JSON only.

Score importance 0.0-1.0. Criteria:
- High: root causes, explicit constraints, the task goal, the fix, evidence still needed.
- Low: duplicate logs, linter/formatting noise, verbose tool dumps, dead-end steps already abandoned.
- Medium: context that helps but isn't load-bearing -> compress.

Current task: {{task}}
Segment: {{segment}}

Return:
{
  "importance": number,
  "action": "discard | compress | summarize | preserve_exact",
  "reason": "short reason",
  "compressed": "1-line if compress/summarize, else empty string"
}
```

## 9. Compaction examples

Input: `Ran prettier, removed em dashes from README and comments.`
```json
{"importance":0.07,"action":"discard","reason":"Mechanical cleanup, irrelevant to the bug.","compressed":""}
```

Input: `Tests still failing after editing JWT parser in auth.py.`
```json
{"importance":0.55,"action":"summarize","reason":"Records a tried-and-failed path; useful but not load-bearing.","compressed":"Editing the JWT parser did not fix the 401 failures."}
```

Input: `Root cause: db_session fixture mismatch in conftest.py caused the 401s.`
```json
{"importance":0.98,"action":"preserve_exact","reason":"The actual cause; losing this breaks task completion.","compressed":""}
```

## 10. Success / failure criteria

Working if SalienceCompact shows:
```text
- equal-or-better task success than naive summary AND recency cut, at equal-or-lower tokens
- higher needle-preservation rate than the baselines
- visibly avoids the distraction path the baselines fall into
```

Not working if:
```text
- it discards the root cause / planted clue
- naive summary matches it at the same cost (no separation on the graph)
- the cheap scorer is too inconsistent run-to-run (mitigate with override rules + report variance)
```

## 11. Risks and mitigations

```text
R1 Cheap model mis-scores a critical segment   -> deterministic override rules (Component C)
R2 No separation from baselines on the graph    -> use tasks where the clue is early + needed late; small budget so compaction fires
R3 "It's just summarization"                    -> always log score + action per segment; the novelty is per-segment effort allocation, show it
R4 Scope creep back into a memory system         -> NO store/retrieval/feedback/cross-run; one task, in-run only
R5 Live task runs flaky in the demo              -> lean on the needle-preservation test (Section 7) for the believable number; prerecord one full run
```

## 12. Build schedule (16 hours, with teammate owning model serving)

Note: serving/vLLM is handled by a teammate — you consume a ready model endpoint. Build the
dumbest end-to-end loop first; add the scorer only once the loop produces a number.

```text
Hours 0-2   Confirm model endpoint works (one test call). Lock task + small context budget.
            Define segment/JSON format.
Hours 2-5   Build the dumb end-to-end loop: load task, run agent, NAIVE summary compaction,
            produce one success+tokens number. (Baseline B working.)
Hours 5-6   Add recency-cut baseline (C). Now two baselines run.
Hours 6-10  Build the real piece: chunker + importance scorer + override rules + policy (D).
            Re-run; produce ours number.
Hours 10-12 Run the needle-preservation probe across many trials for all modes.
Hours 12-14 Run the task comparison across modes; make the success-vs-tokens graph.
Hours 14-16 Sanity-check numbers (run twice, check variance). Minimal slides + the one graph.
            Prerecord a clean run as demo fallback.
```

No dashboard, no backend endpoints in the core path. If time remains after Hour 16 equivalent,
a single before/after visual is nice-to-have, not required.

## 13. Pitch

SalienceCompact is an importance-aware compactor for long-horizon agents. When an agent's history
outgrows its context window, today's systems summarize everything uniformly or cut by recency —
crushing the critical clue at the same rate as the noise. SalienceCompact scores each segment of
history by its importance to the current task and spends compaction effort accordingly: it drops
the noise, compresses the routine, and preserves the load-bearing facts. The result is an agent
that keeps working through a long task without losing the thread — higher task success at lower
token cost than uniform or recency-based compaction.

Two recent papers (parallel-compaction; Focus) named exactly this — per-segment, content-aware
compaction effort — as the future work they did not build. This is that piece, built and measured.