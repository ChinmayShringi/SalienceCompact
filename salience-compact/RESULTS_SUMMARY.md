# SalienceCompact — Results Summary

**Importance-aware context compaction as a memory layer in front of an LLM.** When a long
conversation overflows a token budget, score each segment by importance and keep the
high-value ones verbatim, compress the routine, drop the noise — instead of summarizing
everything uniformly or cutting by recency.

Evaluated on **LoCoMo** (long-term conversational memory QA). Same answer LLM for every
method; only the compaction strategy varies. Question-agnostic (compact once, without seeing
the questions). Cost is not a constraint — the axis is **accuracy at a fixed context budget**.

---

## ⭐ FINAL RESULTS — Mistral-7B answerer + Claude-Haiku scorer

Answer model: **Mistral-7B-Instruct** (the model the LoCoMo paper used). Importance scorer:
**Claude Haiku 4.5** (gives a healthy, well-spread score distribution — real discrimination).
Metrics: LoCoMo's own F1 + exact match, plus model-free evidence retention. n=282 multi-hop
(cat 1), n=841 single-hop (cat 4). Scorer health: 0/5882 failures; answers non-empty (no
silent-failure zeros).

### Multi-hop F1
| budget | naive | recency | uniform | **salience** |
|--------|-------|---------|---------|----------|
| 1000 | 0.076 | 0.040 | 0.044 | **0.082** |
| 2000 | 0.107 | 0.064 | 0.073 | **0.170** |
| 4000 | 0.132 | 0.106 | 0.100 | **0.221** |

### Single-hop F1
| budget | naive | recency | uniform | **salience** |
|--------|-------|---------|---------|----------|
| 1000 | 0.043 | 0.044 | 0.039 | **0.097** |
| 2000 | 0.080 | 0.067 | 0.066 | **0.133** |
| 4000 | 0.103 | 0.108 | 0.111 | **0.224** |

### Evidence retention (multi-hop) — objective, model-free
| budget | recency | uniform | **salience** |
|--------|---------|---------|----------|
| 1000 | 0.027 | 0.051 | **0.134** |
| 2000 | 0.060 | 0.110 | **0.262** |
| 4000 | 0.153 | 0.219 | **0.473** |

### Takeaways
1. **Salience wins every cell on F1** (both question types, all budgets); the lead widens with budget.
2. **Beats the `uniform` control everywhere** → the win comes from the scorer, not just whole-timeline sampling.
3. **Evidence retention blowout** — 0.473 at 4K vs uniform 0.219 (~2.2x), recency 0.153 (~3x).
4. The **Claude scorer fixed the Gemma run's two weak spots**: salience now wins single-hop at every budget and wins/ties at the tight 1000 budget.
5. **Honest caveat:** absolute F1 is low (~0.08–0.22) — hard questions, 7B answerer. The result is *relative* superiority, not solved QA.

Graphs: `salience_final_mistral.png` (accuracy vs budget), `salience_final_evidence.png` (evidence retention).
Raw: `full_mistral.json`. Scores: `scores.json`.

---

## ⭐ Benchmark vs the LoCoMo paper's Mistral-7B (F1 ×100)

Same Mistral-7B, same LoCoMo QA, same F1 metric — only the context strategy differs. The
paper's "Base" Mistral truncates the conversation to fit 8K, then answers (≈ recency). Ours
compacts to a smaller budget, then answers. → fair "quality per token of context" comparison.

| Setup (same Mistral-7B answerer) | Context | Single-hop | Multi-hop |
|---|---|---|---|
| LoCoMo paper: Mistral-7B (truncation) | 8K | 10.2 | 12.8 |
| Ours: SalienceCompact | 1K | 9.7 | 8.2 |
| Ours: SalienceCompact | 2K | 13.3 | 17.0 |
| **Ours: SalienceCompact** | **4K** | **22.4** | **22.1** |

**At 4K (half the paper's 8K), SalienceCompact beats the paper's Mistral on both — 2.2x single-hop, 1.7x multi-hop.** Even at 2K (¼ the context) it already wins both.
Caveat: only multi-hop + single-hop run (no temporal/open-domain/adversarial), so no comparable "Overall." Graphic: `comparison_table.png`.

---

## Earlier run — one-shot, Gemma-3-4B (superseded by the Mistral run above)

First full run used Gemma-4B as both scorer and answerer. Same trends (summarization plateaus,
selection scales, ~2x evidence retention), but a weak/degenerate scorer distribution and
Gemma lost single-hop + the tight budget. Kept for history: `full_oneshot_results.json`,
`salience_demo.png`. The Mistral + Claude-Haiku run supersedes it.

---

## Pipeline (reproducible)

1. `anthropic_score.py` (Mac, Claude Haiku) → `scores.json` ({sample_id:{dia_id:score}}). Key stays local.
2. Serve Mistral-7B on the GPU via ollama; copy `scores.json` over.
3. `salience_locomo.py --scores-file scores.json` (QA_MODEL=mistral:7b) → `full_mistral.json`.
4. Graphs: `make_final_graph.py`, `make_comparison_table.py`.

**Methods:** naive (uniform summary), recency (keep most recent), uniform (evenly-spaced control), salience (ours).

## Hard-won lessons
- Run the model server robustly (it crashed mid-run once → silent empty answers → garbage F1 with 173% CV). Always watch the empty-answer / scorer-health check.
- Never put API keys on a leased pod — score with Anthropic locally, pass only the scores file to the pod.
- Keep our method **question-agnostic** (compact once, answer many) — that's the realistic memory setting; question-aware compaction is just retrieval.
