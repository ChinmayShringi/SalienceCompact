# SalienceCompact — Benchmark Plan (LoCoMo memory layer)

## What we are optimizing for (read first)

> **Under a fixed context-token budget, does SalienceCompact preserve a long
> conversation's memory better than baseline compaction strategies — measured by
> answer accuracy — using the same LLM for every method, varying only how the
> context is compacted?**

- **The bottleneck is the context window** (finite) and the fact that model quality
  degrades as the window fills. So the only axis that matters is **accuracy at a fixed
  context-token budget** — *"given you can keep only N tokens, which N do you keep to
  answer best?"*
- **Cost is irrelevant** — not compute, not latency, not scorer/summarizer token
  overhead. Assume effectively infinite compute. Do not measure or pitch cost savings.
- **This is a memory layer in front of one LLM — NOT an agent.** No tools, no agent
  loop, no task execution. Just: compact the conversation → LLM answers from the
  compacted memory.

## Core design decisions (locked)

1. **Question-AGNOSTIC compaction.** We compact the conversation **once, without knowing
   the future questions**, then answer many questions from that single compacted memory.
   This is the honest "memory" framing. (Re-compacting per-question = retrieval/RAG, a
   different and easier problem — we do NOT do that for our method.)
2. **Same answer LLM for every method.** Only the compaction strategy varies.
3. **Benchmark:** LoCoMo (`data/locomo10.json`), QA task only.
4. **Metrics:** exactly LoCoMo's own rubric/eval (F1 + exact match via the repo's
   `task_eval/evaluation.py`), **plus** evidence retention (objective, model-free).
   Report **by category** (multi-hop = cat 1, single-hop = cat 4, etc.), not just average.
5. **Budget sweep:** 1000 / 2000 / 4000 final-context tokens → the accuracy-vs-budget
   curve is the headline graph.

## Answer model

LoCoMo paper used **Mistral-7B-Instruct** and **Llama-2-Chat-70B** (open) + GPT-3.5/4.
Repo natively supports `gemma / llama / mistral`.

- **Default (recommended):** `Llama-3.1-70B-Instruct` — same family as the paper's
  Llama-2-70B, but current, so numbers are credible. Cost is no object, so use the big one.
- **Match-paper option:** `Mistral-7B-Instruct-v0.3` or `Llama-2-70B-Chat` (exact paper
  models, but dated).
- **Debug option:** any small instruct model to get the pipeline correct first.

Serve via vLLM (OpenAI-compatible). One model, served once, used by all methods.

> NOTE: our prior runs used Gemma-3-4B as both scorer and answerer — too weak, gave low
> absolute F1. Moving to a 70B answerer is the single biggest credibility upgrade.

## Methods

**Build priority = our method first.** RAG/BM25 baselines are planned but Phase 2.

### Phase 1 — our method + the controls we already have
1. **recency** — keep the most recent turns until budget full. (done)
2. **naive summary** — uniform single-pass summary of the whole conversation to budget. (done)
3. **uniform** — keep evenly-spaced turns (CONTROL: same whole-timeline coverage as
   salience, no smart scoring; proves the scorer adds value). (done)
4. **salience (OURS)** — score each turn 0–1 by general importance (question-agnostic),
   keep highest-importance verbatim, compress medium, drop low; reassemble in order. (done)

### Phase 2 — add the strong competitor (later)
5. **bm25_dialogue** — BM25 retrieval over dialogue chunks. NOTE: this is *question-aware*
   (it sees the query), so it is a tough, slightly unfair-to-us comparison. Include it
   honestly and report it as such.
6. **rag_session_summary** — BM25 over LoCoMo's provided session summaries.
7. **full context** — no compaction, upper-bound reference (if it fits the model).

## Metrics (use LoCoMo's own)

- **F1 + exact match** — via the repo's `task_eval/evaluation.py` (`normalize_answer`,
  `f1_score`). Match the paper's rubric exactly so numbers are comparable.
- **Evidence retention** — of the gold `evidence` dia_ids a question needs, what fraction
  survive in the compacted memory? Model-free, objective. Our strongest, un-gameable metric.
- Report per budget AND per category (multi-hop vs single-hop is the key split).
- **Do NOT leak gold evidence into compaction** — evidence IDs are evaluation-only.

## Headline outputs

- **Table:** method × budget → F1 (+ EM, + evidence retention), split by category.
- **Graph (the money chart):** x = token budget, y = F1; one line per method. Win = the
  salience line sits above recency/naive/uniform, and the gap grows with budget.

## Run order

0. Serve the answer model on vLLM (8×H100 available; cost no object → use 70B).
1. Wire the harness to the vLLM OpenAI endpoint (swap out the ollama client).
2. **Smoke test:** 1 conversation, ~5 questions, methods recency+uniform+salience, budget
   2000, WITH the empty-answer health check. Confirm real (non-empty) answers.
3. Freeze config.
4. Full run: all 10 conversations, all cat-1 + cat-4 questions, budgets 1k/2k/4k.
5. Aggregate → table + the accuracy-vs-budget graph.
6. (Phase 2) Add bm25_dialogue / rag_session_summary, re-run, re-plot.

## What is ALREADY done (status)

- `salience_locomo.py` — one-shot harness (recency/naive/uniform/salience, scoring, QA,
  F1/EM, evidence survival, diagnostics). **Done.**
- `salience_iterative.py` — repeated-compaction variant + stability + health check. **Done.**
- **One-shot result (Gemma-4B answerer)** in `full_oneshot_results.json` + `RESULTS_SUMMARY.md`:
  salience scales with budget while summarization plateaus; ~2× evidence retention; beats the
  uniform control. **This is our current result — needs re-running with a 70B answerer.**

## Remaining work (this plan)

1. Stand up vLLM + a 70B answer model; point the harness at it (replace ollama client).
2. Re-run the full sweep with the strong model → credible numbers + the graph.
3. (Phase 2) Add the RAG/BM25 baselines.

## Hard rules / lessons learned

- **Run the model server robustly** (it crashed mid-run before → garbage zeros). Always run
  with the **empty-answer health check**; if empty-rate > 5%, the numbers are NOT trustworthy
  — restart the server and re-run. Never trust silent failures.
- **Don't leak gold evidence** into context construction.
- **Don't compare to the paper's old GPT-3.5/4 numbers** — this is a modern open-model rerun.
- **Don't optimize thresholds after seeing final results** — freeze config on the smoke set.
- **Stay question-agnostic for our method** — don't quietly turn it into retrieval.

## Honest framing for the pitch

> "On LoCoMo, a public long-term conversational-memory benchmark, we use the same open-source
> answer model across all methods and vary only the memory-compaction strategy. Compacting
> question-agnostically (without seeing future questions), SalienceCompact scores each segment
> by importance, preserves load-bearing facts verbatim, compresses the routine, and drops
> noise. Under a fixed context budget it preserves more answerable memory than recency cut,
> uniform summarization, and even-spacing — and the advantage grows as the budget grows,
> because summarization plateaus while selection scales."
