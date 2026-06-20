Yes. Here is the full benchmark plan I would give Claude Code.

The key idea:

> We are not making LoCoMo agentic. We are using LoCoMo as a **long-conversation memory benchmark**. SalienceCompact becomes a **memory/context layer** in front of the same open-source LLM. Then we compare memory strategies under the same answer model and same token budget.

LoCoMo is usable for this because the public repo includes `data/locomo10.json`, where each sample contains conversations, generated observations, session summaries, event summaries, and QA annotations with question, answer, category, and evidence IDs when available. ([GitHub][1]) The benchmark itself is built for very long-term conversation memory: about 300 turns and 9K tokens on average across up to 35 sessions, with QA, event summarization, and multimodal dialogue generation tasks. ([arXiv][2])

Prime Intellect is fine for this because you mainly need a GPU instance to run vLLM/HuggingFace inference. Their public site advertises on-demand compute, 1 to 256 GPUs, and examples including H100/H200-class GPUs, but I cannot see your team billing page because it is behind login, so check credits and active spend from your dashboard manually. ([Prime Intellect][3])

## Final benchmark objective

We want to produce one strong table and one strong graph:

```text
Question:
Under a fixed context budget, does SalienceCompact preserve long-conversation memory better than recency cut, uniform summary, and RAG?

Dataset:
LoCoMo public QA benchmark

Backbone:
same open-source answer model for every method

Methods:
1. Full context
2. Recency cut
3. Naive summary
4. BM25/RAG over dialogue chunks
5. RAG over session summaries
6. SalienceCompact
7. SalienceCompact rules-only ablation

Budgets:
512, 1024, 2048, 4096 tokens

Metrics:
QA F1, exact match, semantic judge correctness, tokens used, compression ratio, latency
```

The claim is not “we beat GPT-4.” The claim is:

> “Using the same open-source answer model on LoCoMo QA, SalienceCompact improves memory-context construction under tight token budgets.”

## Model choice

Use one model first. Do not start with multiple models.

Recommended first run:

```text
Answer model: Qwen2.5-7B-Instruct or Qwen3-8B-Instruct
Serving: vLLM OpenAI-compatible server
Scorer/summarizer model: same model first
Judge model: same model or Qwen2.5-32B/Qwen3-32B if available
```

For a stronger run on Prime Intellect:

```text
Answer model: Qwen2.5-32B-Instruct or Qwen3-32B-Instruct
GPU: H100/H200/B200-class if available
Serving: vLLM
```

Start with 7B/8B to debug. Only move to 32B after the pipeline is correct.

## Hardware plan on Prime Intellect

Use the dashboard flow roughly like this:

```text
1. Go to Prime Intellect dashboard.
2. Check team billing/credits.
3. Launch a single GPU instance first.
4. Choose H100/H200 if available.
5. Use Ubuntu + CUDA + PyTorch image if available.
6. Add SSH key.
7. Attach enough disk, ideally 150GB to 250GB.
8. SSH in.
9. Run everything inside tmux.
10. Stop the instance immediately after runs finish.
```

Suggested GPU choices:

```text
Debug run:
A100/H100/H200, 7B/8B model

Serious run:
H100/H200/B200, 32B model if memory allows

Emergency cheap run:
7B/8B model only, smaller batch size, no 32B judge
```

Do not start with 32B. You will waste time debugging infra.

## Repository layout

Create a new repo or folder separate from the original LoCoMo repo:

```text
salience-locomo-bench/
  README.md
  requirements.txt
  configs/
    qwen7b.yaml
    qwen32b.yaml
  data/
    locomo10.json
  salience/
    chunking.py
    tokenization.py
    compactors.py
    scorer.py
    prompts.py
    llm_client.py
  baselines/
    recency.py
    summary.py
    bm25.py
    session_rag.py
  eval/
    locomo_loader.py
    answer_runner.py
    metrics.py
    semantic_judge.py
    aggregate.py
  scripts/
    setup_prime.sh
    serve_vllm.sh
    run_smoke.sh
    run_full.sh
    make_plots.py
  results/
    predictions/
    csv/
    plots/
```

Clone LoCoMo and copy or reference `data/locomo10.json`. The LoCoMo repo already includes scripts for evaluating OpenAI, Anthropic, Gemini, HuggingFace models, and RAG evaluation, plus `task_eval/evaluate_qa.py`, `evaluation.py`, and `rag_utils.py`. ([GitHub][1])

## Core pipeline

For each QA item:

```text
conversation + question
        ↓
memory/context method
        ↓
compacted context under budget
        ↓
same answer model
        ↓
prediction
        ↓
LoCoMo metric + semantic judge
```

Implementation shape:

```python
def run_one_qa(sample, qa_item, method, budget, answer_model):
    conversation = sample["conversation"]
    question = qa_item["question"]

    context_bundle = build_context(
        method=method,
        conversation=conversation,
        question=question,
        budget_tokens=budget,
    )

    answer = answer_model.generate(
        system="Answer using only the provided conversation context.",
        user=f"Context:\n{context_bundle.context}\n\nQuestion:\n{question}\n\nAnswer briefly."
    )

    return {
        "sample_id": sample["sample_id"],
        "question": question,
        "gold_answer": qa_item["answer"],
        "category": qa_item.get("category"),
        "method": method,
        "budget": budget,
        "prediction": answer,
        "context_tokens": context_bundle.context_tokens,
        "compaction_input_tokens": context_bundle.compaction_input_tokens,
        "compaction_output_tokens": context_bundle.compaction_output_tokens,
        "selected_chunk_ids": context_bundle.selected_chunk_ids,
    }
```

## Context methods

### 1. Full context

Use all conversation text if it fits. This is your upper bound.

```text
full_context:
  include all sessions and all turns
  truncate only if model max length is exceeded
```

### 2. Recency cut

Keep only the last N tokens.

```text
recency:
  flatten conversation chronologically
  take last budget_tokens
```

This should be weak on old-memory questions.

### 3. Naive summary

Summarize the full conversation to the budget.

```text
summary:
  prompt model to summarize all conversation facts relevant to the user relationship
  target budget = 512/1024/2048/4096
  answer question from summary
```

This is a strong baseline, but it can lose exact details.

### 4. BM25/RAG over dialogue chunks

Chunk the conversation into turns or small windows. Retrieve chunks using the question.

```text
bm25_dialogue:
  index chunks
  query = question
  retrieve top chunks until budget full
  preserve exact text
```

This is dangerous because it may beat you on simple factual questions.

### 5. RAG over session summaries

LoCoMo provides generated session summaries in the dataset. These were included as databases for RAG evaluation in the original repo. ([GitHub][1])

```text
rag_session_summary:
  index session summaries
  retrieve top summaries
  answer from retrieved summaries
```

### 6. SalienceCompact

This is your main method.

```text
salience:
  chunk conversation by session and turn windows
  score each chunk against the question
  preserve exact high-salience chunks
  compress medium-salience chunks
  discard low-salience chunks
  include metadata: session number, date, speaker names, dia_ids
  fit final context under budget
```

### 7. SalienceCompact rules-only

This is critical. It tells whether the LLM scorer actually adds value.

```text
rules_only:
  no LLM salience scorer
  use deterministic rules:
    preserve chunks with names, dates, places, preferences, plans, relationships
    preserve chunks sharing entities with question
    preserve evidence-like turns if BM25 overlap is high
    drop greetings, filler, repeated small talk
```

If rules-only matches SalienceCompact, your learned scorer is not the contribution.

## SalienceCompact design

Chunk format:

```json
{
  "chunk_id": "sample_0_session_12_turns_4_8",
  "session_id": "session_12",
  "date_time": "...",
  "speaker_a": "...",
  "speaker_b": "...",
  "dia_ids": ["D123", "D124"],
  "text": "..."
}
```

Scorer prompt:

```text
You are compacting a long conversation so an LLM can answer a memory question.

Question:
{question}

Conversation segment:
{segment}

Score how important this segment is for answering the question.

High importance:
- contains the answer
- contains names, dates, preferences, plans, relationships, places, events
- helps connect multiple facts across sessions
- resolves pronouns, temporal references, or causal links

Low importance:
- greetings
- small talk
- unrelated details
- repeated information
- details not useful for this question

Return valid JSON only:
{
  "importance": 0.0,
  "action": "discard | compress | summarize | preserve_exact",
  "reason": "short reason",
  "compressed": "short compressed version if needed"
}
```

Policy:

```text
importance >= 0.85:
  preserve exact

0.55 <= importance < 0.85:
  summarize, but keep names/dates/places verbatim

0.25 <= importance < 0.55:
  compress to one line

importance < 0.25:
  discard
```

Final budget allocation:

```text
reserve 15% of budget for metadata and answer prompt
use 85% for memory context
sort chunks by importance
place exact chunks first
then compressed chunks
then summaries
deduplicate repeated facts
never exceed budget
```

## Token accounting

You must count method cost honestly.

For each row, log:

```text
answer_prompt_tokens
answer_completion_tokens
compaction_prompt_tokens
compaction_completion_tokens
summarization_prompt_tokens
summarization_completion_tokens
total_llm_tokens
final_context_tokens
compression_ratio
latency_seconds
```

This matters because your toy benchmark showed SalienceCompact can preserve more, but it may cost more due to scoring overhead. The benchmark has to show whether the extra cost buys better answer correctness.

## Evaluation metrics

Use three metrics.

### 1. Official-style QA F1 / exact match

LoCoMo’s evaluation code calls `eval_question_answering` and writes per-question F1 into the output JSON. ([GitHub][4])

Use this first.

### 2. Semantic judge correctness

Some answers will be paraphrases, so add open-model judging.

Judge prompt:

```text
Gold answer:
{gold_answer}

Model answer:
{prediction}

Question:
{question}

Is the model answer semantically correct?
Return JSON:
{
  "correct": true/false,
  "score": 0.0-1.0,
  "reason": "short"
}
```

### 3. Evidence recall

LoCoMo QA entries include evidence IDs when available. ([GitHub][1])

Measure:

```text
evidence_recall = number of gold evidence dia_ids included in compacted context / number of gold evidence dia_ids
```

This is very important for your method. Even if answer quality is noisy, evidence recall shows whether SalienceCompact actually selected the right memory.

## Budget sweep

Use these budgets:

```text
512
1024
2048
4096
```

Why not 16K first? Because LoCoMo averages around 9K tokens. At 16K, full context may fit and compaction advantage disappears. Tight budgets are where your method should show value.

Optional later:

```text
8192
full_context
```

## Run order

### Phase 0: Prime setup

```bash
sudo apt update
sudo apt install -y git git-lfs tmux htop nvtop build-essential python3.11 python3.11-venv
git lfs install
```

Create environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -U pip wheel setuptools
pip install vllm transformers accelerate datasets sentence-transformers rank-bm25 pandas numpy tqdm matplotlib scikit-learn tiktoken openai pydantic
```

### Phase 1: Clone LoCoMo

```bash
git clone https://github.com/snap-research/LoCoMo.git external/LoCoMo
mkdir -p data
cp external/LoCoMo/data/locomo10.json data/locomo10.json
```

### Phase 2: Serve model

For 7B/8B:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90
```

For 32B, only after the 7B run works:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-32B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90
```

Set client env:

```bash
export OPENAI_BASE_URL=http://localhost:8000/v1
export OPENAI_API_KEY=local
```

### Phase 3: Smoke run

Run only:

```text
1 sample
5 questions
budget 1024
methods: recency, bm25, salience
```

Command shape:

```bash
python eval/answer_runner.py \
  --data data/locomo10.json \
  --out results/predictions/smoke.jsonl \
  --methods recency bm25_dialogue salience \
  --budgets 1024 \
  --limit-samples 1 \
  --limit-questions 5 \
  --answer-model Qwen/Qwen2.5-7B-Instruct
```

Do not run full until smoke passes.

### Phase 4: Full 7B run

```bash
python eval/answer_runner.py \
  --data data/locomo10.json \
  --out results/predictions/qwen7b_full.jsonl \
  --methods full recency summary bm25_dialogue rag_session_summary salience salience_rules_only \
  --budgets 512 1024 2048 4096 \
  --answer-model Qwen/Qwen2.5-7B-Instruct
```

### Phase 5: Aggregate

```bash
python eval/aggregate.py \
  --predictions results/predictions/qwen7b_full.jsonl \
  --out-csv results/csv/qwen7b_summary.csv \
  --out-md results/qwen7b_summary.md
```

### Phase 6: Plot

```bash
python scripts/make_plots.py \
  --summary results/csv/qwen7b_summary.csv \
  --out-dir results/plots
```

Generate:

```text
accuracy_vs_budget.png
f1_vs_budget.png
semantic_correct_vs_budget.png
evidence_recall_vs_budget.png
tokens_vs_accuracy.png
```

## Final table format

You want a table like this:

| Method              | 512 | 1024 | 2048 | 4096 | Avg tokens | Evidence recall |
| ------------------- | --: | ---: | ---: | ---: | ---------: | --------------: |
| Recency             |   x |    x |    x |    x |          x |               x |
| Naive summary       |   x |    x |    x |    x |          x |               x |
| BM25 dialogue       |   x |    x |    x |    x |          x |               x |
| RAG session summary |   x |    x |    x |    x |          x |               x |
| SalienceCompact     |   x |    x |    x |    x |          x |               x |
| Rules-only          |   x |    x |    x |    x |          x |               x |

The most important graph:

```text
X-axis: token budget
Y-axis: semantic correctness or F1
Lines: recency, summary, BM25, SalienceCompact, rules-only
```

## What result would be good

Strong result:

```text
SalienceCompact beats recency and summary at 512/1024/2048.
SalienceCompact matches or beats BM25 on multi-hop/temporal questions.
Rules-only is worse than full SalienceCompact.
Evidence recall is higher for SalienceCompact.
```

Acceptable result:

```text
SalienceCompact beats recency and summary, but BM25 wins overall.
SalienceCompact wins on temporal or multi-hop slices.
```

Bad result:

```text
BM25 beats SalienceCompact everywhere.
Rules-only equals full SalienceCompact.
SalienceCompact costs much more and does not improve correctness.
```

If bad, pivot claim:

> “SalienceCompact is not better than retrieval for question-aware QA, but it is useful when exact evidence must be preserved and retrieval is unavailable or weak.”

## Critical implementation warnings

Do not leak gold evidence into the method. Evidence IDs are only for evaluation.

Do not compare against original GPT-3.5/GPT-4 LoCoMo numbers. Use a modern open-model rerun.

Do not only report average score. Report by category, especially temporal and multi-hop.

Do not hide compaction/scoring tokens. Count them.

Do not optimize thresholds after seeing final results. Use smoke set for debugging, then freeze config.

## Copy-paste prompt for Claude Code

Use this directly.

We are building a LoCoMo QA benchmark for SalienceCompact.

Goal:
Evaluate SalienceCompact as a memory/context-construction method for long-conversation QA. It is not an agent. It is a context layer in front of the same open-source answer model.

Dataset:
Use LoCoMo public repo:
[https://github.com/snap-research/LoCoMo](https://github.com/snap-research/LoCoMo)
Use data/locomo10.json.
Focus only on QA first.

Backbone model:
Use a local OpenAI-compatible vLLM endpoint.
Default answer model: Qwen/Qwen2.5-7B-Instruct.
All methods must use the same answer model.

Methods to implement:

1. full
2. recency
3. summary
4. bm25_dialogue
5. rag_session_summary
6. salience
7. salience_rules_only

Budgets:
512, 1024, 2048, 4096 final context tokens.

Main pipeline:
For every sample and QA item:

* load full conversation
* build context using selected method and budget
* ask same answer model to answer using only that context
* save prediction and metadata to JSONL

SalienceCompact:

* split conversation into session/turn-window chunks
* include metadata: session id, date/time, speaker names, dia_ids
* score each chunk against the question using JSON-only prompt
* preserve exact high-importance chunks
* summarize medium-importance chunks
* compress low-medium chunks
* discard low-importance chunks
* fit final context under budget
* log selected chunk IDs, token usage, and compaction calls

Rules-only ablation:

* no LLM scorer
* preserve chunks with entity overlap, dates, names, places, preferences, plans, relationships
* preserve chunks with high BM25 overlap
* drop greetings, filler, repeated small talk

Baselines:

* recency = last N tokens
* summary = summarize full conversation to budget
* bm25_dialogue = BM25 over dialogue chunks
* rag_session_summary = BM25 over provided session summaries

Metrics:

* F1/exact match using LoCoMo task_eval/evaluation.py if possible
* semantic judge correctness using same local model or a larger local model if configured
* evidence recall using QA evidence dia_ids when available
* final context tokens
* total LLM tokens including compaction and summary calls
* latency
* compression ratio

Outputs:

* results/predictions/*.jsonl
* results/csv/summary.csv
* results/*.md
* results/plots/accuracy_vs_budget.png
* results/plots/evidence_recall_vs_budget.png
* results/plots/tokens_vs_accuracy.png

Run order:

1. Implement loader and context builders.
2. Run smoke test: 1 sample, 5 questions, methods recency/bm25_dialogue/salience, budget 1024.
3. Fix bugs.
4. Freeze config.
5. Run full Qwen 7B benchmark.
6. Aggregate and plot.
7. Only then optionally run Qwen 32B.

Important:
Do not use gold evidence during context construction. Evidence is evaluation only.
Do not compare to original GPT-3.5/GPT-4 numbers. This is an open-model rerun.
Do not build UI yet. Benchmark result is the product.

## Final pitch wording

Use this once results are ready:

> “Because EvoMemBench is not publicly runnable yet, we evaluated SalienceCompact on LoCoMo, a public long-term conversational memory benchmark. We use the same open-source answer model across all methods and vary only the memory/context-construction strategy. Under tight token budgets, SalienceCompact preserves high-salience conversation evidence by scoring each segment, preserving exact load-bearing facts, compressing medium-value context, and discarding noise.”

This is a clean, honest benchmark plan.

[1]: https://github.com/snap-research/LoCoMo "GitHub - snap-research/locomo · GitHub"
[2]: https://arxiv.org/abs/2402.17753 "[2402.17753] Evaluating Very Long-Term Conversational Memory of LLM Agents"
[3]: https://www.primeintellect.ai/ "Prime Intellect - The Open Stack for Self-Improving Agents"
[4]: https://github.com/snap-research/locomo/blob/main/task_eval/evaluate_qa.py "locomo/task_eval/evaluate_qa.py at main · snap-research/locomo · GitHub"
