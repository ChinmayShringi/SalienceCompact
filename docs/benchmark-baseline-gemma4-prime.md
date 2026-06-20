# Gemma 4 31B Benchmark Baseline On Prime Intellect

This note captures the first stock `vLLM` baseline we recorded for the hackathon on a Prime Intellect `H100 80GB` pod using `google/gemma-4-31B-it`.

Related artifacts:

- dashboard: [docs/assets/gemma4-31b-prime-dashboard.svg](/Users/nitin/Documents/etch-inference-hktn/docs/assets/gemma4-31b-prime-dashboard.svg)
- benchmark summary: [benchmark-results-remote/stock-gemma4-31b/summary.csv](/Users/nitin/Documents/etch-inference-hktn/benchmark-results-remote/stock-gemma4-31b/summary.csv)
- raw aggregates: [benchmark-results-remote/stock-gemma4-31b](/Users/nitin/Documents/etch-inference-hktn/benchmark-results-remote/stock-gemma4-31b)
- rerun script: [scripts/run_gemma4_prime_baseline.sh](/Users/nitin/Documents/etch-inference-hktn/scripts/run_gemma4_prime_baseline.sh)
- `XL` overflow rerun script: [scripts/run_gemma4_prime_kv_xl.sh](/Users/nitin/Documents/etch-inference-hktn/scripts/run_gemma4_prime_kv_xl.sh)
- `XL` miss-rate sweep: [scripts/run_gemma4_prime_kv_xl_miss_sweep.sh](/Users/nitin/Documents/etch-inference-hktn/scripts/run_gemma4_prime_kv_xl_miss_sweep.sh)

## Setup

- model: `google/gemma-4-31B-it`
- server: stock `vLLM`
- GPU: `1x H100 80GB`
- dtype: `bfloat16`
- `gpu_memory_utilization`: `0.92`
- serving cap: `max_model_len=24000`

We originally attempted `max_model_len=30000`, but that did not fit on a single `H100 80GB` with stock KV cache settings. For the baseline run, we reduced the server cap to `24000` and benchmarked `8192` and `22000` token targets.

## Exact Server Launch

```bash
vllm serve google/gemma-4-31B-it \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 24000 \
  --gpu-memory-utilization 0.92 \
  --dtype bfloat16
```

## Exact Benchmark Command

```bash
python3 scripts/benchmark_vllm.py \
  --api-base http://127.0.0.1:8000 \
  --model google/gemma-4-31B-it \
  --config-name stock-gemma4-31b \
  --output-dir benchmark-results \
  --contexts 8192,22000 \
  --concurrencies 1,4 \
  --requests-per-config 4 \
  --traffic-modes shared_prefix,unique,mixed \
  --metrics-url http://127.0.0.1:8000/metrics
```

## Baseline Summary

| Context | Concurrency | Traffic | TTFT p95 | Latency p95 | Avg tok/s |
| --- | ---: | --- | ---: | ---: | ---: |
| 8192 | 1 | shared_prefix | 2.88s | 9.42s | 31.03 |
| 8192 | 4 | shared_prefix | 11.39s | 18.25s | 20.94 |
| 22000 | 1 | shared_prefix | 4.79s | 11.97s | 21.41 |
| 22000 | 4 | shared_prefix | 37.90s | 45.07s | 11.26 |
| 8192 | 1 | unique | 1.37s | 7.92s | 32.49 |
| 8192 | 4 | unique | 11.42s | 18.27s | 20.08 |
| 22000 | 1 | unique | 4.80s | 11.98s | 21.39 |
| 22000 | 4 | unique | 37.78s | 44.96s | 11.25 |
| 8192 | 1 | mixed | 1.37s | 7.91s | 32.49 |
| 8192 | 4 | mixed | 11.40s | 18.25s | 20.10 |
| 22000 | 1 | mixed | 4.78s | 11.96s | 21.42 |
| 22000 | 4 | mixed | 37.79s | 44.97s | 11.27 |

## Compact Three-Way Comparison

This is the most submission-ready comparison from the current Gemma runs: the hardest stock case at `22000` tokens and concurrency `4`, compared against the two reuse-heavy controls.

| Mode | Prompt structure | TTFT p95 | Latency p95 | Avg tok/s | Prefix hit rate |
| --- | --- | ---: | ---: | ---: | ---: |
| `stock` | low-reuse `unique` traffic | `37.71s` | `44.89s` | `11.28` | `0.0%` |
| `system_prompt_reuse` | stable system prompt, unique user suffix | `1.91s` | `10.01s` | `26.41` | `90.0%` |
| `aggressive_prefix_reuse` | stable system prompt plus large shared user prefix | `0.18s` | `6.30s` | `33.40` | `99.99%` |

Takeaway:

- stock `vLLM` already gets a large win from prompt reuse when the prefix is truly stable
- `system_prompt_reuse` captures a big middle ground that looks realistic for many agent workloads
- `aggressive_prefix_reuse` is the best-case stock-prefix-caching result
- the warm-tier opportunity is the remaining low-reuse long-context case, where stock prefix caching cannot help much

## What This Means

- The cleanest control case is `8192` tokens at concurrency `1`.
- The most painful stock-vLLM case on this hardware is `22000` tokens at concurrency `4`.
- That long-context, multi-request regime is where we should expect a DRAM warm-tier KV strategy to help most.
- Prefix reuse is not enough by itself to remove the tail-latency spike at `22000` tokens on one `H100`.

## Recommended Comparison Protocol

When we compare modified `vLLM` against stock, keep all of these fixed:

- same model: `google/gemma-4-31B-it`
- same server cap: `max_model_len=24000`
- same benchmark matrix
- same prompt/output settings
- same pod shape: `1x H100 80GB`

Only change one serving feature at a time:

1. stock baseline
2. stock baseline plus prefix/system-prompt reuse validation
3. modified `vLLM` with DRAM warm-tier KV handling
4. optional stretch configs after the primary comparison is stable

## `XL` Overflow Profile

For the DRAM warm-tier showcase, we now use an `XL` profile:

- model weights plus the active KV working set exceed what comfortably fits in one `H100 80GB`
- requests rotate across a larger shared-prefix set so local GPU prefix caching cannot explain the whole result
- the benchmark explicitly caps offload eligibility to the long reusable prefix via `kv_transfer_params.max_offload_tokens`

Current default `XL` shape:

- model: `google/gemma-4-31B-it`
- server cap: `max_model_len=30000`
- traffic: `rotating_prefix_reuse`
- target context: `26000`
- concurrency: `4`
- requests: `36`
- prefix set size: `12`
- CPU offload budget: `12 GiB`
- offload policy knobs: eager store (`store_threshold=0`), prompt-only offload

Representative command:

```bash
PORT=8010 \
OUTPUT_DIR=/root/etch-bench-sync/results \
CONFIG_NAME=gemma4-31b-kv-xl-lru-eager \
CONTEXTS=26000 \
CONCURRENCIES=4 \
REQUESTS_PER_CONFIG=36 \
PREFIX_SET_SIZE=12 \
KV_CPU_BYTES_TO_USE_GB=12 \
KV_MAX_OFFLOAD_TOKENS=22000 \
KV_STORE_THRESHOLD=0 \
KV_EVICTION_POLICY=lru \
bash scripts/run_gemma4_prime_kv_xl.sh
```

First overflow results on the Prime `H100 80GB` pod:

| Config | TTFT p95 | Latency p95 | Avg tok/s | External KV prompt tokens | GPU->CPU offload | CPU->GPU reload |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `XL lru` | `7.66s` | `10.83s` | `12.53` | `18,720` | `106.28 GB` | `2.37 GB` |
| `XL reuse_lru` | `7.64s` | `10.84s` | `12.50` | `18,720` | `106.25 GB` | `2.37 GB` |

What changed versus the earlier conservative overflow attempt:

- the eager-store profile finally produces non-zero `external_kv_transfer` traffic
- that means this profile is actually exercising DRAM-backed miss recovery, not just local GPU prefix reuse
- on this first pass, `reuse_lru` is effectively tied with `lru`, so the benchmark config is good but the policy still needs a stronger differentiator

## `XL` Miss-Rate Targets

For submission-ready benchmarking, we should treat `10%`, `50%`, and `90%` as target miss-rate bands for the external KV tier, not as values the server can enforce directly.

Recommended miss-rate metric:

- `external_prefix_cache_miss_rate = 1 - external_prefix_cache_hit_rate`
- where `external_prefix_cache_hit_rate = external_prefix_cache_hits / external_prefix_cache_queries`

Why this definition:

- it isolates the DRAM-backed recovery path
- it avoids conflating local GPU prefix-cache wins with warm-tier behavior
- it matches the question we actually care about: once a request falls through to external lookup, how often do we still miss?

Current preset mapping:

| Target band | Intent | Prefix set size | Requests | CPU offload budget |
| --- | --- | ---: | ---: | ---: |
| `10%` | DRAM tier should usually hit | `2` | `20` | `20 GiB` |
| `50%` | balanced pressure and recovery | `6` | `24` | `16 GiB` |
| `90%` | mostly cold external lookups | `12` | `36` | `12 GiB` |

These presets all keep the same `XL` backbone:

- model `google/gemma-4-31B-it`
- `26000` target context tokens
- concurrency `4`
- `max_model_len=30000`
- prompt-only offload
- eager storage with `store_threshold=0`

Run one target band:

```bash
TARGET_MISS_RATE=50 \
PORT=8010 \
bash scripts/run_gemma4_prime_kv_xl.sh
```

Run the full sweep:

```bash
bash scripts/run_gemma4_prime_kv_xl_miss_sweep.sh
```

Important note:

- the exact achieved miss rate must be read from the output metrics after each run
- we now stop the headline sweep at `90%`; beyond that, results are mostly cold-path torture tests rather than decision-useful benchmark points
- the currently validated `90%`-style regime is the `12`-prefix, `12 GiB` eager-store profile: it measured about `93.35%` external miss rate on the Prime `H100 80GB`
- the stock `50%` preset is `6` prefixes with `16 GiB` of CPU offload: it measured about `35.69%` external miss rate on the same pod
- a calibrated near-`50%` candidate is `8` prefixes with `14 GiB` of CPU offload: it measured about `45.65%` external miss rate on the same pod
- the current `10%` candidate is `2` prefixes with `20 GiB` of CPU offload: it measured about `25.74%` external miss rate on the same pod
- if the achieved rate is too low, increase `PREFIX_SET_SIZE` or decrease `KV_CPU_BYTES_TO_USE_GB`
- if the achieved rate is too high, decrease `PREFIX_SET_SIZE` or increase `KV_CPU_BYTES_TO_USE_GB`

Current measured table:

| Target preset | Parameters | Achieved external miss rate | TTFT p95 | Latency p95 | Avg tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| `10%` stock | `2 prefixes / 20 GiB` | `25.74%` | `5.42s` | `9.34s` | `19.81` |
| `50%` stock | `6 prefixes / 16 GiB` | `35.69%` | `9.48s` | `13.83s` | `13.62` |
| `50%` calibrated | `8 prefixes / 14 GiB` | `45.65%` | `7.63s` | `10.85s` | `13.17` |
| `90%` stock | `12 prefixes / 12 GiB` | `93.35%` | `7.66s` | `10.83s` | `12.53` |

Why the calibrated `50%` row matters:

- it drives `447,732` external prefix-cache queries and `243,360` external hits, so it clearly exercises the warm-tier recovery path
- it keeps local reuse much lower than the reuse-heavy `10%` calibration attempts, making it a better mid-band reference for DRAM-tier improvement work

What we should focus on next:

- better DRAM warm-tier admission, eviction, and residency policy
- lower-latency miss-path recovery once a request falls through GPU KV
- cleaner attribution between reuse wins and true warm-tier wins
- workload-aware placement that keeps likely-to-reuse prefixes hot without overfitting to perfect reuse
