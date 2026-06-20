# Prefix Reuse Validation Plan

This note defines the low-effort companion experiment that should run before the main DRAM warm-tier work.

Goal:

- measure how much stock `vLLM` already gains from local prefix caching
- separate those free wins from any later gain due to KV offload or miss-path improvements

## Why This Matters

If we do not isolate prefix reuse first, we risk overstating the value of our later infrastructure changes.

The story we want is:

- stock `vLLM` already gets some benefit from prompt reuse
- that helps mostly when requests share a stable prefix
- but long-context miss recovery under pressure is still the bigger bottleneck

## New Benchmark Traffic Modes

The benchmark harness now supports three useful comparison modes:

| Traffic mode | What it tests | Expected stock `vLLM` behavior |
| --- | --- | --- |
| `unique` | almost no reusable prefix | near-zero prefix-cache benefit |
| `system_prompt_reuse` | token-identical large system prompt with unique user prompts | moderate benefit from local prefix caching |
| `aggressive_prefix_reuse` | token-identical large system prompt plus a large shared user prefix and a small unique tail | strongest stock prefix-cache benefit |

The reuse-heavy modes receive one untimed warmup request before measurement so the benchmark reflects steady-state reuse rather than cold-start behavior.

## Metrics To Watch

The benchmark summary now surfaces these fields directly:

- `prefix_cache_queries`
- `prefix_cache_hits`
- `prefix_cache_hit_rate`
- `prompt_tokens_cached`
- `prompt_tokens_cache_hit`
- `prefill_kv_computed_tokens`
- `local_cache_token_ratio`

Interpretation:

- `prefix_cache_hit_rate` tells us whether the cache is being consulted successfully.
- `prompt_tokens_cache_hit` tells us how many prompt tokens came from local cache instead of being recomputed.
- `local_cache_token_ratio` is a cached-versus-computed ratio, so it can be greater than `1.0` when most prompt work is served from cache.
- a simpler derived metric is `cache_served_ratio = prompt_tokens_cache_hit / (prompt_tokens_cache_hit + prefill_kv_computed_tokens)`, which stays in the `0-1` range and is easier to compare across runs.

## Initial Stock Findings

We ran the first stock `vLLM` reuse benchmark on the Prime `H100 80GB` Gemma setup and saved the results under [benchmark-results-remote/stock-gemma4-31b-prefix-reuse](/Users/nitin/Documents/etch-inference-hktn/benchmark-results-remote/stock-gemma4-31b-prefix-reuse).

Side-by-side dashboard:

- [docs/assets/gemma4-31b-warmtier-gap-dashboard.svg](/Users/nitin/Documents/etch-inference-hktn/docs/assets/gemma4-31b-warmtier-gap-dashboard.svg)
- [docs/assets/gemma4-31b-stock-vs-system-prompt-reuse.svg](/Users/nitin/Documents/etch-inference-hktn/docs/assets/gemma4-31b-stock-vs-system-prompt-reuse.svg)
- [docs/assets/gemma4-31b-stock-vs-aggressive-prefix.svg](/Users/nitin/Documents/etch-inference-hktn/docs/assets/gemma4-31b-stock-vs-aggressive-prefix.svg)
- [docs/assets/gemma4-31b-three-way-prefix-comparison.svg](/Users/nitin/Documents/etch-inference-hktn/docs/assets/gemma4-31b-three-way-prefix-comparison.svg)

| Traffic | Context | Concurrency | TTFT p95 | Latency p95 | Prefix hit rate | Derived cache-served ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `unique` | 8192 | 1 | `1.36s` | `7.90s` | `0.3%` | `0.3%` |
| `unique` | 8192 | 4 | `11.40s` | `18.25s` | `0.4%` | `0.4%` |
| `unique` | 22000 | 1 | `4.78s` | `11.95s` | `0.04%` | `0.04%` |
| `unique` | 22000 | 4 | `37.71s` | `44.89s` | `0.0%` | `0.0%` |
| `system_prompt_reuse` | 8192 | 1 | `0.23s` | `6.77s` | `89.6%` | `89.6%` |
| `system_prompt_reuse` | 8192 | 4 | `0.14s` | `6.93s` | `99.8%` | `99.8%` |
| `system_prompt_reuse` | 22000 | 1 | `0.76s` | `7.94s` | `90.0%` | `90.0%` |
| `system_prompt_reuse` | 22000 | 4 | `1.91s` | `10.01s` | `90.0%` | `90.0%` |
| `aggressive_prefix_reuse` | 8192 | 1 | `0.13s` | `6.68s` | `96.7%` | `96.7%` |
| `aggressive_prefix_reuse` | 8192 | 4 | `0.14s` | `6.89s` | `99.8%` | `99.8%` |
| `aggressive_prefix_reuse` | 22000 | 1 | `0.35s` | `6.30s` | `96.9%` | `96.9%` |
| `aggressive_prefix_reuse` | 22000 | 4 | `0.18s` | `6.30s` | `99.99%` | `99.99%` |

What this tells us:

- stock `vLLM` already gets a very large win when the prefix is truly stable and primed
- prompt reuse alone can collapse `TTFT` from `37.7s` to `1.9s` at `22k` context and concurrency `4`
- when the whole prompt is effectively unique, stock prefix caching contributes almost nothing

This is the split we wanted to expose:

- prefix reuse is real and worth enabling aggressively
- but it only helps when the workload actually has reusable prefixes
- the warm-tier story should focus on the hard case that remains after stock reuse wins are exhausted

## How To Compare Results

First compare stock `vLLM` modes against each other:

1. `unique` versus `system_prompt_reuse`
2. `system_prompt_reuse` versus `aggressive_prefix_reuse`
3. short context versus long context
4. low concurrency versus high concurrency

Then compare modified `vLLM` against the best stock reuse case:

1. run the same matrix after DRAM warm-tier changes
2. keep the same reuse-heavy traffic modes
3. ask whether warm-tier changes still reduce `TTFT` and `P95` when stock prefix caching is already helping

If the modified system still wins under `aggressive_prefix_reuse`, that is strong evidence that miss-path recovery matters beyond stock prefix caching.

## Recommended First Matrix

Use:

- model: `google/gemma-4-31B-it`
- context targets: `8192,22000`
- concurrency: `1,4`
- traffic modes: `unique,system_prompt_reuse,aggressive_prefix_reuse`
- requests per config: `4`

This matches the stock Gemma baseline closely enough to isolate the reuse variable without changing the whole experiment design.

## Reproducible Command

From the repo root on the Prime pod:

```bash
./scripts/run_gemma4_prefix_reuse_benchmark.sh
```

If `vLLM` is already running:

```bash
START_SERVER=0 ./scripts/run_gemma4_prefix_reuse_benchmark.sh
```
