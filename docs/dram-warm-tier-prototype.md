# DRAM Warm-Tier KV Prototype

This is the first concrete implementation step toward DRAM-backed KV recovery for GPU cache misses.

Because this repo does not yet contain a vendored `vLLM` fork, the initial work lands as a prototype plus simulator:

- [prototype/dram_kv.py](/Users/nitin/Documents/etch-inference-hktn/prototype/dram_kv.py)
- [scripts/simulate_dram_warm_tier.py](/Users/nitin/Documents/etch-inference-hktn/scripts/simulate_dram_warm_tier.py)

The goal is to make the warm-tier policy explicit before we wire it into `vLLM`.

## What The Prototype Does

The prototype models three things:

1. a GPU-resident KV tier with finite capacity
2. a DRAM-backed warm tier that stores spilled KV blocks
3. a miss path that prefers DRAM restore over full recomputation

It includes:

- `DramWarmTierStore`
- `GpuKvCacheSimulator`
- reuse-aware `retention_score` logic for spill and eviction
- synthetic traces for:
  - `unique`
  - `system_prompt_reuse`
  - `aggressive_prefix_reuse`

## Policy Assumptions

The current policy is intentionally simple:

- shared-prefix blocks are more valuable than unique tail blocks
- frequently accessed blocks are more valuable than cold blocks
- recent blocks are more valuable than old blocks
- on a GPU miss:
  - restore from `DRAM` if the block exists there
  - otherwise recompute

That gives us a clean starting point for the real system:

- prove that DRAM restores materially beat recompute-only behavior
- then improve placement, promotion, and prefetch policy

## How To Run

From the repo root:

```bash
python3 scripts/simulate_dram_warm_tier.py
```

Outputs:

- `prototype-results/dram-warm-tier-simulation.csv`
- `prototype-results/dram-warm-tier-simulation.json`

## Initial Simulation Result

Using the default synthetic `22k`-style workload mix with constrained GPU capacity, the first prototype run produced:

| Mode | Baseline latency (ms) | Warm-tier latency (ms) | Latency reduction | Baseline recomputes | Warm-tier recomputes | DRAM hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `unique` | `2897.6` | `2784.4` | `3.91%` | `360` | `344` | `12` |
| `system_prompt_reuse` | `3435.2` | `2869.2` | `16.48%` | `424` | `344` | `60` |
| `aggressive_prefix_reuse` | `3435.2` | `2873.6` | `16.35%` | `424` | `344` | `64` |

This is only a synthetic policy simulation, not a real `vLLM` serving result. But it already gives us two useful signals:

- a DRAM warm tier can reduce recomputes even before we add smarter prefetch or promotion
- the benefit is larger when the workload exhibits reuse, which is exactly why we need to separate stock prefix wins from miss-path recovery wins in the real benchmark

## How This Maps To vLLM

This prototype is meant to map onto the future `vLLM` patch in three places.

### 1. GPU Eviction Hook

When a KV block leaves GPU residency:

- serialize or reference the block/page
- register it in a DRAM warm-tier index
- store metadata needed for later restore

Conceptually this corresponds to:

- block spill logic
- KV offload bookkeeping
- page/block residency tracking

### 2. Miss Path Before Recompute

Before recomputing evicted KV:

- check whether the block exists in the DRAM warm tier
- if yes, restore it to GPU
- if no, fall back to recompute

This is the core idea we want to prove in the real serving path.

### 3. Metrics And Observability

The future `vLLM` patch should expose:

- warm-tier hit count
- warm-tier miss count
- bytes restored from DRAM
- restore latency
- recompute count avoided by DRAM restore

These should plug into the benchmark harness the same way prefix-cache metrics do now.

## Next Integration Step

Once we fork `vLLM` into the working environment, the next implementation task should be:

1. identify the exact KV block eviction and lookup hooks
2. map those hooks to a host-memory warm-tier index
3. add restore-before-recompute behavior
4. measure the change on the low-reuse `22k` Gemma benchmark

That is the path from this prototype to the actual hackathon system.
