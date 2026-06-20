# vLLM Improvement Checklist

## Goal

Use this checklist to focus implementation effort on the highest-value improvements over stock `vLLM`.

Primary model candidate:

- `Gemma 4 31B`

Primary objective:

- improve `DRAM` warm-tier KV offload policy and miss-path recovery

## Phase 1: Establish The Baseline

- [ ] Run stock `vLLM` with the primary model candidate
- [ ] Record `TTFT`, `tokens/sec`, `P50`, `P95`, and `P99` latency
- [ ] Record preemption and recomputation behavior under load
- [ ] Record KV cache occupancy and pressure metrics
- [ ] Save the exact launch config and benchmark settings

## Phase 2: Add Baseline Controls

- [ ] Run stock `vLLM` with `FP8` KV cache if stable on target hardware
- [ ] Compare stock vs stock+`FP8`
- [ ] Decide whether `FP8` stays enabled for the main experiment

## Phase 3: Core Improvement Work

### DRAM Warm-Tier KV Policy

- [ ] Improve which KV blocks spill to host memory
- [ ] Improve which KV blocks are retained in the warm tier
- [ ] Add or tune block promotion back into faster tiers
- [ ] Measure whether the warm tier reduces recomputation

### Miss-Path Recovery

- [ ] Reduce blocking restore behavior
- [ ] Prefer finer-grained restore where possible
- [ ] Reduce scheduler disruption during KV restore
- [ ] Measure `KV miss penalty` before and after

## Phase 4: Low-Effort Complement

### Prefix And System-Prompt Reuse

- [ ] Keep system prompts token-identical across requests
- [ ] Reuse large shared prefixes whenever possible
- [ ] Bias offload and retention toward reusable prefix tokens
- [ ] Try selective offload for shared prefixes if useful
- [ ] Measure the effect on `TTFT` and cache hit rate

## Phase 5: Scheduler Improvement

- [ ] Add KV-aware request admission or packing logic
- [ ] Protect short decode-heavy requests from long-prefill interference
- [ ] Prefer requests with likely prefix reuse when useful
- [ ] Measure preemption reduction and tail-latency improvement

## Phase 6: Stretch Work

### Disaggregated Prefill/Decode

- [ ] Try disaggregated prefill/decode only after the single-node story is solid
- [ ] Measure whether the DRAM-tier work compounds with disaggregation
- [ ] Track KV transfer cost separately from model latency

### Host NVMe / Filesystem Cold Tier

- [ ] Test a colder storage tier only after DRAM-tier behavior works well
- [ ] Measure warm-tier vs cold-tier restore cost
- [ ] Check whether added capacity is worth the added latency

### MoE Follow-On Validation

- [ ] If time permits, validate on `Qwen2.5-72B-Instruct` as a larger dense model
- [ ] If time permits, validate on `Qwen3-30B-A3B-Instruct-2507` as an MoE model

## Required Comparisons

- [ ] `stock vLLM`
- [ ] `stock vLLM + FP8`
- [ ] `modified vLLM`

Optional:

- [ ] `modified vLLM + prefix/system-prompt reuse`
- [ ] `modified vLLM + scheduler changes`
- [ ] `modified vLLM + disaggregated prefill/decode`

## Metrics To Report

- [ ] `TTFT`
- [ ] `tokens/sec`
- [ ] `P50 / P95 / P99 latency`
- [ ] `KV miss penalty`
- [ ] preemption count
- [ ] recomputation count
- [ ] cache hit rate / prefix hit rate
- [ ] task success rate on at least one public or internal workload

## Do Not Lead With

- [ ] FP8 alone as the whole project
- [ ] host NVMe before DRAM warm-tier work
- [ ] distributed inference before single-node evidence
- [ ] MoE-specific tuning before the core serving result works

## Success Criteria

- [ ] clear improvement over stock `vLLM`
- [ ] measurable reduction in `KV miss penalty`
- [ ] measurable improvement in tail latency or throughput
- [ ] at least one benchmark or workload showing user-visible benefit
