# vLLM Optimization Focus

## Goal

This note is a stack-ranked guide for where we should spend our `vLLM` optimization effort during the hackathon.

We rank each area along two dimensions:

- `implementation effort`
- `potential impact`

Scores use a simple `1-5` scale:

- `effort 1` = very easy
- `effort 5` = very hard
- `impact 1` = low upside
- `impact 5` = very high upside

The `potential impact` scores are based on a mix of:

- measured public results from `vLLM`, `LMCache`, `DistServe`, and `FlowKV`
- how directly the idea maps to our target workloads
- how much new differentiation we can plausibly add beyond stock `vLLM`

## Recommended Focus

If we want the best balance of feasibility and upside, the recommended order is:

1. `standardize on Gemma 4 31B`
2. `warm-tier DRAM KV offload policy and restore behavior`
3. `prefix/system-prompt reuse plus selective offload`
4. `KV-aware scheduling under memory pressure`
5. `FP8 KV cache as a baseline control`
6. `disaggregated prefill/decode and KV transfer` as a stretch

## Stack-Ranked Opportunities

| Rank | Area | Effort | Impact | Why |
| --- | --- | --- | --- | --- |
| 1 | `DRAM warm tier and miss-path recovery` | `3` | `5` | Best fit to our thesis. `vLLM` already supports CPU KV offloading and multi-tier offloading, so we can work on policy and restore behavior instead of building from zero. |
| 2 | `Prefix/system-prompt reuse` | `2` | `4` | Very practical for agent workloads. Prefix reuse is already built into `vLLM`, and `LMCache` reports `3-10x` delay savings in reuse-heavy workloads. |
| 3 | `KV-aware scheduler / bin-packing` | `3` | `4` | `vLLM` exposes chunked-prefill and priority controls, but there is still room for more KV-aware admission and packing logic under pressure. |
| 4 | `FP8 KV cache` | `1` | `3` | Great baseline lever. It roughly doubles KV capacity and can improve throughput, but by itself it is less differentiated as a hackathon contribution. |
| 5 | `Disaggregated prefill/decode` | `4` | `5` | Very high upside, but more moving parts. DistServe and FlowKV show large measured wins, which makes this attractive if we have time for a stretch goal. |
| 6 | `Host NVMe / FS secondary tier` | `4` | `3` | Useful for demonstrating a colder tier, but the current `vLLM` design stages secondary-tier traffic through CPU, which adds complexity and limits near-term impact. |
| 7 | `MoE expert load balancing` | `3` | `4` for MoE, `1` for dense | Especially relevant for `Kimi`, `MiniMax`, and `Qwen3-A3B/A22B` style models. Strong idea if we decide to optimize explicitly for MoE serving. |

## Why These Rankings

### 1. DRAM Warm Tier And Miss-Path Recovery

This should be the primary focus.

Why:

- `vLLM` already has native CPU KV offloading
- `vLLM` now has a tiered offloading spec with a CPU primary tier and optional secondary tiers
- our thesis is specifically about making misses less catastrophic

This gives us a strong before/after story:

- `Baseline A`: stock `vLLM`
- `System B`: modified `vLLM` with better warm-tier placement, restore, and promotion

What to change:

- when blocks are spilled
- which blocks are preferred for DRAM residency
- whether restore is asynchronous or blocking
- whether recovery happens at block granularity or too coarsely
- how aggressively the system promotes hot blocks back into faster tiers

Why the impact score is high:

- this goes directly after the bottleneck we care about most
- it should improve `KV miss penalty`, `P95 latency`, and behavior under concurrency

### 2. Prefix Reuse And Shared System Prompt Reuse

This is the best low-effort complement to warm-tier work.

Why:

- `vLLM` already has automatic prefix caching
- `LMCache` reports `3-10x` delay savings in multi-round QA and RAG by reusing cached text
- `vLLM` also has experimental `max_offload_tokens`, which is useful for offloading only the shared beginning of a request

This is especially relevant for:

- system prompts
- shared tool schemas
- repeated retrieval headers
- agent frameworks with large stable prompt prefixes

What to change:

- keep system prompts token-identical
- selectively offload only the reusable prefix
- bias offloading and retention toward the shared prefix rather than tail tokens

Why the impact score is not `5`:

- the gains depend heavily on workload reuse
- it is strongest for agents and chat systems, weaker for one-shot generation

### 3. KV-Aware Scheduler And Bin-Packing

This is a strong medium-effort systems target.

Why:

- `vLLM` gives us chunked-prefill controls and a scheduler, but not a clearly documented general KV-aware packer
- `vLLM` docs explicitly say KV pressure leads to preemption and recomputation
- DistServe and FlowKV both show that serving policy and scheduling can materially change the system outcome

What to change:

- admit requests based on predicted KV footprint
- favor requests with likely prefix reuse
- separate long-prefill flows from short interactive decode flows more aggressively
- protect decode-heavy latency-sensitive traffic when memory pressure spikes

Why the impact score is high:

- it can reduce preemption and restore churn
- it can improve tail behavior even without new storage tiers

### 4. FP8 KV Cache

This should be treated as a baseline optimization and control variable.

Why:

- `vLLM` documents that FP8 KV cache significantly reduces KV memory footprint
- `vLLM` says the current FP8 KV cache primarily benefits throughput by allowing approximately double the amount of KV space

What to do:

- run the benchmark suite with and without FP8 KV cache
- use it as a comparison point against our warm-tier changes

Why it is not the main project:

- it is easy and useful, but not very novel
- it increases capacity, but it does not fundamentally improve the miss path

### 5. Disaggregated Prefill/Decode

This is the highest-upside stretch item.

Why:

- DistServe reports that disaggregation can serve `7.4x` more requests or support `12.6x` tighter SLOs while staying within latency requirements for more than `90%` of requests
- FlowKV reports a `96%` reduction in average KV transfer latency and `15.2%-48.9%` inference acceleration on LongBench by optimizing the transfer path and scheduler
- `vLLM` already has experimental disaggregated prefilling and multiple KV transfer connectors

Why the effort score is high:

- more machines or more roles to manage
- more coordination overhead
- harder debugging and benchmarking

When to do it:

- only after we have a clean single-instance or single-node story
- only if we want a stretch demo around distributed inference

### 6. Host NVMe Or Filesystem Secondary Tier

This is interesting, but not the first place to invest.

Why:

- `vLLM` supports a filesystem secondary tier in the new offloading stack
- that gives us a path to model a colder host-storage tier

Why the impact is moderate instead of high:

- `vLLM` documents that only the CPU primary tier has direct GPU access
- secondary tiers are staged through CPU, which means this path inherits more movement overhead

This still makes sense if:

- we want to demonstrate the full `HBM -> DRAM -> colder tier` story
- we specifically want to show capacity scaling for very long contexts

### 7. MoE Expert Load Balancing

This is especially relevant if the showcase model is a large MoE.

Why:

- `vLLM` provides Expert Parallel Load Balancing (`EPLB`)
- `vLLM` notes that in practice token distribution across experts can be highly skewed
- the default `EPLB` policy is adapted from `DeepSeek EPLB`

This is particularly suited to models like:

- `Kimi K2`
- `MiniMax M1/M2/M3`
- `Qwen3-30B-A3B`
- `Qwen3-235B-A22B`

Why the impact depends on model choice:

- for dense models, this does not matter much
- for large MoE workloads, uneven expert load can become a real serving bottleneck

## Model Standardization

### Primary Candidate: `Gemma 4 31B`

This should be the primary model candidate for the hackathon.

Why:

- it is an open dense model with up to `256K` context
- it is officially supported by `vLLM`
- it is simpler to operationalize than larger dense or frontier-scale MoE models
- it is still large enough to make KV pressure, long context, and offload behavior meaningful

This gives us several advantages:

- straightforward reproducibility
- a clean stock-versus-modified `vLLM` comparison
- a simpler bring-up path than larger dense or MoE models
- strong enough to be credible for coding, reasoning, and agent-style workloads

For the hackathon, this is the best balance of:

- model quality
- operational feasibility
- ability to stress the KV hierarchy without overcomplicating the setup

### Precision Recommendation: `FP8` If Stable On Target Hardware

We should still treat `FP8` as the preferred precision mode when the deployment path is stable.

Why:

- it improves memory efficiency
- it increases effective KV capacity
- it gives us a cleaner baseline for long-context serving

However, the primary standardization choice is the model itself. If `FP8` causes friction during bring-up, we should not let it delay the core systems work.

### Optional Secondary Validation Model: `Qwen2.5-72B-Instruct`

If we later want a larger dense model to validate that the same ideas hold under higher memory pressure, this is the strongest follow-on target.

Why:

- it is a strong `70B`-class dense open-weight model
- it is a much stronger KV-capacity stress test than Gemma 4 31B
- it lets us check whether the same result holds when memory pressure is more severe

This is useful for checking whether the same serving ideas also help:

- KV pressure
- long-context overflow behavior
- larger dense-model serving under tighter memory budgets

But it should remain optional rather than the primary baseline.

### Optional MoE Validation Model: `Qwen3-30B-A3B-Instruct-2507`

If we want a second-family validation for MoE-specific serving behavior, this remains the most practical MoE follow-on candidate.

Why:

- it is easier to run than frontier-scale MoE models
- it gives us a way to test whether the same optimizations help expert-routed workloads

### Why Not Standardize On A Frontier MoE First

The main contribution we want is in the serving stack, not in MoE-specific bring-up.

That means the primary baseline should be:

- easy to run consistently
- large enough to make KV effects real
- simple enough that measurement and debugging stay focused on infrastructure

### Why Not Lead With `Kimi` Or `MiniMax`

`Kimi K2` and `MiniMax` are compelling, but they are much less practical as the first validation target.

Examples:

- `Kimi K2` is a `1T`-parameter MoE with `32B` activated parameters
- `MiniMax-M1` is a `456B`-parameter hybrid-attention MoE with `45.9B` activated parameters

Those are excellent stretch targets, but they add too much operational risk if our main goal is to prove a serving optimization quickly and cleanly.

## Which Optimizations Are Best For MoE Models

Some ideas are especially well suited for MoE serving.

### Best MoE-Specific Fits

1. `Expert load balancing`
   This is the clearest MoE-specific systems issue. If expert traffic is skewed, some ranks become bottlenecks.

2. `KV-aware scheduling under skewed workloads`
   MoE requests can have more variable runtime and resource patterns, so scheduler quality matters more.

3. `Warm-tier KV plus long-context optimization`
   MoE models are often used for high-value, long-context, agentic tasks, where KV working sets grow quickly.

4. `Disaggregated prefill/decode`
   Large MoE models are particularly sensitive to resource interference between prefill and decode phases.

### Less MoE-Specific But Still Useful

- FP8 KV cache
- system prompt reuse
- selective prefix offload
- colder storage tiers

These help both dense and MoE models.

## Final Recommendation

For this hackathon, the most focused plan is:

1. standardize on `Gemma 4 31B`
2. prefer `FP8` when stable on the target deployment path
3. establish a stock `vLLM` baseline
4. improve `DRAM warm-tier spill and restore policy`
5. add `prefix/system-prompt reuse` and selective offload
6. if time permits, add `KV-aware scheduler logic`
7. only then consider `disaggregated prefill/decode` or `host NVMe`

That gives us the best chance of shipping a real result with a clean systems story.

## References

- [vLLM optimization and tuning](https://docs.vllm.ai/en/stable/configuration/optimization/)
- [vLLM automatic prefix caching](https://docs.vllm.ai/en/stable/design/prefix_caching/)
- [vLLM KV offloading usage guide](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/)
- [vLLM expert parallel deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)
- [LMCache overview](https://docs.lmcache.ai/)
- [DistServe paper](https://arxiv.org/abs/2401.09670)
- [FlowKV paper](https://arxiv.org/abs/2504.03775)
- [Gemma 4 31B IT model card](https://huggingface.co/google/gemma-4-31B-it)
- [Qwen2.5-72B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct)
- [Qwen3-30B-A3B-Instruct-2507 model card](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507)
- [Kimi K2 Instruct model card](https://huggingface.co/moonshotai/Kimi-K2-Instruct)
- [MiniMax-M1-80k model card](https://huggingface.co/MiniMaxAI/MiniMax-M1-80k)
