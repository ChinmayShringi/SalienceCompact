# Approach

## Summary

Our project optimizes inference-time compute from both ends of the stack:

1. the memory hierarchy used to serve large open-weight models, especially under KV cache pressure
2. the agent runtime that turns model tokens into useful end-to-end work

The core idea is that model quality is no longer the only bottleneck. Strong open-weight models already exist for coding, reasoning, and tool use. The next gains come from reducing the cost of memory movement and reducing the orchestration overhead of long-running agents.

We therefore focus on two complementary goals:

- reduce the latency cost of KV cache misses by roughly an order of magnitude
- improve agent productivity, measured as more tasks solved per second, per dollar, and per GPU-hour

![Approach overview](../assets/approach-overview.svg)

## Problem Statement

As models get larger and contexts get longer, inference performance becomes dominated by memory behavior rather than pure math throughput.

In particular:

- hot KV cache state cannot always remain in the fastest memory tier
- long-context and multi-tenant workloads create frequent KV cache evictions and reloads
- larger open-weight models often become bandwidth-bound before they become compute-bound
- agent systems add extra overhead from scheduling, tool calls, retries, context growth, and redundant work

This creates two system bottlenecks:

1. `memory bottleneck`
   The latency and bandwidth cost of moving KV state across memory tiers.
2. `agent bottleneck`
   The wall-clock and cost overhead of coordinating multi-step, tool-using workflows.

Our thesis is that both bottlenecks should be optimized together.

## System Thesis

We treat inference as a hierarchical systems problem rather than a single-device problem.

The serving stack should behave like a memory pyramid:

- `SRAM`: on-chip working state and the hottest active data
- `HBM`: high-throughput model execution and active KV working set
- `DRAM`: larger warm tier for KV state and request context spillover
- `RDMA-attached flash`: cold tier for larger models, very long contexts, and overflow KV state

The goal is not to eliminate misses entirely. The goal is to make misses much cheaper and more predictable.

At the same time, we treat the agent runtime as a throughput optimization problem:

- reduce repeated context construction
- reduce redundant tool calls
- increase parallelism where task structure allows it
- reuse cached state across turns and subtasks
- schedule work to minimize idle compute and memory churn

## Proposed Architecture

```mermaid
flowchart LR
    A["Agent Runtime"] --> B["Model Router"]
    B --> C["Serving Layer"]
    C --> D["SRAM / HBM"]
    C --> E["DRAM Warm Tier"]
    C --> F["RDMA-Attached Flash Cold Tier"]
    A --> G["Tool Execution"]
    A --> H["Context / Artifact Cache"]
```

### Memory Hierarchy

We propose a serving architecture with explicit memory tiers:

1. `hot tier`
   Active decode state remains in `SRAM` and `HBM`.
2. `warm tier`
   Recently used or likely-to-be-reused KV segments are staged in `DRAM`.
3. `cold tier`
   Large overflow state is stored in `RDMA-attached flash`, with prefetch and asynchronous fetch paths.

Key design principles:

- keep the hottest decode path entirely on the fast path
- treat `DRAM` as the first spill tier for most KV misses
- use `RDMA-attached flash` for capacity scaling, not as the default fetch path
- prefetch likely-needed KV segments before they block decode
- batch and coalesce transfers to reduce small random fetch overhead
- prioritize predictable latency at `P95` and `P99`, not just average throughput

### KV Cache Strategy

We expect the biggest systems gain to come from better handling of KV cache pressure.

The baseline system typically suffers when:

- context lengths increase
- concurrency increases
- multiple long-running agents compete for memory
- decode repeatedly touches KV segments that no longer fit in the hot tier

Our KV strategy should include:

- request-aware placement of KV segments
- recency- and reuse-aware eviction
- asynchronous promotion from `DRAM` and `RDMA-attached flash`
- prefetch triggered by decode progress and attention-window predictions
- optional compression or lower-precision storage for colder KV tiers
- shared-prefix reuse when many requests share prompt structure

Success means a KV miss does not become a catastrophic stall.

### Agent Runtime Strategy

The second half of the project is the agent stack.

Even with a fast model server, agent systems can waste substantial time in:

- prompt reconstruction
- tool invocation overhead
- sequential subtask execution
- duplicated retrieval
- repeated reasoning over unchanged context
- poor routing between easy and hard requests

We want a runtime similar in spirit to a high-performance agent orchestrator:

- route easy requests to cheaper or smaller models when possible
- reserve high-end model capacity for the steps that need it
- cache intermediate artifacts such as plans, summaries, retrieved context, and tool outputs
- parallelize independent subtasks
- checkpoint long-running tasks so they can resume without rebuilding full context
- isolate high-context work from short interactive requests where possible

This gives us a second axis of optimization beyond raw token latency.

## Why Open-Weight Models

We want to show the optimization on open-weight models because that makes the project:

- reproducible
- measurable end to end
- credible as a systems contribution rather than a vendor-specific integration
- portable across coding, reasoning, and agent workloads

Open-weight models also let us inspect and instrument the serving stack directly, including:

- KV placement behavior
- context length scaling
- batch scheduling
- prefill versus decode split
- miss and prefetch timing

## Why This Problem Is Big Enough To Matter

KV cache pressure is no longer a niche optimization concern. It is becoming a central bottleneck for long-context, multi-turn, and agentic inference workloads.

The strongest signal is that open serving systems are already evolving from simple GPU-resident KV storage toward explicit KV movement and tiered storage:

- `vLLM` supports CPU KV offloading
- `vLLM` supports disaggregated prefill and decode
- `vLLM` supports cross-instance KV transfer through connector-based designs
- `vLLM` now exposes a multi-tier offloading model with a CPU primary tier and configurable secondary tiers
- the broader ecosystem has produced systems such as `LMCache`, `Mooncake`, `DistServe`, `FlowKV`, and `KVDirect`, all of which treat KV movement as a first-class systems problem

That trend tells us two things:

1. GPU-only KV residency is not enough for many practical workloads.
2. There is still active headroom in how KV is placed, moved, restored, and shared.

This is especially relevant for our target workloads:

- long contexts
- multi-agent sessions
- repeated reuse of large prompts or artifacts
- concurrent active requests competing for memory

In these regimes, the system cannot rely only on keeping everything in the hottest memory tier.

## Bitter Lesson Implications

Richard Sutton's "Bitter Lesson" argues that the largest long-run gains in AI tend to come from general methods that scale with computation, rather than from hand-crafted, domain-specific structure.

That is directly relevant to this project.

For this hackathon, the most important implication is:

- build infrastructure that gets better as model size, context length, and cluster scale increase

That means we should favor:

- general KV tiering mechanisms over benchmark-specific tricks
- scalable serving primitives over narrowly tuned agent heuristics
- better data movement, cache reuse, and scheduling over manually designed task logic
- systems improvements that help many open-weight models, not just one workflow

The lesson is not that architecture and engineering do not matter. The lesson is that they matter most when they enable more effective use of computation.

In our case, that means:

- making longer contexts practical
- making larger working sets affordable
- making more concurrent requests manageable
- making strong open-weight models easier to deploy at useful scale

This perspective also helps constrain scope.

More aligned with the Bitter Lesson:

- hierarchical KV cache management
- better miss-path recovery
- better prefill/decode separation
- generic observability and scheduling improvements

Less aligned with the Bitter Lesson:

- benchmark-specific hacks
- one-off prompt logic for a single task
- model-specific tricks that do not generalize
- complex manual rules that will likely be outgrown by better models and more compute

So the practical takeaway is:

- use the hackathon to build a general serving improvement, not a narrowly tuned demo trick

## Where vLLM Still Has Headroom

`vLLM` is already a strong baseline, but it does not mean the problem is solved.

There are several signs that meaningful systems work remains:

- disaggregated prefilling in `vLLM` is still marked experimental
- `vLLM` explicitly notes that disaggregated prefill helps isolate `TTFT` and `ITL`, but does not by itself improve throughput
- KV offloading exists, but the current tiered design treats CPU as the primary gateway between GPU and secondary tiers
- some newer KV-sharing and fast-prefill hooks are still work in progress
- the compatibility matrix for NIXL-backed transfer shows real capability growth, but also makes clear that the space is still evolving

That makes `vLLM` a very good implementation target:

- mature enough to benchmark credibly
- open enough to modify directly
- incomplete enough that a focused optimization can still matter

Our thesis is that the next useful improvement is not only:

- avoid misses
- maximize prefix reuse
- route toward existing cache state

It is also:

- make misses less catastrophic
- make overflow recovery cheaper
- make tier transitions more predictable
- reduce the scheduler disruption caused by KV pressure

This leads to a more precise project framing.

We are not trying to replace everything `vLLM` already does well. We are trying to improve the part that becomes dominant when:

- context grows
- concurrency rises
- sessions persist longer
- cache locality becomes less predictable

That is the point where a stronger `HBM -> DRAM -> colder-tier` hierarchy, plus better promotion, prefetch, and restore behavior, can materially improve real workloads.

## Three-Way Prefix Comparison

To keep the story honest, we explicitly separate:

- what stock `vLLM` already gets from prefix caching
- what stronger prompt discipline adds
- what remains for warm-tier KV work to improve

The cleanest comparison from our current Gemma benchmark is the hardest long-context case: `22000` tokens at concurrency `4`.

| Mode | Prompt structure | TTFT p95 | Latency p95 | Avg tok/s | Prefix hit rate |
| --- | --- | ---: | ---: | ---: | ---: |
| `stock` | low-reuse `unique` traffic | `37.71s` | `44.89s` | `11.28` | `0.0%` |
| `system_prompt_reuse` | stable system prompt, unique user suffix | `1.91s` | `10.01s` | `26.41` | `90.0%` |
| `aggressive_prefix_reuse` | stable system prompt plus large shared user prefix | `0.18s` | `6.30s` | `33.40` | `99.99%` |

Interpretation:

- stock `vLLM` already delivers a huge win when the prompt prefix is stable and primed
- `aggressive_prefix_reuse` is additive on top of `system_prompt_reuse`, because it reuses both the system prompt and a large shared user-side prefix
- this means the core warm-tier claim should not be “we found prefix caching”
- the real target is the low-reuse or partially reused long-context case, where misses still hurt badly after stock reuse gains are exhausted

## Implementation Target: vLLM

Given hackathon time limits, we will target `vLLM` as the primary implementation platform.

This is the most practical choice because `vLLM` already provides several of the primitives we need:

- paged KV cache management
- prefix caching
- continuous batching
- CPU KV offloading
- disaggregated prefill and decode
- KV transfer between vLLM instances
- production-stack integrations for remote or shared KV cache

That means we do not need to invent distributed KV handling from zero. Instead, we can treat `vLLM` as the baseline serving substrate and focus our effort on the parts that are most differentiated:

- tiered KV placement policy
- lower-latency KV recovery on misses
- promotion and eviction strategy across memory tiers
- better behavior under long-context, multi-tenant pressure

## What We Intend To Change Inside vLLM

Our plan is to work inside the existing `vLLM` serving model rather than wrapping it externally.

Concretely, we want to explore changes around:

- KV block placement and spill decisions
- miss-path handling between hot and warm tiers
- `DRAM` as a first-class warm KV tier
- a colder remote or flash-like capacity tier
- asynchronous prefetch and promotion
- instrumentation for miss penalties and tier hit rates

This gives us a cleaner experimental story:

- `Baseline A`: stock `vLLM`
- `System B`: modified `vLLM` with hierarchical KV handling and improved miss-path behavior

The resulting comparison is easy to explain and easy to reproduce.

## vLLM KV Cache Internals

To work effectively inside `vLLM`, we should ground ourselves in the existing KV cache architecture and tooling before changing anything.

### Core Concepts To Study

1. `PagedAttention`
   This is the conceptual foundation for how `vLLM` organizes KV cache memory. The central idea is to split KV state into blocks so the cache can live in non-contiguous memory without fragmentation.

2. `Prefix caching`
   This is the main built-in KV reuse mechanism. When a new request shares an exact prompt prefix with a previous request, `vLLM` can reuse previously computed KV blocks instead of recomputing them.

3. `Preemption under KV pressure`
   When KV space runs out, `vLLM` can preempt requests and later recompute them. This is one of the most important baseline behaviors for us, because our project is partly about reducing the cost of those pressure events.

4. `CPU KV offloading`
   `vLLM` already supports offloading KV cache to CPU memory. This is the closest existing primitive to our proposed warm-tier story and is the most relevant place to study current spill behavior.

5. `Disaggregated prefill/decode`
   `vLLM` can split prefill and decode across separate instances and transfer KV between them. This matters because it shows how `vLLM` already thinks about non-local KV movement.

6. `Remote/shared KV cache via LMCache`
   The `LMCache` integration demonstrates how `vLLM` can offload or share KV state across processes and instances, which is directly relevant to our colder-tier design.

7. `NixlConnector`
   This is the high-performance KV transfer path used for disaggregated prefilling. It is important if we want to understand or extend cross-process KV movement.

### Reading Guide

The most useful official references are:

- `Paged Attention`
  High-level explanation of paged KV cache structure and the attention kernel assumptions.
- `Automatic Prefix Caching`
  Explains how KV blocks are cached and reused across shared prefixes.
- `Optimization and Tuning`
  Especially the `Preemption` section, which explains how `vLLM` behaves when KV memory is insufficient.
- `vllm.config.cache`
  The cache configuration reference, including `kv_offloading_size` and `kv_offloading_backend`.
- `KV Cache Offloading`
  Production-stack guide for CPU and disk-backed KV offloading through `LMCache`.
- `LMCache Examples`
  Practical examples for CPU offload, disaggregated prefill, and KV cache sharing.
- `NixlConnector Usage Guide`
  The transfer connector for cross-process KV movement.
- `NixlConnector Compatibility Matrix`
  Important constraints around model architecture, tensor parallelism, KV layout, and quantized KV cache.

### What Matters Most For Our Project

For our use case, the highest-priority parts of the `vLLM` code and docs are:

- how KV blocks are allocated and reclaimed
- when requests are preempted and recomputed
- how CPU offloading is triggered
- how remote KV sharing is integrated through `LMCache`
- how asynchronous KV transfer works between prefill and decode

That should give us the right baseline before we introduce a stronger `HBM -> DRAM -> colder-tier` hierarchy.

## Model Selection Strategy

We should benchmark a small number of representative open-weight models rather than too many models.

A good evaluation set has three roles:

1. `fast iteration model`
   A smaller model that lets us debug the serving and agent stack quickly.
2. `strong practical model`
   A high-quality open-weight model that is actually competitive on coding and agent tasks.
3. `stress-test model`
   A larger model that magnifies KV pressure and exposes the value of the hierarchy.

Examples of model classes we can evaluate:

- a practical dense long-context model such as `Gemma 4 31B` as the primary candidate
- a `70B`-class dense model such as `Qwen2.5-72B-Instruct` as a higher-pressure validation target
- a strong MoE coding or reasoning model such as `Qwen3-235B-A22B`
- a larger open model that stresses memory capacity and long-context behavior

The exact model list can change based on hardware availability, but the evaluation shape should stay the same.

## Evaluation Plan

We want to measure both systems performance and useful task performance.

That means every result should answer two questions:

1. did the system get faster or cheaper?
2. did the user-visible work improve?

### A/B Setup

We compare:

- `Baseline A`
  Standard serving with GPU-resident KV where possible and a naive overflow path.
- `System B`
  Our optimized hierarchy with explicit `HBM -> DRAM -> RDMA-attached flash` behavior and improved agent orchestration.

Both systems should use:

- the same model
- the same prompts
- the same decoding settings
- the same concurrency profile
- the same evaluation tasks

This keeps the comparison attributable to systems changes rather than model changes.

### Memory-System Metrics

These metrics quantify the low-level serving improvement:

- `TTFT` (time to first token)
- `ITL` (inter-token latency)
- `tokens/sec`
- `P50`, `P95`, and `P99` end-to-end latency
- `prefill latency`
- `decode latency`
- `KV cache hit rate`
- `KV cache miss rate`
- `KV miss penalty`
- `DRAM hit rate`
- `RDMA-attached flash fetch latency`
- `effective memory bandwidth`
- `GPU utilization`
- `throughput under concurrency`
- `cost per 1M tokens`

The most important headline metric for the memory hierarchy is:

`KV miss penalty reduction`

This is the clearest way to support the claim that the hierarchy reduces the cost of KV misses by about an order of magnitude.

### Agent Metrics

These metrics quantify useful work:

- `task success rate`
- `wall-clock time to solve task`
- `cost per solved task`
- `tokens per solved task`
- `tool calls per successful task`
- `retry rate`
- `timeout rate`
- `scheduler overhead`
- `context reuse rate`
- `tasks solved per dollar`
- `tasks solved per GPU-hour`

The most important headline metrics for the agent layer are:

- `tasks solved per dollar`
- `tasks solved per GPU-hour`
- `median time to successful completion`

## Benchmarks

We should combine public benchmarks with internal workload tests.

### Public Model And Agent Benchmarks

- `SWE-bench Verified`
  Real-world repository issue resolution.
- `SWE-bench Pro`
  Harder long-horizon software engineering tasks.
- `Aider polyglot`
  Strong edit-and-repair benchmark across multiple languages.
- `LiveCodeBench`
  Contamination-resistant coding evaluation.
- `BFCL`
  Tool-use and function-calling quality for agents.

These benchmarks let us show that the optimized stack helps on recognizable public tasks.

### Internal Systems Benchmarks

We should also build focused workloads that public leaderboards do not capture directly:

- synthetic long-context decode tests
- varying context sizes such as `8k`, `32k`, `128k`, `512k`, and `1M`
- multi-tenant concurrency tests
- shared-prefix request mixes
- adversarial KV miss workloads
- long-running agent sessions with repeated context growth

These tests let us isolate where the system wins.

## Experimental Matrix

To make the results convincing, we should vary four dimensions:

1. `model size`
   Small, medium, and large open-weight models.
2. `context length`
   Short, medium, long, and extreme context windows.
3. `concurrency`
   Single request through many simultaneous requests.
4. `workload type`
   Pure generation, coding tasks, and agent workflows.

An example matrix:

| Dimension | Values |
| --- | --- |
| Model | `32B`, `235B-A22B`, larger stress-test model |
| Context | `8k`, `32k`, `128k`, `512k`, `1M` |
| Concurrency | `1`, `8`, `32`, `128` |
| Workload | synthetic decode, coding benchmark, tool-using agent |

## What We Want To Show

If the project works, the final story should be simple:

- larger working sets fit practically because overflow is handled better
- long-context requests degrade more gracefully
- concurrency hurts less because misses are cheaper
- agent tasks finish faster and at lower cost
- strong open-weight models become more usable in production settings

In other words, we are not only making inference faster in isolation. We are improving useful task throughput.

## Deliverables

A strong final demo should include:

- a diagram of the memory hierarchy
- a description of the serving architecture
- one or more open-weight models running on the stack
- before-and-after latency plots
- before-and-after cost plots
- benchmark results on at least one public coding or agent benchmark
- an end-to-end demo showing faster task completion

## Example Headline Results

The most compelling results would look like:

- `10x lower KV miss penalty`
- `2x to 4x better long-context throughput`
- `lower P95 latency under multi-tenant concurrency`
- `higher tasks solved per dollar`
- `higher tasks solved per GPU-hour`
- `same or better benchmark quality at lower serving cost`

Even if the exact numbers differ, this is the target shape of the outcome.

## Risks And Tradeoffs

There are several ways the system can fail or underperform:

- the cold-tier fetch path may improve average throughput but hurt tail latency
- prefetch may be wrong often enough to waste bandwidth
- compression may reduce quality or add too much decode overhead
- agent orchestration may add complexity without enough task-level benefit
- public benchmark variance may make small improvements hard to trust

Because of that, we should always report:

- both average and tail metrics
- both systems and task-level metrics
- both synthetic and realistic workloads

## Proposed Success Criteria

We should define success before implementation:

### Minimum success

- measurable reduction in KV miss penalty
- measurable improvement in long-context or high-concurrency serving
- at least one clear end-to-end agent improvement

### Strong success

- near order-of-magnitude KV miss improvement on a representative overflow path
- clear task-level improvement on coding or tool-use benchmarks
- improved `tasks solved per dollar` and `tasks solved per GPU-hour`

### Exceptional success

- the system enables a model or context regime that was previously impractical
- the optimized stack improves both latency and task economics enough to change deployment decisions

## Conclusion

Our approach treats inference-time compute as a full-stack optimization problem.

At the lower level, we build a hierarchical memory system that makes KV cache misses dramatically cheaper by using `DRAM` as the warm tier and `RDMA-attached flash` as the cold capacity tier.

At the upper level, we build an agent runtime that turns those systems gains into user-visible gains by reducing orchestration waste and increasing useful task throughput.

The final proof is not only a better latency number. The final proof is that strong open-weight models can complete more useful work, faster and more cheaply, on the optimized stack.
