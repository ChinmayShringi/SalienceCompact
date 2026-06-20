# Infrastructure Roadmap

## Goal

This roadmap prioritizes the infrastructure work needed to improve inference-time compute for large open-weight models running on `vLLM`.

The roadmap is organized around one main outcome:

- make strong open-weight models complete more useful work at lower latency and lower cost

In practice, that means improving both:

- the `KV cache miss path`
- the `agent/runtime overhead` around model serving

## Prioritization Principles

We should favor work that is:

- measurable within hackathon time
- implementable inside or adjacent to `vLLM`
- likely to improve both systems metrics and task metrics
- easy to explain in a before/after benchmark story

## Must-Have

These are the core items that define the project. If we only finish this section, we still have a strong demo.

### 1. Establish A Stock vLLM Baseline

We need a reproducible baseline before modifying anything.

Deliverables:

- stock `vLLM` deployment for one chosen open-weight model
- benchmark scripts for latency and throughput
- benchmark scripts for at least one coding or agent task workload
- captured baseline metrics for `TTFT`, `tokens/sec`, `P95 latency`, and `task success`

Why it matters:

- every claim depends on a credible before/after comparison

### 2. Instrument KV Cache Pressure And Miss Behavior

We need to measure where the system is losing time under KV pressure.

Deliverables:

- logging or metrics for KV occupancy
- logging or metrics for preemption and recomputation
- logging or metrics for spill and restore events
- measurement of `KV miss penalty`
- measurement of `P50`, `P95`, and `P99` latency under load

Why it matters:

- if we cannot see misses clearly, we cannot prove improvement clearly

### 3. Implement A Warm-Tier KV Strategy

This is the core infrastructure improvement.

Deliverables:

- use `DRAM` as an explicit warm tier for KV spill or recovery
- reduce the cost of recovering evicted or inactive KV state
- avoid immediate full recomputation when recoverable KV exists
- compare stock behavior versus modified behavior under long-context or concurrent load

Why it matters:

- this is the most direct path to lowering KV miss penalty

### 4. Improve The Miss Path

Once misses happen, the recovery path must be less disruptive.

Deliverables:

- asynchronous restore where possible
- block-level or chunk-level restore instead of coarse restore
- reduced scheduler stalls during KV recovery
- benchmark showing lower miss penalty than stock `vLLM`

Why it matters:

- this is the cleanest systems contribution in the repo

### 5. Run Lightweight Public Benchmarks

We need at least one recognizable external benchmark.

Deliverables:

- `Aider polyglot` on a small or medium subset
- optionally `LiveCodeBench` code generation
- before/after benchmark results using the same model and settings

Why it matters:

- public benchmarks make the work legible beyond the room

## Nice-To-Have

These items make the story stronger, but the project can still succeed without all of them.

### 6. Add Smarter KV Placement And Eviction

Once the warm tier exists, placement policy becomes important.

Deliverables:

- reuse-aware eviction
- recency-aware eviction
- request-aware pinning for likely-reused KV
- separate handling for long-lived agent sessions versus one-shot requests

Why it matters:

- good policy can amplify the value of the warm tier

### 7. Add Prefetch And Promotion Heuristics

Reactive recovery is good; predictive recovery is better.

Deliverables:

- prefetch likely-needed KV blocks before decode stalls
- promote hot KV back into faster tiers
- measure how often prefetch helps versus wastes bandwidth

Why it matters:

- this can improve tail latency even when average latency already looks decent

### 8. Reduce Wasteful Agent-Side Work

Not all latency comes from attention kernels.

Deliverables:

- reuse tool schemas and large prompt prefixes
- cache summaries, plans, or retrieved context
- avoid repeated serialization or repeated context reconstruction
- measure `tasks solved per dollar` and `time to task completion`

Why it matters:

- it connects serving improvements to actual user-visible outcomes

### 9. Add Better Observability

The project will be much easier to debug and demo with a visible dashboard.

Deliverables:

- Grafana panels for latency, throughput, and preemption
- custom KV panels for occupancy, restores, and miss penalties
- benchmark dashboards for side-by-side stock versus modified `vLLM`

Why it matters:

- makes the improvements easy to explain during the demo

### 10. Validate On A Second Workload

A second workload improves confidence.

Deliverables:

- first workload: coding benchmark
- second workload: long-context synthetic workload or agent-like workload

Why it matters:

- shows the optimization is not overfit to a single benchmark

## Stretch

These are ambitious items that could be excellent differentiators if time permits, but they should not block the core project.

### 11. Add A Cold Remote Tier

This is the step beyond `DRAM`.

Deliverables:

- remote or flash-like colder KV tier
- explicit benchmark for warm-tier versus cold-tier restore cost
- support for larger contexts or larger working sets than stock `vLLM`

Why it matters:

- this is the closest implementation to the full `HBM -> DRAM -> RDMA-attached flash` thesis

### 12. RDMA-Aware KV Movement

This is one of the most interesting systems directions, but also one of the hardest to finish well.

Deliverables:

- batched KV transfer
- fewer-copy or zero-copy staging where possible
- topology-aware transfer behavior
- overlap of transfer and compute

Why it matters:

- if it works, it becomes a strong research and systems story

### 13. Smarter Preemption Policy Inside vLLM

Stock preemption is robust, but not necessarily optimal.

Deliverables:

- preemption based on estimated recompute cost
- preemption based on task value or expected reuse
- protection for long-running high-value sessions

Why it matters:

- could produce meaningful tail-latency and task-level wins

### 14. KV Compression Or Lower-Precision Colder Tiers

This can multiply effective capacity, but adds complexity.

Deliverables:

- lower-precision storage for colder KV tiers
- restore-path validation
- quality checks against degradation

Why it matters:

- increases effective capacity without proportional hardware increase

### 15. Multi-Node Or Cross-Instance KV Sharing

This is the broader distributed extension.

Deliverables:

- shared KV across instances
- compatibility with `vLLM` disaggregated prefill/decode flows
- benchmark on multi-instance traffic patterns

Why it matters:

- makes the work relevant to real multi-tenant serving systems

## Recommended Execution Order

If we have limited time, the order should be:

1. baseline stock `vLLM`
2. KV pressure instrumentation
3. warm-tier `DRAM` strategy
4. miss-path optimization
5. lightweight benchmark validation
6. better placement and prefetch
7. agent-side waste reduction
8. colder remote tier or RDMA work

## Definition Of Success

### Minimum Success

- stock versus modified `vLLM` benchmark exists
- measurable reduction in `KV miss penalty`
- measurable improvement in `P95 latency` or throughput
- at least one benchmark or workload showing user-visible benefit

### Strong Success

- clear warm-tier behavior with lower recomputation cost
- better `tasks solved per dollar`
- benchmark evidence on a public coding workload

### Exceptional Success

- a real cold tier beyond CPU memory
- meaningful long-context or multi-tenant gains that stock `vLLM` does not match
- a credible path toward `RDMA-attached flash` or distributed KV recovery
