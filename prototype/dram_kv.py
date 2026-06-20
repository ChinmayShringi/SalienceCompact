"""Prototype DRAM warm-tier KV storage and miss-path simulator.

This module is intentionally lightweight and stdlib-only. It gives us:

- a DRAM-backed warm-tier store abstraction
- reuse-aware spill and restore policy logic
- a small simulator to compare recompute-only behavior against DRAM restore

It does not patch vLLM directly. Instead, it lets us iterate on policy and
metrics in this repo before wiring the same ideas into a vLLM fork.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class KvBlockId:
    """Stable identifier for a KV block/page."""

    request_id: str
    layer_id: int
    block_index: int


@dataclass
class KvBlockRecord:
    """Metadata used for spill, eviction, and restore decisions."""

    block_id: KvBlockId
    byte_size: int
    token_count: int
    shared_prefix: bool = False
    access_count: int = 0
    reuse_count: int = 0
    last_access_step: int = 0
    gpu_resident: bool = False
    dram_resident: bool = False

    def touch(self, step: int) -> None:
        self.access_count += 1
        self.last_access_step = step


@dataclass
class SimulationStats:
    """Aggregate counters for one simulation run."""

    total_latency_ms: float = 0.0
    gpu_hits: int = 0
    dram_hits: int = 0
    recomputes: int = 0
    gpu_evictions: int = 0
    dram_evictions: int = 0
    dram_admissions: int = 0
    bytes_spilled_to_dram: int = 0
    bytes_restored_from_dram: int = 0
    requests_completed: int = 0

    def as_dict(self) -> dict[str, float | int]:
        return {
            "total_latency_ms": round(self.total_latency_ms, 3),
            "gpu_hits": self.gpu_hits,
            "dram_hits": self.dram_hits,
            "recomputes": self.recomputes,
            "gpu_evictions": self.gpu_evictions,
            "dram_evictions": self.dram_evictions,
            "dram_admissions": self.dram_admissions,
            "bytes_spilled_to_dram": self.bytes_spilled_to_dram,
            "bytes_restored_from_dram": self.bytes_restored_from_dram,
            "requests_completed": self.requests_completed,
        }


def retention_score(record: KvBlockRecord, step: int) -> float:
    """Higher score means the block is more worth keeping in a faster tier."""

    age = max(step - record.last_access_step, 0)
    shared_bonus = 20.0 if record.shared_prefix else 0.0
    reuse_bonus = float(record.reuse_count) * 4.0
    access_bonus = float(record.access_count) * 1.5
    age_penalty = float(age) * 0.35
    return shared_bonus + reuse_bonus + access_bonus - age_penalty


class DramWarmTierStore:
    """Capacity-bounded DRAM store for spilled KV blocks."""

    def __init__(self, capacity_bytes: int) -> None:
        self.capacity_bytes = capacity_bytes
        self.current_bytes = 0
        self.records: dict[KvBlockId, KvBlockRecord] = {}

    def contains(self, block_id: KvBlockId) -> bool:
        return block_id in self.records

    def get(self, block_id: KvBlockId, step: int) -> KvBlockRecord | None:
        record = self.records.get(block_id)
        if record is None:
            return None
        record.touch(step)
        return record

    def admit(self, record: KvBlockRecord, step: int, stats: SimulationStats) -> None:
        if record.byte_size > self.capacity_bytes:
            return
        self._ensure_capacity(record.byte_size, step, stats)
        stored = self.records.get(record.block_id)
        if stored is None:
            self.records[record.block_id] = record
            self.current_bytes += record.byte_size
            stats.dram_admissions += 1
            stats.bytes_spilled_to_dram += record.byte_size
        record.dram_resident = True
        record.touch(step)

    def _ensure_capacity(self, incoming_bytes: int, step: int, stats: SimulationStats) -> None:
        while self.current_bytes + incoming_bytes > self.capacity_bytes and self.records:
            victim = min(
                self.records.values(),
                key=lambda item: retention_score(item, step),
            )
            self.records.pop(victim.block_id)
            self.current_bytes -= victim.byte_size
            victim.dram_resident = False
            stats.dram_evictions += 1


class GpuKvCacheSimulator:
    """Simple simulator for GPU KV residency plus a DRAM warm tier."""

    def __init__(
        self,
        *,
        gpu_capacity_bytes: int,
        dram_capacity_bytes: int | None = None,
        recompute_ms_per_block: float = 8.0,
        dram_restore_ms_per_block: float = 1.2,
        gpu_hit_ms_per_block: float = 0.1,
    ) -> None:
        self.gpu_capacity_bytes = gpu_capacity_bytes
        self.gpu_current_bytes = 0
        self.gpu_records: dict[KvBlockId, KvBlockRecord] = {}
        self.warm_tier = (
            DramWarmTierStore(dram_capacity_bytes) if dram_capacity_bytes is not None else None
        )
        self.recompute_ms_per_block = recompute_ms_per_block
        self.dram_restore_ms_per_block = dram_restore_ms_per_block
        self.gpu_hit_ms_per_block = gpu_hit_ms_per_block
        self.stats = SimulationStats()

    def run_trace(self, trace: list[KvBlockRecord]) -> SimulationStats:
        for step, record in enumerate(trace):
            self.access(record, step)
        return self.stats

    def access(self, record: KvBlockRecord, step: int) -> None:
        if record.block_id in self.gpu_records:
            gpu_record = self.gpu_records[record.block_id]
            gpu_record.touch(step)
            self.stats.gpu_hits += 1
            self.stats.total_latency_ms += self.gpu_hit_ms_per_block
            return

        restored = False
        if self.warm_tier is not None:
            warm_record = self.warm_tier.get(record.block_id, step)
            if warm_record is not None:
                record = warm_record
                self.stats.dram_hits += 1
                self.stats.bytes_restored_from_dram += record.byte_size
                self.stats.total_latency_ms += self.dram_restore_ms_per_block
                restored = True

        if not restored:
            self.stats.recomputes += 1
            self.stats.total_latency_ms += self.recompute_ms_per_block

        self._ensure_gpu_capacity(record.byte_size, step)
        record.gpu_resident = True
        record.touch(step)
        self.gpu_records[record.block_id] = record
        self.gpu_current_bytes += record.byte_size

    def _ensure_gpu_capacity(self, incoming_bytes: int, step: int) -> None:
        while self.gpu_current_bytes + incoming_bytes > self.gpu_capacity_bytes and self.gpu_records:
            victim = min(
                self.gpu_records.values(),
                key=lambda item: retention_score(item, step),
            )
            self.gpu_records.pop(victim.block_id)
            self.gpu_current_bytes -= victim.byte_size
            victim.gpu_resident = False
            self.stats.gpu_evictions += 1
            if self.warm_tier is not None:
                self.warm_tier.admit(victim, step, self.stats)


@dataclass
class TraceRequest:
    """Synthetic request layout used to build benchmark-like access traces."""

    request_id: str
    system_prompt_blocks: int
    shared_user_blocks: int
    unique_tail_blocks: int
    revisit_rounds: int
    layer_count: int = 1
    block_bytes: int = 256 * 1024
    block_tokens: int = 256
    records: list[KvBlockRecord] = field(default_factory=list)


def make_request_records(request: TraceRequest) -> list[KvBlockRecord]:
    """Create block records for one synthetic request."""

    records: list[KvBlockRecord] = []
    block_index = 0
    for _ in range(request.system_prompt_blocks):
        records.append(
            KvBlockRecord(
                block_id=KvBlockId(request.request_id, 0, block_index),
                byte_size=request.block_bytes,
                token_count=request.block_tokens,
                shared_prefix=True,
                reuse_count=8,
            )
        )
        block_index += 1
    for _ in range(request.shared_user_blocks):
        records.append(
            KvBlockRecord(
                block_id=KvBlockId(request.request_id, 0, block_index),
                byte_size=request.block_bytes,
                token_count=request.block_tokens,
                shared_prefix=True,
                reuse_count=6,
            )
        )
        block_index += 1
    for _ in range(request.unique_tail_blocks):
        records.append(
            KvBlockRecord(
                block_id=KvBlockId(request.request_id, 0, block_index),
                byte_size=request.block_bytes,
                token_count=request.block_tokens,
                shared_prefix=False,
                reuse_count=2,
            )
        )
        block_index += 1
    request.records = records
    return records


def build_interleaved_trace(requests: list[TraceRequest]) -> list[KvBlockRecord]:
    """Build a synthetic prefill + revisit trace that stresses KV residency."""

    trace: list[KvBlockRecord] = []
    for request in requests:
        trace.extend(request.records)

    max_rounds = max(request.revisit_rounds for request in requests)
    for round_index in range(max_rounds):
        for request in requests:
            if round_index >= request.revisit_rounds:
                continue
            prefix_records = [item for item in request.records if item.shared_prefix]
            tail_records = [item for item in request.records if not item.shared_prefix]
            trace.extend(prefix_records[: min(len(prefix_records), 12)])
            trace.extend(tail_records[-min(len(tail_records), 4) :])
    return trace


def build_workload(mode: str) -> list[TraceRequest]:
    """Create benchmark-like request shapes for the three main traffic classes."""

    requests: list[TraceRequest] = []
    if mode == "unique":
        for index in range(4):
            request = TraceRequest(
                request_id=f"req-{index}",
                system_prompt_blocks=2,
                shared_user_blocks=0,
                unique_tail_blocks=84,
                revisit_rounds=8,
            )
            make_request_records(request)
            requests.append(request)
        return requests

    if mode == "system_prompt_reuse":
        for index in range(4):
            request = TraceRequest(
                request_id=f"req-{index}",
                system_prompt_blocks=72,
                shared_user_blocks=0,
                unique_tail_blocks=14,
                revisit_rounds=8,
            )
            make_request_records(request)
            requests.append(request)
        return requests

    if mode == "aggressive_prefix_reuse":
        for index in range(4):
            request = TraceRequest(
                request_id=f"req-{index}",
                system_prompt_blocks=60,
                shared_user_blocks=22,
                unique_tail_blocks=4,
                revisit_rounds=8,
            )
            make_request_records(request)
            requests.append(request)
        return requests

    raise ValueError(f"unsupported mode: {mode}")


def simulate_mode(
    *,
    mode: str,
    gpu_capacity_blocks: int = 96,
    dram_capacity_blocks: int = 512,
    block_bytes: int = 256 * 1024,
) -> dict[str, float | int | str]:
    """Run the same synthetic workload with and without a DRAM warm tier."""

    requests = build_workload(mode)
    trace = build_interleaved_trace(requests)
    gpu_capacity_bytes = gpu_capacity_blocks * block_bytes
    dram_capacity_bytes = dram_capacity_blocks * block_bytes

    baseline = GpuKvCacheSimulator(
        gpu_capacity_bytes=gpu_capacity_bytes,
        dram_capacity_bytes=None,
    )
    warm_tier = GpuKvCacheSimulator(
        gpu_capacity_bytes=gpu_capacity_bytes,
        dram_capacity_bytes=dram_capacity_bytes,
    )

    baseline_stats = baseline.run_trace(trace)
    warm_tier_stats = warm_tier.run_trace(trace)

    return {
        "mode": mode,
        "trace_blocks": len(trace),
        "baseline_latency_ms": round(baseline_stats.total_latency_ms, 3),
        "warm_tier_latency_ms": round(warm_tier_stats.total_latency_ms, 3),
        "latency_reduction_pct": round(
            100.0
            * (baseline_stats.total_latency_ms - warm_tier_stats.total_latency_ms)
            / baseline_stats.total_latency_ms,
            2,
        ),
        "baseline_recomputes": baseline_stats.recomputes,
        "warm_tier_recomputes": warm_tier_stats.recomputes,
        "warm_tier_dram_hits": warm_tier_stats.dram_hits,
        "warm_tier_gpu_evictions": warm_tier_stats.gpu_evictions,
        "warm_tier_dram_evictions": warm_tier_stats.dram_evictions,
        "warm_tier_bytes_restored": warm_tier_stats.bytes_restored_from_dram,
    }
