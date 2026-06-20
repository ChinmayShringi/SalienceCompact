#!/usr/bin/env python3
"""Benchmark stock and modified vLLM servers via the OpenAI-compatible API.

This harness is intentionally simple:
- generates long-context workloads with unique, shared-prefix, mixed, and reuse-heavy traffic
- measures TTFT, total latency, throughput, and output tokens
- optionally snapshots the Prometheus /metrics endpoint before and after each run
- writes per-request JSONL plus aggregate CSV/JSON summaries
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import pathlib
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any

import requests
from transformers import AutoTokenizer


PROM_METRIC_KEYWORDS = (
    "preempt",
    "recompute",
    "cache",
    "prefix",
    "kv",
    "offload",
)


@dataclass
class RequestResult:
    config_name: str
    traffic_mode: str
    target_context_tokens: int
    request_index: int
    latency_s: float
    ttft_s: float | None
    output_tokens: int
    output_text_chars: int
    success: bool
    error: str | None


@dataclass
class AggregateResult:
    config_name: str
    traffic_mode: str
    target_context_tokens: int
    concurrency: int
    requests: int
    successes: int
    failures: int
    latency_p50_s: float | None
    latency_p95_s: float | None
    latency_p99_s: float | None
    ttft_p50_s: float | None
    ttft_p95_s: float | None
    ttft_p99_s: float | None
    tokens_per_s_avg: float | None
    output_tokens_avg: float | None
    prefix_cache_queries: float | None
    prefix_cache_hits: float | None
    prefix_cache_hit_rate: float | None
    prompt_tokens_cached: float | None
    prompt_tokens_cache_hit: float | None
    prompt_tokens_external_kv: float | None
    prefill_kv_computed_tokens: float | None
    local_cache_token_ratio: float | None
    external_prefix_cache_queries: float | None
    external_prefix_cache_hits: float | None
    external_prefix_cache_hit_rate: float | None
    external_prefix_cache_miss_rate: float | None
    metrics_diff: dict[str, float]


def parse_csv_ints(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    position = (len(ordered) - 1) * pct
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def read_text_corpus() -> str:
    return (
        "Inference serving for long-context agents requires careful management of "
        "prefill, decode, cache residency, request scheduling, and memory movement. "
        "A stable benchmark should contain repeated long passages, structured text, "
        "and enough unique suffix content to make each request distinct while still "
        "allowing shared-prefix reuse where intended. "
    )


def build_exact_token_ids(tokenizer: Any, target_tokens: int, seed_text: str) -> list[int]:
    pieces: list[str] = []
    current_tokens = 0
    block = (seed_text.strip() + " ") * 16
    # Fill aggressively first.
    while current_tokens < target_tokens:
        pieces.append(block)
        current_tokens = len(tokenizer.encode("".join(pieces), add_special_tokens=False))
        if current_tokens > target_tokens * 2:
            break
    tokens = tokenizer.encode("".join(pieces), add_special_tokens=False)
    return tokens[:target_tokens]


def build_exact_token_text(tokenizer: Any, target_tokens: int, seed_text: str) -> str:
    return tokenizer.decode(
        build_exact_token_ids(tokenizer, target_tokens, seed_text),
        skip_special_tokens=True,
    )


def build_messages(
    tokenizer: Any,
    target_context_tokens: int,
    traffic_mode: str,
    request_index: int,
    prefix_set_size: int,
) -> list[dict[str, str]]:
    random.seed(request_index)
    seed = read_text_corpus()
    if traffic_mode == "system_prompt_reuse":
        system_tokens = max(512, int(target_context_tokens * 0.9))
        user_tokens = max(64, target_context_tokens - system_tokens)
        system_seed = (
            "You are a helpful coding and systems assistant operating in a long-running "
            "agent environment. Reuse stable instructions about tool use, coding style, "
            "KV cache management, long-context inference, scheduling, and memory hierarchy. "
            "This system prompt is intentionally token-identical across requests so that "
            "prefix caching can be measured cleanly. "
            + seed
        )
        user_seed = (
            f"Request {request_index}: analyze how an inference system should respond to "
            f"workload bucket {target_context_tokens}. Focus on the request-specific suffix, "
            "not the shared setup. "
            + seed
        )
        system_text = build_exact_token_text(tokenizer, system_tokens, system_seed)
        user_text = build_exact_token_text(tokenizer, user_tokens, user_seed)
        return [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text},
        ]
    if traffic_mode == "aggressive_prefix_reuse":
        system_tokens = max(512, int(target_context_tokens * 0.8))
        user_tokens = max(64, target_context_tokens - system_tokens)
        shared_user_tokens = max(64, int(user_tokens * 0.85))
        unique_user_tokens = max(16, user_tokens - shared_user_tokens)
        system_seed = (
            "You are a helpful coding and systems assistant operating in a long-running "
            "agent environment. Reuse stable instructions about tool use, coding style, "
            "KV cache management, long-context inference, scheduling, and memory hierarchy. "
            "This benchmark is intentionally structured to maximize reusable prefix tokens. "
            + seed
        )
        shared_user_seed = (
            "Shared retrieval header: summarize the serving stack, request lifecycle, "
            "reusable tool schemas, and cache hierarchy assumptions before answering. "
            "This shared user prefix is intentionally stable across requests to maximize "
            "prefix-cache hits in stock vLLM. "
            + seed
        )
        unique_user_seed = (
            f"Request {request_index}: provide the small task-specific suffix for "
            f"context bucket {target_context_tokens}. Emphasize only the unique tail. "
            + seed
        )
        system_ids = build_exact_token_ids(tokenizer, system_tokens, system_seed)
        shared_user_ids = build_exact_token_ids(tokenizer, shared_user_tokens, shared_user_seed)
        unique_user_ids = build_exact_token_ids(tokenizer, unique_user_tokens, unique_user_seed)
        user_ids = (shared_user_ids + unique_user_ids)[:user_tokens]
        return [
            {"role": "system", "content": tokenizer.decode(system_ids, skip_special_tokens=True)},
            {"role": "user", "content": tokenizer.decode(user_ids, skip_special_tokens=True)},
        ]
    if traffic_mode == "rotating_prefix_reuse":
        system_tokens = max(512, int(target_context_tokens * 0.72))
        user_tokens = max(128, target_context_tokens - system_tokens)
        shared_user_tokens = max(96, int(user_tokens * 0.78))
        unique_user_tokens = max(32, user_tokens - shared_user_tokens)
        prefix_bucket = request_index % max(1, prefix_set_size)
        system_seed = (
            "You are a helpful coding and systems assistant operating in a long-running "
            "agent environment. Reuse stable instructions about tool use, coding style, "
            "KV cache management, long-context inference, scheduling, and memory hierarchy. "
            "This benchmark is intentionally structured to preserve a stable system prompt "
            "while rotating among multiple large shared user prefixes. "
            + seed
        )
        shared_user_seed = (
            f"Shared retrieval header bucket {prefix_bucket}: summarize the serving stack, "
            "agent workflow, cache hierarchy assumptions, tool schemas, and long-context "
            "constraints before answering. This prefix bucket is intentionally identical "
            "for requests assigned to the same bucket, but different across buckets so that "
            "the GPU-resident KV working set can churn under reuse-heavy traffic. "
            + seed
        )
        unique_user_seed = (
            f"Request {request_index}: provide the small task-specific suffix for "
            f"context bucket {target_context_tokens} under rotating-prefix bucket "
            f"{prefix_bucket}. Emphasize only the unique tail. "
            + seed
        )
        system_ids = build_exact_token_ids(tokenizer, system_tokens, system_seed)
        shared_user_ids = build_exact_token_ids(tokenizer, shared_user_tokens, shared_user_seed)
        unique_user_ids = build_exact_token_ids(tokenizer, unique_user_tokens, unique_user_seed)
        user_ids = (shared_user_ids + unique_user_ids)[:user_tokens]
        return [
            {"role": "system", "content": tokenizer.decode(system_ids, skip_special_tokens=True)},
            {"role": "user", "content": tokenizer.decode(user_ids, skip_special_tokens=True)},
        ]
    shared_ratio = 0.75 if traffic_mode == "shared_prefix" else 0.2
    if traffic_mode == "unique":
        shared_ratio = 0.05
    system_tokens = max(128, int(target_context_tokens * shared_ratio))
    user_tokens = max(64, target_context_tokens - system_tokens)

    system_seed = (
        "You are a helpful coding and systems assistant. "
        "Preserve details about KV cache management, long-context inference, "
        "and memory hierarchy design. "
        f"Shared benchmark preamble section {request_index % 4}. "
        + seed
    )
    unique_seed = (
        f"Request {request_index}: analyze a synthetic inference workload with "
        f"context bucket {target_context_tokens}. "
        "Focus on latency, throughput, and cache pressure tradeoffs. "
        + seed
    )

    system_text = build_exact_token_text(tokenizer, system_tokens, system_seed)
    user_text = build_exact_token_text(tokenizer, user_tokens, unique_seed)
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]


def metric_total(metrics_diff: dict[str, float], prefix: str) -> float | None:
    matches = [value for key, value in metrics_diff.items() if key.startswith(prefix)]
    if not matches:
        return None
    return float(sum(matches))


def metric_total_with_substring(
    metrics_diff: dict[str, float],
    prefix: str,
    substring: str,
) -> float | None:
    matches = [
        value
        for key, value in metrics_diff.items()
        if key.startswith(prefix) and substring in key
    ]
    if not matches:
        return None
    return float(sum(matches))


def should_prime_prefix_cache(traffic_mode: str, primed_modes: set[str]) -> bool:
    return traffic_mode in primed_modes


def scrape_metrics(metrics_url: str | None) -> tuple[str | None, dict[str, float]]:
    if not metrics_url:
        return None, {}
    response = requests.get(metrics_url, timeout=30)
    response.raise_for_status()
    raw_text = response.text
    parsed: dict[str, float] = {}
    for line in raw_text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, value = line.partition(" ")
        lower_name = name.lower()
        if not any(keyword in lower_name for keyword in PROM_METRIC_KEYWORDS):
            continue
        try:
            parsed[name] = float(value.strip())
        except ValueError:
            continue
    return raw_text, parsed


def diff_metrics(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    diff: dict[str, float] = {}
    for key in sorted(set(before) | set(after)):
        diff[key] = after.get(key, 0.0) - before.get(key, 0.0)
    return diff


def run_streaming_request(
    *,
    api_base: str,
    api_key: str | None,
    model: str,
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    request_index: int,
    config_name: str,
    traffic_mode: str,
    target_context_tokens: int,
    extra_body: dict[str, Any] | None,
) -> RequestResult:
    start = time.perf_counter()
    ttft_s: float | None = None
    output_chunks: list[str] = []

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        payload.update(extra_body)

    try:
        with requests.post(
            f"{api_base.rstrip('/')}/v1/chat/completions",
            headers=headers,
            json=payload,
            stream=True,
            timeout=300,
        ) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines(decode_unicode=True):
                if not raw_line or not raw_line.startswith("data: "):
                    continue
                data = raw_line[6:]
                if data == "[DONE]":
                    break
                packet = json.loads(data)
                choices = packet.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                text = delta.get("content")
                if text:
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - start
                    output_chunks.append(text)
    except Exception as exc:  # noqa: BLE001
        return RequestResult(
            config_name=config_name,
            traffic_mode=traffic_mode,
            target_context_tokens=target_context_tokens,
            request_index=request_index,
            latency_s=time.perf_counter() - start,
            ttft_s=ttft_s,
            output_tokens=0,
            output_text_chars=0,
            success=False,
            error=str(exc),
        )

    output_text = "".join(output_chunks)
    output_tokens = len(tokenizer.encode(output_text, add_special_tokens=False))
    return RequestResult(
        config_name=config_name,
        traffic_mode=traffic_mode,
        target_context_tokens=target_context_tokens,
        request_index=request_index,
        latency_s=time.perf_counter() - start,
        ttft_s=ttft_s,
        output_tokens=output_tokens,
        output_text_chars=len(output_text),
        success=True,
        error=None,
    )


def aggregate(
    *,
    config_name: str,
    traffic_mode: str,
    target_context_tokens: int,
    concurrency: int,
    results: list[RequestResult],
    metrics_diff: dict[str, float],
) -> AggregateResult:
    successes = [item for item in results if item.success]
    latencies = [item.latency_s for item in successes]
    ttfts = [item.ttft_s for item in successes if item.ttft_s is not None]
    tokens_per_s = [
        item.output_tokens / item.latency_s
        for item in successes
        if item.latency_s > 0 and item.output_tokens > 0
    ]
    output_tokens = [item.output_tokens for item in successes]
    prefix_cache_queries = metric_total(metrics_diff, "vllm:prefix_cache_queries_total")
    prefix_cache_hits = metric_total(metrics_diff, "vllm:prefix_cache_hits_total")
    prompt_tokens_cached = metric_total(metrics_diff, "vllm:prompt_tokens_cached_total")
    prompt_tokens_cache_hit = metric_total_with_substring(
        metrics_diff,
        "vllm:prompt_tokens_by_source_total",
        'source="local_cache_hit"',
    )
    prompt_tokens_external_kv = metric_total_with_substring(
        metrics_diff,
        "vllm:prompt_tokens_by_source_total",
        'source="external_kv_transfer"',
    )
    external_prefix_cache_queries = metric_total(
        metrics_diff,
        "vllm:external_prefix_cache_queries_total",
    )
    external_prefix_cache_hits = metric_total(
        metrics_diff,
        "vllm:external_prefix_cache_hits_total",
    )
    prefill_kv_computed_tokens = metric_total(
        metrics_diff,
        "vllm:request_prefill_kv_computed_tokens_sum",
    )
    prefix_cache_hit_rate = None
    if prefix_cache_queries and prefix_cache_queries > 0:
        prefix_cache_hit_rate = (prefix_cache_hits or 0.0) / prefix_cache_queries
    local_cache_token_ratio = None
    if prefill_kv_computed_tokens and prefill_kv_computed_tokens > 0:
        local_cache_token_ratio = (prompt_tokens_cache_hit or 0.0) / prefill_kv_computed_tokens
    external_prefix_cache_hit_rate = None
    external_prefix_cache_miss_rate = None
    if external_prefix_cache_queries and external_prefix_cache_queries > 0:
        external_prefix_cache_hit_rate = (
            (external_prefix_cache_hits or 0.0) / external_prefix_cache_queries
        )
        external_prefix_cache_miss_rate = 1.0 - external_prefix_cache_hit_rate

    return AggregateResult(
        config_name=config_name,
        traffic_mode=traffic_mode,
        target_context_tokens=target_context_tokens,
        concurrency=concurrency,
        requests=len(results),
        successes=len(successes),
        failures=len(results) - len(successes),
        latency_p50_s=percentile(latencies, 0.50),
        latency_p95_s=percentile(latencies, 0.95),
        latency_p99_s=percentile(latencies, 0.99),
        ttft_p50_s=percentile(ttfts, 0.50),
        ttft_p95_s=percentile(ttfts, 0.95),
        ttft_p99_s=percentile(ttfts, 0.99),
        tokens_per_s_avg=(statistics.fmean(tokens_per_s) if tokens_per_s else None),
        output_tokens_avg=(statistics.fmean(output_tokens) if output_tokens else None),
        prefix_cache_queries=prefix_cache_queries,
        prefix_cache_hits=prefix_cache_hits,
        prefix_cache_hit_rate=prefix_cache_hit_rate,
        prompt_tokens_cached=prompt_tokens_cached,
        prompt_tokens_cache_hit=prompt_tokens_cache_hit,
        prompt_tokens_external_kv=prompt_tokens_external_kv,
        prefill_kv_computed_tokens=prefill_kv_computed_tokens,
        local_cache_token_ratio=local_cache_token_ratio,
        external_prefix_cache_queries=external_prefix_cache_queries,
        external_prefix_cache_hits=external_prefix_cache_hits,
        external_prefix_cache_hit_rate=external_prefix_cache_hit_rate,
        external_prefix_cache_miss_rate=external_prefix_cache_miss_rate,
        metrics_diff=metrics_diff,
    )


def write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def prime_prefix_cache(
    *,
    api_base: str,
    api_key: str | None,
    model: str,
    tokenizer: Any,
    traffic_mode: str,
    target_context_tokens: int,
    max_output_tokens: int,
    temperature: float,
    config_name: str,
    prefix_set_size: int,
    extra_body: dict[str, Any] | None,
) -> None:
    warmup_messages = build_messages(
        tokenizer,
        target_context_tokens,
        traffic_mode,
        -1,
        prefix_set_size,
    )
    warmup_result = run_streaming_request(
        api_base=api_base,
        api_key=api_key,
        model=model,
        tokenizer=tokenizer,
        messages=warmup_messages,
        max_tokens=min(16, max_output_tokens),
        temperature=temperature,
        request_index=-1,
        config_name=config_name,
        traffic_mode=traffic_mode,
        target_context_tokens=target_context_tokens,
        extra_body=extra_body,
    )
    if not warmup_result.success:
        raise RuntimeError(
            f"prefix-cache warmup failed for traffic mode {traffic_mode}: {warmup_result.error}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", required=True, help="Base URL for the vLLM OpenAI API.")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", help="Tokenizer id/path. Defaults to --model.")
    parser.add_argument("--contexts", default="8192,32768,131072")
    parser.add_argument("--concurrencies", default="1,4,8")
    parser.add_argument("--requests-per-config", type=int, default=8)
    parser.add_argument("--traffic-modes", default="shared_prefix,unique,mixed")
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--metrics-url", help="Optional Prometheus metrics URL.")
    parser.add_argument("--output-dir", default="benchmark-results")
    parser.add_argument("--config-name", default="stock")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--prefix-set-size",
        type=int,
        default=6,
        help="Number of distinct large shared prefixes to rotate through for rotating_prefix_reuse traffic.",
    )
    parser.add_argument(
        "--extra-body-json",
        help="Optional JSON object merged into each OpenAI request body.",
    )
    parser.add_argument(
        "--prime-reuse-modes",
        default="system_prompt_reuse,aggressive_prefix_reuse,rotating_prefix_reuse",
        help="Comma-separated traffic modes that should receive one untimed warmup request before measurement.",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    tokenizer_name = args.tokenizer or args.model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

    contexts = parse_csv_ints(args.contexts)
    concurrencies = parse_csv_ints(args.concurrencies)
    traffic_modes = [item.strip() for item in args.traffic_modes.split(",") if item.strip()]
    primed_modes = {item.strip() for item in args.prime_reuse_modes.split(",") if item.strip()}
    extra_body = json.loads(args.extra_body_json) if args.extra_body_json else None

    out_dir = pathlib.Path(args.output_dir) / args.config_name
    out_dir.mkdir(parents=True, exist_ok=True)

    aggregate_rows: list[dict[str, Any]] = []

    for traffic_mode in traffic_modes:
        for target_context_tokens in contexts:
            for concurrency in concurrencies:
                if should_prime_prefix_cache(traffic_mode, primed_modes):
                    prime_prefix_cache(
                        api_base=args.api_base,
                        api_key=args.api_key,
                        model=args.model,
                        tokenizer=tokenizer,
                        traffic_mode=traffic_mode,
                        target_context_tokens=target_context_tokens,
                        max_output_tokens=args.max_output_tokens,
                        temperature=args.temperature,
                        config_name=args.config_name,
                        prefix_set_size=args.prefix_set_size,
                        extra_body=extra_body,
                    )
                before_raw, before_metrics = scrape_metrics(args.metrics_url)
                if before_raw is not None:
                    (out_dir / f"{traffic_mode}-{target_context_tokens}-{concurrency}-before.prom").write_text(
                        before_raw,
                        encoding="utf-8",
                    )

                results: list[RequestResult] = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                    futures = []
                    for request_index in range(args.requests_per_config):
                        effective_mode = traffic_mode
                        if traffic_mode == "mixed":
                            effective_mode = "shared_prefix" if request_index % 2 == 0 else "unique"
                        messages = build_messages(
                            tokenizer,
                            target_context_tokens,
                            effective_mode,
                            request_index,
                            args.prefix_set_size,
                        )
                        futures.append(
                            pool.submit(
                                run_streaming_request,
                                api_base=args.api_base,
                                api_key=args.api_key,
                                model=args.model,
                                tokenizer=tokenizer,
                                messages=messages,
                                max_tokens=args.max_output_tokens,
                                temperature=args.temperature,
                                request_index=request_index,
                                config_name=args.config_name,
                                traffic_mode=traffic_mode,
                                target_context_tokens=target_context_tokens,
                                extra_body=extra_body,
                            )
                        )
                    for future in concurrent.futures.as_completed(futures):
                        results.append(future.result())

                after_raw, after_metrics = scrape_metrics(args.metrics_url)
                if after_raw is not None:
                    (out_dir / f"{traffic_mode}-{target_context_tokens}-{concurrency}-after.prom").write_text(
                        after_raw,
                        encoding="utf-8",
                    )

                metrics_delta = diff_metrics(before_metrics, after_metrics)
                aggregate_result = aggregate(
                    config_name=args.config_name,
                    traffic_mode=traffic_mode,
                    target_context_tokens=target_context_tokens,
                    concurrency=concurrency,
                    results=results,
                    metrics_diff=metrics_delta,
                )

                result_base = out_dir / f"{traffic_mode}-{target_context_tokens}-{concurrency}"
                write_jsonl(result_base.with_suffix(".requests.jsonl"), [asdict(item) for item in results])
                result_base.with_suffix(".aggregate.json").write_text(
                    json.dumps(asdict(aggregate_result), indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                aggregate_rows.append(asdict(aggregate_result))

                print(
                    json.dumps(
                        {
                            "config": args.config_name,
                            "traffic": traffic_mode,
                            "context_tokens": target_context_tokens,
                            "concurrency": concurrency,
                            "successes": aggregate_result.successes,
                            "failures": aggregate_result.failures,
                            "latency_p95_s": aggregate_result.latency_p95_s,
                            "ttft_p95_s": aggregate_result.ttft_p95_s,
                            "tokens_per_s_avg": aggregate_result.tokens_per_s_avg,
                            "prefix_cache_hit_rate": aggregate_result.prefix_cache_hit_rate,
                            "local_cache_token_ratio": aggregate_result.local_cache_token_ratio,
                            "external_prefix_cache_hit_rate": aggregate_result.external_prefix_cache_hit_rate,
                            "external_prefix_cache_miss_rate": aggregate_result.external_prefix_cache_miss_rate,
                        },
                        sort_keys=True,
                    )
                )

    write_csv(out_dir / "summary.csv", aggregate_rows)
    (out_dir / "summary.json").write_text(
        json.dumps(aggregate_rows, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
