#!/usr/bin/env python3
"""Benchmark stock and modified vLLM servers via the OpenAI-compatible API.

This harness is intentionally simple:
- generates long-context workloads with shared-prefix, unique, or mixed traffic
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


def build_exact_token_text(tokenizer: Any, target_tokens: int, seed_text: str) -> str:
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
    tokens = tokens[:target_tokens]
    return tokenizer.decode(tokens, skip_special_tokens=True)


def build_messages(
    tokenizer: Any,
    target_context_tokens: int,
    traffic_mode: str,
    request_index: int,
) -> list[dict[str, str]]:
    random.seed(request_index)
    seed = read_text_corpus()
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
    args = parser.parse_args()

    random.seed(args.seed)
    tokenizer_name = args.tokenizer or args.model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

    contexts = parse_csv_ints(args.contexts)
    concurrencies = parse_csv_ints(args.concurrencies)
    traffic_modes = [item.strip() for item in args.traffic_modes.split(",") if item.strip()]

    out_dir = pathlib.Path(args.output_dir) / args.config_name
    out_dir.mkdir(parents=True, exist_ok=True)

    aggregate_rows: list[dict[str, Any]] = []

    for traffic_mode in traffic_modes:
        for target_context_tokens in contexts:
            for concurrency in concurrencies:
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

