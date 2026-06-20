# Benchmark Plan For Prime Intellect

## Goal

This benchmark is designed to answer one question:

- does our modified `vLLM` reduce the cost of KV cache pressure compared with stock `vLLM`?

The benchmark is intentionally small, repeatable, and tied directly to our serving hypothesis.

Primary model candidate:

- `Gemma 4 31B`

Primary comparison:

- `stock vLLM`
- `stock vLLM + FP8`
- `modified vLLM`

## Benchmark Structure

We use three benchmark tiers.

### Tier 1: KV-Pressure Systems Benchmark

This is the required benchmark.

Workload:

- long prompts
- multi-turn requests
- mixed shared-prefix and non-shared-prefix traffic
- several concurrency levels

Matrix:

| Dimension | Values |
| --- | --- |
| Model | `Gemma 4 31B` |
| Config | `stock`, `stock + FP8`, `modified` |
| Context | `8k`, `32k`, `128k`, `256k` |
| Concurrency | `1`, `4`, `8`, `16` |
| Traffic mix | shared prefix, no shared prefix, mixed |

Metrics:

- `TTFT`
- `tokens/sec`
- `P50 / P95 / P99 latency`
- `KV miss penalty`
- preemption count
- recomputation count
- cache hit rate / prefix hit rate

### Tier 2: Shared System-Prompt Benchmark

This is the best low-effort complement.

Workload:

- large shared system prompt
- many requests with small task-specific suffixes
- optional multi-turn follow-up

Metrics:

- `TTFT`
- prefix hit rate
- throughput
- tail latency under concurrency

### Tier 3: Small Task-Level Benchmark

This is optional but recommended.

Workload:

- small internal agent workflow
- or a small subset of `Aider polyglot`

Metrics:

- task success rate
- wall-clock time to complete task
- tokens per solved task

## Required Result Table

At minimum, report the following:

| Config | Context | Concurrency | TTFT | P95 latency | tokens/sec | KV miss penalty | Preemptions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| stock | ... | ... | ... | ... | ... | ... | ... |
| stock + FP8 | ... | ... | ... | ... | ... | ... | ... |
| modified | ... | ... | ... | ... | ... | ... | ... |

## Prime Intellect Setup

Prime Intellect exposes APIs and a CLI for checking GPU availability, provisioning instances, managing pods, and managing storage. The CLI quick start installs with `uv tool install prime`, authenticates with `prime login`, and can configure SSH access with `prime config set-ssh-key-path`. citeturn1search0turn0search6

### 1. Install The Prime CLI

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install prime
prime login
prime config set-ssh-key-path ~/.ssh/id_ed25519.pub
```

Prime’s CLI overview documents `uv tool install prime`, `prime login`, and SSH key configuration as the quick-start flow. citeturn1search0

### 2. Check GPU Availability

Use the CLI first:

```bash
prime availability list --gpu-type H100_80GB --gpu-count 1 --regions united_states
```

The CLI docs explicitly recommend `prime availability list` and support filters like `--gpu-type`, `--regions`, `--gpu-count`, `--socket`, and `--provider`. citeturn1search11

If you want to reuse persisted disks, Prime’s API also supports searching for GPU offers compatible with existing disks:

```bash
curl --request GET \
  --url 'https://api.primeintellect.ai/api/v1/availability/gpus?disks=<disk_id>&gpu_type=H100_80GB' \
  --header 'Authorization: Bearer <your_api_key>'
```

Prime’s provisioning docs specifically recommend using the availability endpoint with a `disks` filter to find GPUs in the same location as your disk. citeturn0search8turn0search1

### 3. Provision A Pod

The simplest path is the interactive CLI:

```bash
prime pods create
```

The CLI provisioning docs say this interactive flow walks through GPU selection, configuration options, resource allocation, image selection, and team assignment. citeturn1search11

Recommended starting shape:

- `1x H100 80GB` for bring-up
- enough host RAM for DRAM warm-tier experiments
- enough disk for model weights, benchmark inputs, and logs

### 4. Check Pod Status And Connection Details

Prime’s API exposes pod status so you can retrieve instance state and connection details after provisioning. citeturn1search3turn1search15

If needed, use:

```bash
curl --request GET \
  --url 'https://api.primeintellect.ai/api/v1/pods/status/?pod_ids=<pod_id>' \
  --header 'Authorization: Bearer <your_api_key>'
```

### 5. SSH Into The Machine

Once the pod is ready, use the SSH information from Prime’s CLI or pod status output to connect to the machine.

After connecting:

```bash
mkdir -p ~/bench
cd ~/bench
git clone https://github.com/vllm-project/vllm.git
git clone https://github.com/dalfindata/etch-inference-hktn.git
cd etch-inference-hktn
```

## Benchmark Execution Flow

Install benchmark dependencies on the Prime machine:

```bash
python3 -m pip install -r requirements-benchmark.txt
```

### A. Record The Stock Baseline

1. launch stock `vLLM`
2. run the benchmark matrix
3. save raw logs and summary metrics

Example server launch shape:

```bash
vllm serve google/gemma-4-31b-it \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.9
```

Adjust the exact launch flags to match the hardware and working model path you end up using.

Then run the harness:

```bash
python3 scripts/benchmark_vllm.py \
  --api-base http://127.0.0.1:8000 \
  --model google/gemma-4-31B-it \
  --config-name stock \
  --output-dir benchmark-results \
  --contexts 8192,32768,131072 \
  --concurrencies 1,4,8 \
  --requests-per-config 8 \
  --traffic-modes shared_prefix,unique,mixed \
  --metrics-url http://127.0.0.1:8000/metrics
```

### B. Record The FP8 Control

1. enable the `FP8` path if the hardware and deployment are stable
2. rerun the same benchmark matrix
3. save results separately

Example:

```bash
python3 scripts/benchmark_vllm.py \
  --api-base http://127.0.0.1:8000 \
  --model google/gemma-4-31B-it \
  --config-name stock-fp8 \
  --output-dir benchmark-results \
  --contexts 8192,32768,131072 \
  --concurrencies 1,4,8 \
  --requests-per-config 8 \
  --traffic-modes shared_prefix,unique,mixed \
  --metrics-url http://127.0.0.1:8000/metrics
```

### C. Record The Modified vLLM Run

1. apply the DRAM warm-tier and miss-path changes
2. rerun the same matrix
3. compare against both stock baselines

Example:

```bash
python3 scripts/benchmark_vllm.py \
  --api-base http://127.0.0.1:8000 \
  --model google/gemma-4-31B-it \
  --config-name modified \
  --output-dir benchmark-results \
  --contexts 8192,32768,131072 \
  --concurrencies 1,4,8 \
  --requests-per-config 8 \
  --traffic-modes shared_prefix,unique,mixed \
  --metrics-url http://127.0.0.1:8000/metrics
```

## Minimal Benchmark Procedure

If time is tight, run this reduced benchmark:

1. `32k` context, concurrency `1`
2. `32k` context, concurrency `8`
3. `128k` context, concurrency `1`
4. `128k` context, concurrency `8`
5. shared system-prompt workload at concurrency `8`

That is enough to show:

- whether the system helps under moderate pressure
- whether the system helps under heavier pressure
- whether prefix reuse changes the outcome

## What To Save

Save all of the following for every run:

- exact `vLLM` launch command
- model name and revision
- context length and concurrency
- raw benchmark logs
- summary CSV or markdown table
- git commit of the modified `vLLM`
- Prime instance type and location

## Success Criteria

The benchmark is successful if it shows:

- lower `KV miss penalty`
- lower `P95` latency under KV pressure
- fewer preemptions or less recomputation
- same or better throughput

## Notes

- Keep the hardware constant across comparisons.
- Keep decoding settings constant across comparisons.
- Change one system variable at a time.
- Do not add distributed inference until the single-node benchmark is stable.
