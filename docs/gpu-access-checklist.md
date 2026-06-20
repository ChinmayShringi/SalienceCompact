# GPU Access Checklist

## Goal

Use this checklist to get from "no GPU access yet" to "ready to run the `vLLM` benchmark on Prime Intellect H100s."

Primary cloud:

- `Prime Intellect`

Primary target hardware:

- `H100 80GB`

Primary model candidate:

- `Gemma 4 31B`

## Phase 1: Account And Access

- [ ] Confirm Prime Intellect account access
- [ ] Confirm hackathon credits are available
- [ ] Confirm you can log in to the Prime Intellect dashboard
- [ ] Confirm you have permission to provision GPU pods in the correct team or workspace

## Phase 2: Local Tooling

- [ ] Install `uv`
- [ ] Install the Prime CLI: `uv tool install prime`
- [ ] Add `~/.local/bin` to `PATH` if needed
- [ ] Verify the CLI works: `prime --version`

Example:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv tool install prime
prime --version
```

## Phase 3: Authenticate The CLI

- [ ] Run `prime login`
- [ ] If browser login is awkward, use `prime login --headless`
- [ ] Complete the login challenge in the browser
- [ ] Verify that CLI-authenticated commands return real results

Headless example:

```bash
prime login --headless
```

## Phase 4: SSH And Team Configuration

- [ ] Ensure you have an SSH key pair
- [ ] Set the SSH key path for Prime: `prime config set-ssh-key-path`
- [ ] If using a team workspace, set the correct team ID
- [ ] Decide whether new resources should be auto-shared with the team

Example:

```bash
prime config set-ssh-key-path ~/.ssh/id_ed25519.pub
prime config view
```

## Phase 5: Find Suitable H100 Capacity

- [ ] Search for `H100_80GB` availability
- [ ] Prefer United States regions for initial testing unless a different region is clearly better
- [ ] Start with `1x H100` for bring-up
- [ ] Confirm the machine has enough host RAM for `DRAM` warm-tier experiments
- [ ] Prefer predictable storage and networking characteristics

CLI example:

```bash
prime availability list --gpu-type H100_80GB --gpu-count 1 --regions united_states
```

What to look for:

- provider
- socket type
- RAM
- vCPUs
- storage
- region
- price

## Phase 6: Provision The First Pod

- [ ] Use `prime pods create`
- [ ] Select a `1x H100 80GB` configuration for the first run
- [ ] Allocate enough RAM and disk
- [ ] Pick a suitable image or base environment
- [ ] Record the chosen provider, region, and machine characteristics

Example:

```bash
prime pods create
```

## Phase 7: Verify Pod Status

- [ ] Check pod status until it is ready
- [ ] Capture pod ID and connection details
- [ ] Save the exact machine configuration for reproducibility

CLI or API:

```bash
curl --request GET \
  --url 'https://api.primeintellect.ai/api/v1/pods/status/?pod_ids=<pod_id>' \
  --header 'Authorization: Bearer <your_api_key>'
```

## Phase 8: Connect To The Machine

- [ ] SSH into the provisioned pod
- [ ] Create a stable working directory
- [ ] Clone `etch-inference-hktn`
- [ ] Clone or install the required `vLLM` codebase

Example setup:

```bash
mkdir -p ~/bench
cd ~/bench
git clone https://github.com/dalfindata/etch-inference-hktn.git
git clone https://github.com/vllm-project/vllm.git
```

## Phase 9: Prepare The Runtime Environment

- [ ] Install Python dependencies for the benchmark
- [ ] Confirm `python3` works
- [ ] Create a virtual environment
- [ ] Install `requirements-benchmark.txt`
- [ ] Verify the benchmark harness help text works

Example:

```bash
cd ~/bench/etch-inference-hktn
python3 -m venv .venv-benchmark
source .venv-benchmark/bin/activate
pip install -r requirements-benchmark.txt
python scripts/benchmark_vllm.py --help
```

## Phase 10: Confirm Model Access

- [ ] Confirm the chosen model is accessible from the machine
- [ ] Confirm any required Hugging Face authentication is already configured
- [ ] Confirm the model fits the selected hardware setup

Primary candidate:

- `google/gemma-4-31B-it`

Optional validation targets:

- `Qwen/Qwen2.5-72B-Instruct`
- `Qwen/Qwen3-30B-A3B-Instruct-2507`

## Phase 11: Launch Stock vLLM

- [ ] Launch stock `vLLM`
- [ ] Confirm the API endpoint responds
- [ ] Confirm the `/metrics` endpoint is available if needed
- [ ] Save the launch command

Example shape:

```bash
vllm serve google/gemma-4-31b-it \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.9
```

## Phase 12: Run The First Benchmark

- [ ] Run the benchmark harness against stock `vLLM`
- [ ] Save raw outputs
- [ ] Save summary results
- [ ] Confirm the reduced benchmark matrix completes successfully

Example:

```bash
python3 scripts/benchmark_vllm.py \
  --api-base http://127.0.0.1:8000 \
  --model google/gemma-4-31B-it \
  --config-name stock \
  --output-dir benchmark-results \
  --contexts 32768,131072 \
  --concurrencies 1,8 \
  --requests-per-config 8 \
  --traffic-modes shared_prefix,unique,mixed \
  --metrics-url http://127.0.0.1:8000/metrics
```

## Minimum Success

- [ ] Prime CLI authenticated
- [ ] H100 pod provisioned
- [ ] SSH access works
- [ ] benchmark dependencies installed
- [ ] stock `vLLM` serving successfully
- [ ] first benchmark run completes

## Nice-To-Have

- [ ] second pod or larger configuration available
- [ ] enough credits for repeated reruns
- [ ] persistent disk for benchmark data
- [ ] validated path for larger follow-on model testing

## Common Blockers

- [ ] Prime login not completed
- [ ] no available H100s in selected region
- [ ] insufficient host RAM for warm-tier experiments
- [ ] missing model access token
- [ ] wrong SSH key configured
- [ ] too little disk for weights and results

## Record For Reproducibility

- [ ] Prime provider
- [ ] region
- [ ] GPU count and type
- [ ] host RAM
- [ ] vCPUs
- [ ] storage size
- [ ] model name and revision
- [ ] `vLLM` launch command
- [ ] benchmark command
