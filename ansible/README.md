# 🤖 Local LLM Stack — Ansible

Automated installation of **Ollama + vLLM + Open WebUI** on Ubuntu 24.04 LTS.
Optimized for: **2× RTX 5060 Ti 16 GB (= 32 GB VRAM, Blackwell sm_120)** · 64 GB RAM · AMD Ryzen 9 9950X

> **Important:** Only **one** inference engine (Ollama **or** vLLM) runs at a time,
> controlled via `inference_engine` in `group_vars/all.yml`. The other one is
> stopped + disabled, so the active engine uses the **full 32 GB VRAM**.

---

## Architecture

Only **one** engine runs at a time — controlled via `inference_engine`. The other
is stopped + disabled, so the active engine gets the full GPU.

```
        Clients (curl / Python / Open WebUI / LangChain / n8n …)
                              │
            inference_engine: │ vllm                  ollama │
                              ▼                              ▼
                        vLLM :8001                     Ollama :11434
                  ──────────────────────         ──────────────────────
                  Parallel Agents               Single requests
                  PagedAttention / Batching      Model switching, Web UI
                  Docker image, TP=2, MTP       GGUF / Q4_K_M, Auto-Split
                              │                              │
                              └──────────────┬───────────────┘
                                             ▼
                     2× RTX 5060 Ti — 32 GB VRAM (Blackwell sm_120)
                     → the ACTIVE engine uses the full 32 GB
```

Open WebUI (:8080) automatically points to the active engine.

---

## Quick Start

```bash
# 1. Install Ansible
sudo apt install -y ansible

# 2. Change to the Ansible directory
cd ansible

# 3. Choose active engine in group_vars/all.yml (inference_engine: vllm | ollama)
#    and install the stack
ansible-playbook -i inventory.ini site.yml --ask-pass --ask-become-pass

# 4. Test after completion
ansible-playbook -i inventory.ini test.yml
```

Total duration: **30–90 minutes** (mainly model downloads).

> A detailed analysis and rationale for all design decisions
> (Blackwell support, VRAM, engine switching) can be found in
> [`../doc/analysis-and-fix-plan.md`](../doc/analysis-and-fix-plan.md).

---

## Project Structure

```
ansible/
├── site.yml                          ← Main playbook
├── update.yml                        ← Update all components
├── test.yml                          ← Smoke test (active engine + WebUI)
├── inventory.ini                     ← Target host
├── group_vars/
│   └── all.yml                       ← Configuration ← ADJUST here
└── roles/
    ├── nvidia/                       ← NVIDIA drivers, CUDA, container toolkit
    ├── docker/                       ← Docker CE + NVIDIA Container Runtime
    ├── ollama/                       ← Ollama + models (tasks/pull_models.yml)
    ├── open_webui/                   ← Web interface (Docker), points to active engine
    ├── vllm/                         ← vLLM (TP=2, Blackwell-compatible)
    │   ├── defaults/main.yml         ← All vLLM parameters
    │   ├── handlers/main.yml         ← Restart handler (only when active)
    │   ├── tasks/
    │   │   ├── main.yml              ← Installation + engine switching
    │   │   ├── update.yml            ← pip upgrade
    │   │   └── swap_model.yml        ← Switch model without reinstallation
    │   └── templates/
    │       ├── vllm_start.sh.j2      ← Start script (generated from variables)
    │       └── vllm.service.j2       ← systemd unit
    └── resilience/                   ← vLLM + VPN watchdogs (auto-restart on failure)
        ├── defaults/main.yml         ← Watchdog configuration
        ├── tasks/main.yml            ← Deploy watchdog scripts + systemd units
        └── templates/                ← vllm-watchdog.sh, vpn-watchdog.sh

../benchmark/                         ← bench.py / collect.sh / summarize.py + results/
../doc/upgrade-qwen4/                 ← Qwen3.8 → Qwen4 upgrade: baseline, plan, after-report, article
../doc/analysis-and-fix-plan.md       ← Analysis & rationale for the configuration
```

---

## Configuration (group_vars/all.yml)

### Engine Selection
```yaml
inference_engine: "vllm"    # "vllm" | "ollama" — only ONE runs at a time
```

### Ollama
```yaml
ollama_models:
  - "qwen3.8:27b"          # Ollama model (independent of the vLLM model)
ollama_num_ctx: 32768      # → set as OLLAMA_CONTEXT_LENGTH
ollama_port: 11434
```

### vLLM — active model: Qwen4-35B-A3B

Qwen4-35B-A3B is a MoE model: 35B total / ~3B active parameters, plus a 20B-parameter
n-gram embedding table, an MTP module and a vision encoder; 1M tokens native context.
The deployed checkpoint is the community quant `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`
(INT4 experts, FP8 n-gram table, rest BF16; 45.8 GB on disk). Qwen's official FP8
checkpoint does not fit 2 × 16 GB.

```yaml
vllm_runtime: "docker"            # Qwen4 is in no pip release yet → vllm/vllm-openai:qwen4
vllm_docker_image: "vllm/vllm-openai:qwen4@sha256:63a1…"   # pinned by digest
vllm_model: "Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE"
vllm_model_revision: "ee8dacf40c7a45f43a4ede1843499e99cbfb09b1"
vllm_served_model_name: "qwen4-35b-a3b"
vllm_trust_remote_code: true      # Qwen4 tokenizer/processor code
vllm_tool_call_parser: "qwen4"
vllm_reasoning_parser: "qwen4"
vllm_max_model_len: 213312        # largest value that fits (see below)
vllm_gpu_memory_utilization: ""   # omitted — KV cache is sized explicitly instead
vllm_kv_cache_dtype: "fp8"
vllm_max_num_seqs: 4
vllm_max_num_batched_tokens: 4096 # must be ≥ attention block size (2112)
vllm_speculative_config: '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}'
vllm_enforce_eager: false         # CUDA graphs on
vllm_tensor_parallel_size: 2      # TP over both cards (no NVLink/P2P)
vllm_extra_args:                  # Qwen4-specific flags, explained in all.yml
  - "--engram-config.disk_offload true"     # n-gram table read from NVMe
  - "--cpu-offload-gb 2"
  - "--cpu-offload-params visual"           # vision tower in host RAM (UVA)
  - "--kv-cache-memory-bytes 1600000000"    # 1.6 GB KV per GPU
  # … plus --disable-custom-all-reduce, --disable-flashinfer-autotune, --limit-mm-per-prompt
```

**Runtime switch.** `vllm_runtime: venv` runs `vllm serve` from the pip venv
(`/opt/vllm/env`); `docker` runs the same arguments in a container in the foreground.
In both cases systemd starts `/opt/vllm/start.sh`, so port 8001, the log file and the
watchdog are unchanged. In Docker mode the HF cache is mounted read-only with
`HF_HUB_OFFLINE=1`, so **download the weights before deploying**:

```bash
HF_HUB_DISABLE_XET=1 HF_HOME=/opt/vllm/hf_cache /opt/vllm/env/bin/hf download \
  Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE --revision ee8dacf40c7a45f43a4ede1843499e99cbfb09b1
```

(`HF_HUB_DISABLE_XET=1`: the xet backend stalled repeatedly on this host's Wi-Fi.)

### Memory budget and context window (213K)

Measured per GPU (15.48 GiB usable): 12.37 GiB weights incl. MTP, of which 0.42 GiB
vision tower are moved to host RAM → 11.93 GiB; ~1.1 GiB peak activations; 0.24 GiB
CUDA graphs; **1.49 GiB fp8 KV cache = 215,119 tokens**. That is enough for one
sequence of 213,312 tokens — the full 262K (and certainly the native 1M) does not fit.

> **Why the KV size is fixed by hand:** this vLLM build defaults to an "extensible"
> KV cache that is sized after warmup and keeps a reserve for allocator growth. With
> ~12 GiB of weights on a 16 GB card that reserve swallows the whole KV cache ("0 KV
> cache blocks"). The start-up log line "Replace gpu_memory_utilization config with
> `--kv-cache-memory=…`" prints the size the profiling planner allows (1.65 GiB here);
> `--kv-cache-memory-bytes` slightly below it makes the model fit. Do not set
> `--gpu-memory-utilization` together with it.

Other levers and their measured effect (details in
`../doc/upgrade-qwen4/03-after-qwen4-characteristics.md`):
- MTP off: +0.34 GiB weights freed, −30 % single-stream decode.
- `--language-model-only` (no vision): +0.44 GiB, loses image input.
- `--max-num-batched-tokens 8192`: ~0.5 GiB more activations → no KV left.

Clients configured for 262K (e.g. an agent harness `context_length`) must be set to
≤ 213,312.

### Measured performance (2026-12-04)

| | Qwen3.8-27B (before) | Qwen4-35B-A3B (now) |
|---|---:|---:|
| Decode, 1 stream | 45 tok/s | 144 tok/s (101 without MTP) |
| Prefill, ~30k tokens | 1,272 tok/s | 5,992 tok/s |
| Aggregate, 4 streams | 161 tok/s | 355 tok/s |
| Start-up to ready | ~1.5 min | ~3 min |

Method and raw data: `../benchmark/` (`bench.py`, run on the host against localhost).

### Rollback to Qwen3.8-27B

The venv (vLLM 0.22.0) and the Qwen3.8 weights are still installed. Replace the vLLM
values with the rollback block at the end of the vLLM section in `group_vars/all.yml`
(`vllm_runtime: "venv"`, model, parsers `qwen3_coder`/`qwen3`, 262144 context, …) and
run `--tags vllm`.

---

## Running Individual Tags

```bash
# NVIDIA drivers only
ansible-playbook -i inventory.ini site.yml --tags nvidia --ask-become-pass

# Ollama only (without model download)
ansible-playbook -i inventory.ini site.yml --tags ollama --ask-become-pass

# Open WebUI only
ansible-playbook -i inventory.ini site.yml --tags webui --ask-become-pass

# vLLM only
ansible-playbook -i inventory.ini site.yml --tags vllm --ask-become-pass

# Download models only
ansible-playbook -i inventory.ini site.yml --tags models --ask-become-pass

# Switch vLLM to a different model without reinstalling
ansible-playbook -i inventory.ini site.yml --tags vllm_swap \
  -e "vllm_model=Qwen/Qwen2.5-Coder-32B-Instruct-AWQ" --ask-become-pass

# After reboot (driver install): skip NVIDIA
ansible-playbook -i inventory.ini site.yml --skip-tags nvidia --ask-become-pass
```

### Switching Engines (Ollama ↔ vLLM)

The active engine is controlled via `inference_engine`. When switching, the other
one is automatically stopped + disabled, so the active engine has the full GPU.

```bash
# Switch to Ollama (stops vLLM, starts Ollama)
ansible-playbook -i inventory.ini site.yml \
  -e "inference_engine=ollama" --ask-become-pass

# Switch back to vLLM
ansible-playbook -i inventory.ini site.yml \
  -e "inference_engine=vllm" --ask-become-pass
```

> **Note:** Ollama models are only pulled (`--tags models`) when
> `inference_engine=ollama` — the pull requires a running Ollama service.
> `vllm_enabled=false` completely skips the vLLM **installation** (independent
> of `inference_engine`).

---

## Resilience (vLLM + VPN Watchdogs)

The `resilience` role deploys two lightweight systemd watchdogs that keep the
stack reachable even after crashes, hangs, or network changes.

| Watchdog | What it checks | Action on failure |
|----------|---------------|-------------------|
| `vllm-watchdog.service` | `http://localhost:8001/health` + `/v1/models` | Restarts `vllm.service` |
| `vpn-watchdog.service` | VPN interface/service + optional remote probe | Reconnects/restarts the detected VPN |

### Supported VPN types

Set `resilience_vpn_type` in `group_vars/all.yml`:

```yaml
resilience_vpn_type: "auto"   # detect WireGuard / OpenVPN / Tailscale / ZeroTier
resilience_vpn_type: "wireguard"
resilience_vpn_type: "openvpn"
resilience_vpn_type: "tailscale"
resilience_vpn_type: "zerotier"
resilience_vpn_type: "custom" # supply custom check/reconnect commands
```

Optional remote probe (only reachable through the VPN):

```yaml
resilience_vpn_remote_probe_host: "my-tailscale-host"
```

### Deploy / reconfigure only the watchdogs

```bash
ansible-playbook -i inventory.ini site.yml --tags resilience --ask-become-pass
```

### Tune thresholds

```yaml
resilience_vllm_check_interval: 30      # seconds between health checks
resilience_vllm_fail_threshold: 10      # consecutive failures before restart (covers model load)
resilience_vllm_max_restarts: 5         # max restarts within restart window
resilience_vllm_restart_window: 3600    # sliding window in seconds

resilience_vpn_check_interval: 60
resilience_vpn_fail_threshold: 2
```

### Manual checks

```bash
# Watchdog status
sudo systemctl status vllm-watchdog vpn-watchdog

# Watch logs
sudo journalctl -u vllm-watchdog -f
sudo journalctl -u vpn-watchdog -f

# Simulate vLLM failure and verify the watchdog restarts it
sudo systemctl stop vllm
# wait resilience_vllm_fail_threshold * resilience_vllm_check_interval seconds
sudo systemctl status vllm
```

---

## After Installation

Depending on `inference_engine`, **either** the Ollama **or** the vLLM endpoint
is active (not both at the same time). Open WebUI always runs.

| Service | URL | Active when | Purpose |
|--------|-----|-----------|-------|
| Open WebUI | http://localhost:8080 | always | Chat interface |
| Ollama API | http://localhost:11434/v1 | `inference_engine: ollama` | Single requests, UI |
| vLLM API | http://localhost:8001/v1 | `inference_engine: vllm` | Agents, parallel calls |

### Ollama — API Test
```bash
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3:32b","messages":[{"role":"user","content":"Hello!"}]}'
```

### vLLM — API Test
```bash
curl http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello!"}],"reasoning_effort":"none"}'
```

### Python (OpenAI SDK) — Active Engine Endpoint
```python
from openai import OpenAI

# For inference_engine: ollama
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

# For inference_engine: vllm
client = OpenAI(base_url="http://localhost:8001/v1",  api_key="vllm")
```

---

## Tool / Function Calling (vLLM)

vllm is started with OpenAI-compatible tool calling enabled:

```yaml
vllm_enable_tool_calling: true
vllm_tool_call_parser: "qwen4"     # Qwen4 chat format
vllm_reasoning_parser: "qwen4"     # thinking → reasoning field, content stays clean
```

> **The parser must match the model's chat format.** Qwen4 uses its own format →
> `qwen4`. Qwen3.5/3.6/3.8 use `qwen3_coder` + `qwen3`; `hermes` is only correct for
> the older dense Qwen3 models and Qwen2.5. A mismatched parser is the usual reason
> tool calls are returned as plain text instead of structured `tool_calls`.

Test it:

```bash
curl http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role":"user","content":"What is the weather in Berlin?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }],
    "tool_choice": "auto"
  }'
```

A working response contains `choices[0].message.tool_calls`, not a tool call
embedded in `content`. Verified for two parallel tool calls in the benchmark suite.

---

## Reboot After Driver Installation

If Ansible reports that a reboot is needed after NVIDIA driver installation:

```bash
sudo reboot

# Then continue the playbook (skip NVIDIA role)
ansible-playbook -i inventory.ini site.yml --skip-tags nvidia --ask-become-pass
```

---

## Logs & Diagnostics

```bash
# Ollama
journalctl -u ollama -f

# vLLM
journalctl -u vllm -f
# or directly:
tail -f /var/log/vllm/vllm.log

# Open WebUI
docker logs -f open-webui

# Live GPU utilization
nvtop
# or
watch -n1 nvidia-smi
```

---

## Other vLLM Models (fit in 32 GB with TP=2)

```yaml
# Qwen4-35B-A3B (default) — see above; needs vllm_runtime: docker for now
vllm_model: "philbert440/Qwen3.8-27B-W4A16-AWQ"  # ~19.5 GB dense 27B, venv vLLM ≥ 0.17,
                                                 # parsers qwen3_coder/qwen3, 262K context
vllm_model: "Qwen/Qwen3-14B-AWQ"                 # ~10 GB — faster, quantization: "awq_marlin"
```

> **Quantization flag:** compressed-tensors / FP8 checkpoints auto-detect →
> `vllm_quantization: "none"`. Only classic AWQ repos (`Qwen/Qwen3-*-AWQ`) need
> `"awq_marlin"`. A wrong flag breaks loading.

### Hermes harness config hint

Point Hermes at the vLLM endpoint as an OpenAI-compatible provider (example for
`~/.hermes/config.yaml`; key name is `api_base` or `base_url` depending on your
Hermes version):

```yaml
provider: openai-api
model: qwen4-35b-a3b                # = vllm_served_model_name
api_base: http://localhost:8001/v1  # or the LAN host, e.g. http://172.30.0.15:8001/v1
api_key: EMPTY                      # vllm_api_key is empty (no auth on LAN)
context_length: 213312              # served maximum — not 262144
```

Recommended request-side settings (Qwen4 model card): thinking mode
`temperature 1.0, top_p 0.95, top_k 20`; non-thinking `temperature 0.7, top_p 0.80,
top_k 20, presence_penalty 1.5`. Thinking is ON by default (`reasoning_effort: high`).
Per request, `"reasoning_effort"` accepts `xhigh`, `high`, `low` or `none`;
`"chat_template_kwargs": {"enable_thinking": false}` also turns it off. Lower effort
is not always faster end-to-end in multi-turn agentic work.
