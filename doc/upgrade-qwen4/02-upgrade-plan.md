# Upgrade plan: Qwen3.8-27B (W4A16) → Qwen4-35B-A3B on vLLM

Status: plan written 2026-12-04, before any change on the host. Deviations found during execution are recorded in `03-after-qwen4-characteristics.md` and in the article.

Outcome (added after execution): executed as planned except for the serving configuration in 3.3. The 262,144 context, utilisation 0.94 and batch 8192 did not fit. The deployed values are a 213,312-token context, a fixed KV cache of 1.6 GB per GPU (utilisation flag omitted), batch 4096, and the vision tower moved to host RAM. See `03-…md`, section 3.

## 1. Starting point (measured, see `01-before-qwen3.8-characteristics.md`)

- Host `inferencekoriander` (192.168.178.197, WireGuard 172.30.0.15): Ubuntu 24.04.4, kernel 6.18, Ryzen 9 9950X, 60 GiB RAM, 2× RTX 5060 Ti 16 GB (sm_120, PCIe, no P2P), driver 595.99.02 / CUDA 13.2.
- vLLM 0.22.0 in a Python venv (`/opt/vllm/env`), started by systemd (`vllm.service` → `/opt/vllm/start.sh`), port 8001, watchdog `vllm-watchdog.timer`.
- Model `philbert440/Qwen3.8-27B-W4A16-AWQ` (dense 27B, compressed-tensors W4A16), TP=2, 262,144 context, fp8 KV, prefix caching, `qwen3_coder` / `qwen3` parsers.
- Configuration drift: the running `start.sh` differs from the repository (`gpu-memory-utilization 0.97` instead of 0.95, `max-num-batched-tokens 8192` instead of 4096, no `--enforce-eager` → CUDA graphs on). The repository therefore does not describe what is running; the upgrade must bring both back in line.

## 2. Target model facts (from the model card / vLLM recipe, 2026-12-03/04)

- `Qwen/Qwen4-35B-A3B`: MoE, 35B total / 3B active, **plus a 20B-parameter n-gram embedding table ("PLE"/engram) and a 2B MTP module**; 40 layers = 10 × (3 × Gated DeltaNet + 1 × Qwen Sparse Attention), 256 experts (8 routed + 1 shared), 4-branch hyper-connections, native 1,048,576-token context, vision encoder. Architecture `Qwen4MoeForConditionalGeneration`.
- Official checkpoints: BF16 (113.7 GB) and FP8 (60.2 GB, of which 39.7 GB GPU-resident + 20.5 GB n-gram table in host RAM). **Neither fits 2 × 16 GB VRAM.**
- vLLM support (`Qwen4MoeForConditionalGeneration`, `qwen4` reasoning/tool parsers) was merged on 2026-12-04 (vllm-project/vllm#71659). The newest PyPI release (0.34.0, 2026-11-16) predates it. The supported way to run it today is the Docker image `vllm/vllm-openai:qwen4`.
- Recommended sampling: thinking `temperature=1.0, top_p=0.95, top_k=20`; non-thinking `0.7 / 0.8 / 20, presence_penalty=1.5`. Thinking control via `reasoning_effort` (`xhigh|high|low|none`), default `high`.

## 3. Decisions

### 3.1 Checkpoint

| Candidate | Size | Per-GPU weights at TP=2 | Verdict |
|---|---|---|---|
| Qwen/Qwen4-35B-A3B-FP8 (official) | 60.2 GB | ~19.9 GB | does not fit 16 GB cards |
| RadixArk/Qwen4-35B-A3B-NVFP4 (experts NVFP4 W4A4, rest BF16, FP8 PLE) | 46.9 GB | ~13.2 GiB | fits barely; validated on one RTX 5090 at 32K context; card targets SGLang. **Fallback B.** |
| **Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE** (experts INT4 W4A16 g32, FP8 PLE byte-identical to Qwen's FP8 release, rest BF16) | 45.8 GB | 12.0 GiB (stated) | validated with vLLM `qwen4` image, TP=2, NCCL P2P disabled, on 2× RTX 3090; PLE read from NVMe (`--engram-config.disk_offload`). **Chosen.** |

Pinned revision: `ee8dacf40c7a45f43a4ede1843499e99cbfb09b1`.

Reasons: W4A16/Marlin is the same kernel family that already runs the current model on this box; the PLE table stays on disk (RAM is not a constraint); the published setup (TP=2 without P2P, 2 consumer cards) is the closest match to ours. Caveat: it is a community, data-free RTN quantization from day 0 (no calibration); its author reports mean NLL 0.979 vs 0.987 for Qwen's FP8 and 92.7 % top-1 agreement.

### 3.2 Inference engine

Run vLLM from the pinned `vllm/vllm-openai:qwen4` image (digest recorded at pull time), still supervised by the existing `vllm.service` so the watchdog, port 8001 and the log file stay as they are. The venv (vLLM 0.22.0) stays installed for rollback and for when a PyPI release with Qwen4 support appears.

### 3.3 Serving configuration (initial)

| Setting | Qwen3.8 (now) | Qwen4 (planned) | Why |
|---|---|---|---|
| model | philbert440/Qwen3.8-27B-W4A16-AWQ | Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE @ ee8dacf | see 3.1 |
| runtime | venv vLLM 0.22.0 | docker `vllm/vllm-openai:qwen4` | no release with Qwen4 |
| tensor parallel | 2 | 2 | 12 GiB weights per card |
| max-model-len | 262,144 | 262,144 (1M native, KV budget decides) | keep client contract; raise later if KV allows |
| kv-cache-dtype | fp8 | fp8 | NVFP4 KV path is SM100/SM89/SM90 only; fp8 reported working on consumer cards |
| gpu-memory-utilization | 0.97 (live) | 0.94 | 16 GB cards, headroom for MTP/graph buffers |
| speculative decoding | off | MTP, 1 draft token | measured best on 2× 3090 (MTP=3 slower there) |
| parsers | qwen3_coder / qwen3 | qwen4 / qwen4 | new chat format |
| trust-remote-code | no | yes | Qwen4 tokenizer/processor |
| engram (PLE) | – | `--engram-config.disk_offload true` | 20.5 GB table on NVMe instead of RAM |
| custom all-reduce | auto (disabled, no P2P) | `--disable-custom-all-reduce` | explicit, no P2P |
| NCCL | P2P_DISABLE=1 | P2P_DISABLE=1, CUMEM_ENABLE=0 | as in the validated 2-card setup |
| attention backend env | TRITON_ATTN, FlashInfer sampler off | image defaults | image ships its own kernels; re-add env only if needed |
| max-num-seqs / batched tokens | 4 / 8192 | 4 / 8192 | unchanged workload profile |

## 4. Steps

1. **Baseline** (done before any change): `benchmark/collect.sh` + `benchmark/bench.py` against the running Qwen3.8 → `benchmark/results/before_*`, summary in `01-…md`.
2. **Pre-fetch** while the old model keeps serving: `docker pull vllm/vllm-openai:qwen4`; `hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE --revision ee8dacf…` into `/opt/vllm/hf_cache`. Check disk (≈46 GB weights + image).
3. **Ansible** (repo): add `vllm_runtime: venv|docker`, `vllm_docker_image`, `vllm_model_revision`, `vllm_trust_remote_code`, `vllm_extra_args`, `vllm_engram_disk_offload`; branch `vllm_start.sh.j2` to `exec docker run --rm --name vllm …` in the foreground (systemd keeps supervising; `ExecStop` → `docker stop`); switch `group_vars/all.yml` to Qwen4; keep the old values as a commented rollback block. Fold the live drift (0.97, 8192, no enforce-eager) into an explicit decision. `ansible-playbook --syntax-check` and a template render check.
4. **Smoke test before the switch**: stop `vllm.service` (watchdog pauses only when the unit is disabled → disable it for the test window), start the container by hand with the planned flags, read the start-up log (weights per GPU, KV cache tokens, max concurrency), one chat request with and without thinking, one tool call. If it fails: adjust (utilization, max-model-len, MTP off, attention backend), or switch to fallback B.
5. **Deploy** with the playbook (`--tags vllm` or full run), re-enable the unit, wait for `/v1/models`, check the watchdog log.
6. **After measurement**: same `collect.sh` + `bench.py` (identical prompts; thinking control via `chat_template_kwargs.enable_thinking=false` — the card states it is equivalent to `reasoning_effort` off; verified on the first run) → `benchmark/results/after_*`, summary in `03-…md`.
7. **Clients**: Open WebUI / agent harnesses must use the new served model name and `reasoning_effort` instead of `enable_thinking`; adjust sampling defaults.
8. **Clean-up** (only after a successful soak period, with the user's go-ahead): remove old caches that are no longer referenced (Qwen3-32B-AWQ, Qwen3.6-*), keep Qwen3.8 for rollback.

## 5. Rollback

`vllm_runtime: venv` + previous `vllm_model`/parsers in `group_vars/all.yml` → playbook → the old venv and the Qwen3.8 weights are untouched. Time to roll back ≈ model load time (< 2 min).

## 6. Risks

- **sm_120 + TP=2 with the Qwen4 code path is not publicly validated.** vllm#62118 reports deadlocks of the predecessor code path (`qwen4_exp`, Qwen3.8-Flash-Next) on SM120 with TP=2 and P2P disabled (vLLM 0.31). The public Qwen4 data points are 1× RTX 5090 (SM120, single GPU) and 2× RTX 3090 (SM86, TP=2). Mitigation: smoke test before the switch; fallback = fallback B on TP=2, then RadixArk NVFP4 with reduced context.
- **Memory headroom**: 16 GB cards minus 12 GiB weights leave ~2–3 GiB for KV cache, MTP buffers, activations and CUDA graphs. The 262K context may have to come down (`--max-model-len auto`).
- **Day-0 software**: the `qwen4` image is a moving tag on an unreleased commit; parser/tokenizer bugs are being fixed daily (e.g. vllm#71944, CRLF in tool-call arguments). Pin the digest.
- **Quantization quality**: data-free INT4 RTN of the experts; no independent evaluation exists yet. Our functional suite is small and only detects gross regressions.
- **Download over Wi-Fi** (~6 MB/s measured): ≈2 h for weights + image.
