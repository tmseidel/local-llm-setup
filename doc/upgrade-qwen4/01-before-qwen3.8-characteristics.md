# Baseline before the upgrade: Qwen3.8-27B (W4A16) on vLLM 0.22.0

Recorded 2026-12-04, 20:33–21:13 UTC, on the production host while it served no other traffic. Raw data: `benchmark/results/before_characteristics.txt`, `before_bench.json`, `before_bench.log`, and the aborted first run `before_bench_run1_crashed.*`. Method: `benchmark/bench.py` (identical script for the after-measurement), run on the host against `localhost:8001` so that the Wi-Fi link does not enter the numbers.

## 1. Hardware and platform

| Item | Value |
|---|---|
| Host | `inferencekoriander`, Ubuntu 24.04.4 LTS, kernel 6.18.34 |
| CPU / RAM | AMD Ryzen 9 9950X (16C/32T), 60 GiB usable RAM, 7 GiB swap |
| GPUs | 2 × NVIDIA GeForce RTX 5060 Ti, 16,311 MiB each, compute capability 12.0 (Blackwell, sm_120), 180 W power limit each |
| GPU interconnect | PCIe only, topology `PHB` (through the host bridge), no NVLink, NCCL P2P disabled |
| Driver / CUDA | 595.99.02 / CUDA 13.2 (driver API) |
| Disk | NVMe, 960 GB, 756 GB free |
| Network | Wi-Fi (`wlp10s0`) + WireGuard (`wg0`, 172.30.0.15) |

## 2. Software and configuration

| Item | Value |
|---|---|
| vLLM | 0.22.0 (pip, venv `/opt/vllm/env`), V1 engine |
| PyTorch / CUDA runtime | 2.11.0+cu130 |
| Transformers / compressed-tensors / Triton | 5.10.1 / 0.15.0.1 / 3.6.0 |
| Process model | systemd `vllm.service` → `/opt/vllm/start.sh` (User `tom`), `vllm-watchdog.timer` (30 s health check, restart after 10 failures) |
| Model | `philbert440/Qwen3.8-27B-W4A16-AWQ` — dense 27B hybrid (48 Gated DeltaNet + 16 full-attention layers), vision-language, compressed-tensors W4A16 (INT4, group 128, asymmetric), BF16 vision tower |
| Weights on disk | 19 GB |
| Served name | `Qwen3.8-27B-W4A16-AWQ` |

Effective launch arguments (from the running `start.sh` and the start-up log):

```
vllm serve philbert440/Qwen3.8-27B-W4A16-AWQ --host 0.0.0.0 --port 8001
  --enable-prefix-caching --enable-chunked-prefill
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
  --gpu-memory-utilization 0.97 --max-model-len 262144 --kv-cache-dtype fp8
  --max-num-seqs 4 --max-num-batched-tokens 8192 --tensor-parallel-size 2
  --served-model-name Qwen3.8-27B-W4A16-AWQ
env: NCCL_P2P_DISABLE=1, VLLM_ATTENTION_BACKEND=TRITON_ATTN (ignored by 0.22: "Unknown vLLM environment variable"), VLLM_USE_FLASHINFER_SAMPLER=0
```

**Configuration drift.** The repository (`ansible/group_vars/all.yml`) specifies `gpu_memory_utilization 0.95`, `max_num_batched_tokens 4096` and `enforce_eager: true` (CUDA graphs off, with the comment that CUDA graphs plus TP over PCIe cause deadlocks). The host runs 0.97, 8192 and **CUDA graphs on** (the start script was rewritten on 2026-09-07; no commit corresponds to it). In addition, `VLLM_ATTENTION_BACKEND` is no longer honoured by vLLM 0.22.

## 3. Start-up characteristics (log of the last start, 19:18:40 UTC)

| Item | Value |
|---|---|
| Weights loaded per GPU | 9.0 GiB, 2.9 s (from page cache) |
| torch.compile (cached) | 9.8 s |
| CUDA graphs | PIECEWISE 4 sizes, FULL 3 sizes, 0.06 GiB |
| Attention block size | 1,568 tokens (aligned to the Mamba/GDN state page) |
| KV cache available | 4.38 GiB per GPU (fp8) |
| KV capacity | 274,196 tokens → max. concurrency at 262,144 tokens: 1.05 |
| Engine init | 21.7 s; API ready ~93 s after process start |
| VRAM at idle | 14,424 MiB per GPU |
| Host RSS | ~3.3 GB per TP worker, 2.2 GB API server, 1.5 GB engine core |
| Generation defaults | taken from the model's `generation_config.json`: temperature 1.0, top_k 20, top_p 0.95 |

## 4. Benchmark

### 4.1 Method

- **Performance** (greedy, thinking off via `chat_template_kwargs.enable_thinking=false`, fixed output length via `ignore_eos`): one warm-up request; single-stream decode 3 × 1,024 tokens; prefill with unique ~8k and ~30k-token prompts (2 cold runs each) plus an identical repeat to measure a prefix-cache hit; 1/2/4 parallel streams × 512 tokens. Decode speed = (completion tokens − 1) / (time last token − time first token). GPU power, memory and utilisation sampled with `nvidia-smi` every 0.5 s.
- **Function** (thinking on, model-card sampling temperature 1.0 / top_p 0.95 / top_k 20, max 16,384 tokens, 3 repetitions): (1) coding — two functions, checked by 10 hidden unit tests; (2) maths — number of pairs (a, b) ≤ 100 with a·b a perfect square (answer 310, brute-forced); (3) logic — 5-house puzzle with a unique solution (David, house 4, verified by exhaustive search); (4) tool calling — two tools, both calls with correct arguments required; (5) JSON-schema extraction from a short e-mail (7 field checks); (6) needle retrieval in a ~28k-token haystack (thinking off).
- The suite is a functional smoke test with 18 graded runs. It detects gross regressions; it cannot resolve small quality differences.

### 4.2 Performance

| Metric | Qwen3.8-27B W4A16 |
|---|---:|
| Decode, 1 stream (tok/s, median of 3; spread 45.27–45.32) | 45.3 |
| TTFT, short prompt (s) | 0.06 |
| GPU power during decode (W, both GPUs) | 266 (GPU utilisation 99 %) |
| Prefill ~8k tokens, cold (tok/s) | 1,448 |
| TTFT ~8k cold / prefix-cache hit (s) | 5.2 / 0.88 |
| Prefill ~30k tokens, cold (tok/s) | 1,272 |
| TTFT ~30k cold / prefix-cache hit (s) | 22.0 / 1.29 |
| Aggregate throughput, 1 / 2 / 4 parallel streams (tok/s) | 45.2 / 84.3 / 161.0 |
| Per-stream decode at 1 / 2 / 4 parallel (tok/s) | 45.3 / 42.3 / 40.6 |
| Max VRAM used per GPU (MiB) | 15,792 of 16,311 |
| Energy per generated token, single stream (J/token) | ≈ 5.9 (266 W / 45.3 tok/s) |

The numbers of the aborted first run agree within 0.1 % (decode 45.32 tok/s, 30k prefill 1,272 tok/s).

### 4.3 Function

| Task | Pass | Median completion tokens | Median latency (s) |
|---|---:|---:|---:|
| coding (unit tests) | 3/3 | 1,798 | 40.4 |
| maths (exact answer) | 3/3 | 12,673 | 286.4 |
| logic puzzle | 3/3 | 935 | 21.0 |
| tool calling (2 parallel calls) | 3/3 | 160 | 3.9 |
| JSON-schema extraction | 3/3 | 1,871 | 42.0 |
| needle in ~28k tokens | 3/3 | 12 | 20.6 |
| **total** | **18/18** | | |

Token use varied strongly between repetitions (maths 12,455–15,793 tokens; JSON extraction 907–4,988; coding 1,183–4,320 including the crashed run).

### 4.4 Stability incident during the baseline

The first benchmark run aborted after 6 minutes: during the second thinking-mode request (maths, 169 s into generation) TP rank 1 failed with `CUDA error: unspecified launch failure`; the kernel log shows `NVRM: Xid 13, Graphics Exception` on GPU 1 (PCI 03:00) at the same second. The engine shut down, systemd did not restart it (clean exit), and the watchdog restarted the service after its 10-failure threshold (~5 min). The vLLM log contains the same error six times since 2026-11-26 (four times on 26 November, at 18:02 and at 20:39 on 4 December). The cause is not determined; candidates are the CUDA-graph path that the repository had deliberately disabled, a driver/kernel issue on sm_120, or the GPU itself. The second, complete run (reported above) ran without errors.

## 5. Summary of the baseline

The dense 27B model decodes at ~45 tok/s per stream and scales almost linearly to 4 streams (161 tok/s); prefill runs at ~1.3–1.4k tok/s; the 262k context fits exactly one full-length sequence. All 18 functional checks pass, but thinking is verbose (12–16k tokens for the maths task ≈ 5 min). The deployment is not reproducible from the repository (drift) and shows an intermittent Xid 13 crash.
