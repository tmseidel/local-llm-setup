# After the upgrade: Qwen4-35B-A3B (INT4 experts) on vLLM `qwen4` image

Recorded 2026-12-04, 23:21–23:34 UTC, on the same host and with the same scripts as the baseline (`01-before-qwen3.8-characteristics.md`). Raw data: `benchmark/results/after_characteristics.txt`, `after_bench.json`, `after_bench.log`, and the MTP ablation `after_bench_nomtp.json`.

## 1. Hardware

Unchanged (2 × RTX 5060 Ti 16 GB, sm_120, PCIe without P2P, driver 595.99.02, Ryzen 9 9950X, 60 GiB RAM). Under load both GPUs link at PCIe Gen 5 × 8.

## 2. Software and configuration

| Item | Before | After |
|---|---|---|
| Runtime | pip venv, vLLM 0.22.0 | Docker `vllm/vllm-openai:qwen4@sha256:63a160da…` (vLLM main `f247de72b`, image built 2026-12-03); venv kept for rollback |
| PyTorch / CUDA | 2.11.0+cu130 | 2.14.0+cu132 |
| Transformers / compressed-tensors / Triton / FlashInfer | 5.10.1 / 0.15.0.1 / 3.6.0 / sampler disabled | 5.24.1 / 0.20.1 / 3.8.0 / 0.7.6 (sm120 JIT cache included) |
| Model | philbert440/Qwen3.8-27B-W4A16-AWQ (dense 27B) | Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE @ `ee8dacf` (MoE 35B/3B active + 20B n-gram table + MTP) |
| Quantization | all linear layers INT4 g128 | routed experts INT4 g32 (data-free RTN); n-gram table FP8; attention, GDN, shared experts, embeddings, vision BF16 |
| Weights on disk | 19 GB | 43 GiB (45.8 GB), of which 20.5 GB n-gram table |
| Served name | `Qwen3.8-27B-W4A16-AWQ` | `qwen4-35b-a3b` |
| Parsers | `qwen3_coder` / `qwen3` | `qwen4` / `qwen4` |
| Context served | 262,144 | **213,312** (native: 1,048,576) |
| Speculative decoding | off | MTP, 1 draft token |
| CUDA graphs | on (drift vs. repo) | on (now also in the repo) |
| KV cache | fp8, sized by `gpu-memory-utilization 0.97` | fp8, fixed `--kv-cache-memory-bytes 1.6e9` per GPU, utilisation flag omitted |
| Prefill batch | 8192 | 4096 |
| Other | – | n-gram table read from NVMe (`--engram-config.disk_offload`), vision tower in host RAM via UVA (`--cpu-offload-params visual`), `--disable-custom-all-reduce`, `--disable-flashinfer-autotune`, `--limit-mm-per-prompt image:4,video:0`, `--trust-remote-code`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `NCCL_CUMEM_ENABLE=0` |

The complete rendered command is in `after_characteristics.txt`; the source of truth is now `ansible/group_vars/all.yml` (repo and host agree again).

## 3. Start-up characteristics

| Item | Before | After |
|---|---:|---:|
| Weights per GPU | 9.0 GiB | 11.93 GiB (12.37 GiB before moving 0.42 GiB of vision tower to host RAM) |
| Attention block size | 1,568 tokens | 2,112 tokens |
| KV memory per GPU | 4.38 GiB | 1.49 GiB |
| KV capacity | 274,196 tokens | 215,119 tokens |
| Max. concurrency at full context | 1.05 | 1.01 |
| CUDA graph memory | 0.06 GiB | 0.24 GiB |
| Engine init | 21.7 s | 145.7 s (JIT warmup of Qwen4 kernels) |
| Process start → API ready | ~93 s | ~173 s |
| VRAM at idle / peak under benchmark | 14,424 / 15,792 MiB | 14,936 / 15,732 MiB |
| Host RSS (workers) | ~3.3 GB each | ~5.0 GB each; n-gram table lives in the page cache (buff/cache grew to ~48 GB, still 46 GB "available") |
| Image size | – | 35 GB on disk (9.7 GB compressed) |

### How the memory budget was found (smoke tests, chronological)

| # | Configuration (all TP=2, fp8 KV, MTP=1 unless noted) | Result |
|---|---|---|
| 1 | util 0.94, 262k, batch 8192 | 0.16 GiB left for KV — fail |
| 2 | util 0.97, batch 4096 | 0.96 GiB KV, max 126,720 tokens — fail at 262k |
| 3 | MTP off | 1.35 GiB — fail at 262k |
| 4 | text-only (`--language-model-only`) | profile OK, but CUDA graphs + warmup left 0 blocks |
| 5–7 | util 0.99, eager mode, smaller CUDA-graph sizes, `max-model-len auto` | "Cannot auto-fit … not even a single token" |
| 8–10 | utilisation unset (extensible KV cache), batch 2304, image limit 1, expandable segments | 0–16 KV blocks after warmup |
| 11 | + vision tower to host RAM via UVA | still 1–2 blocks; vLLM log suggests `--kv-cache-memory=1.65 GiB` |
| 12 | + `--kv-cache-memory-bytes 1.6e9` | **runs: 215,119-token pool, 213,312 max length** |

The default "extensible KV cache" of this vLLM build sizes the cache after warmup and reserves room for PyTorch's allocator growth; on a 16 GB card with 12 GiB of weights this reserve leaves nothing. Fixing the KV size explicitly (the profiler-based path) is what made the model fit. The trade-off is that vLLM no longer protects against an out-of-memory error under unusual activation peaks; the full benchmark (30k-token prompts, 4 parallel streams, images) ran without one.

## 4. Benchmark (same method as before)

### 4.1 Performance

| Metric | Qwen3.8-27B | Qwen4, MTP off (ablation) | **Qwen4, MTP 1 (deployed)** | Deployed / before |
|---|---:|---:|---:|---:|
| Decode, 1 stream (tok/s, median of 3) | 45.3 | 101.5 | **143.8** | 3.2× |
| TTFT, short prompt (s) | 0.06 | 0.04 | 0.04 | |
| GPU power during decode (W, both GPUs) | 266 | 237 | 216 | 0.81× |
| Energy per token, single stream (J) | 5.9 | 2.3 | **1.5** | 0.25× |
| Prefill ~8k cold (tok/s) | 1,448 | 5,250 | 4,843 | 3.3× |
| TTFT ~8k cold / cached (s) | 5.2 / 0.88 | 1.5 / 0.2 | 1.6 / 0.2 | |
| Prefill ~30k cold (tok/s) | 1,272 | 6,145 | 5,992 | 4.7× |
| TTFT ~30k cold / cached (s) | 22.0 / 1.29 | 4.6 / 0.1 | 4.7 / 0.1 | |
| Aggregate, 1 / 2 / 4 streams (tok/s) | 45 / 84 / 161 | 100 / 171 / 317 | 129 / 246 / 355 | 2.9× / 2.9× / 2.2× |
| Per-stream decode at 4 streams (tok/s) | 40.6 | 80.2 | 101.1 | 2.5× |
| Max VRAM per GPU (MiB) | 15,792 | 15,218 | 15,732 | |

MTP statistics over the whole after-run (performance + functional parts): 15,497 drafted tokens, 13,129 accepted (**84.7 %**). The greedy performance part favours speculation; the gain at temperature 1.0 is likely somewhat lower (not measured separately). The MTP benefit shrinks with concurrency (1.42× at 1 stream, 1.12× at 4 streams) because the GPU becomes compute-bound.

### 4.2 Function (thinking on, model-card sampling, 3 repetitions)

| Task | Qwen3.8 pass | Qwen3.8 median tokens / latency | Qwen4 pass | Qwen4 median tokens / latency |
|---|---:|---:|---:|---:|
| coding (unit tests) | 3/3 | 1,798 / 40.4 s | 3/3 | 804 / 5.4 s |
| maths (exact answer) | 3/3 | 12,673 / 286.4 s | 3/3 | 4,734 / 31.8 s |
| logic puzzle | 3/3 | 935 / 21.0 s | 3/3 | 963 / 6.8 s |
| tool calling | 3/3 | 160 / 3.9 s | 3/3 | 102 / 0.7 s |
| JSON-schema extraction | 3/3 | 1,871 / 42.0 s | 3/3 | 917 / 6.3 s |
| needle in ~28k tokens | 3/3 | 12 / 20.6 s | 3/3 | 12 / 4.4 s |
| **total** | **18/18** | | **18/18** | |

Both models solve every task, so this suite does not discriminate quality (ceiling effect). What it shows is cost: Qwen4 reaches the same verified answers with 2.7× fewer tokens on the maths task and ~2× fewer on coding and extraction; combined with the faster decode, end-to-end latency drops 5–9×.

### 4.3 Additional checks

- Thinking control: `chat_template_kwargs.enable_thinking=false` and `reasoning_effort="none"` both suppress reasoning; `reasoning_effort="low"` produced 12 characters of reasoning on a trivial question.
- Vision (synthetic two-colour image) answered correctly in 0.8 s with the vision tower in host RAM.
- No Xid errors in the kernel log during the after-run (one observation window of ~15 min; the old setup had six crashes in nine days, so this is not yet evidence of stability).

## 5. Known gaps and follow-ups

- **Context shrank** from 262,144 to 213,312 tokens; clients configured for 262k (e.g. agent harness `context_length`) must be lowered.
- **Start-up** takes ~3 min instead of ~1.5 min; the watchdog tolerance (10 × 30 s) still covers it.
- **Ansible handlers** restart the service once more after the health check passes (two extra restarts during the deploy). Pre-existing role behaviour, harmless but wasteful.
- **Day-0 stack**: unreleased vLLM image, community quantization without calibration, no independent quality evaluation. Re-evaluate when vLLM ships a release with Qwen4 (then `vllm_runtime: venv`) and when calibrated INT4 checkpoints appear.
- Old model caches (Qwen3-32B-AWQ, Qwen3.6-*) are still on disk (~52 GB); Qwen3.8 is kept for rollback.
