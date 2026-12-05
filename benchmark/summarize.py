#!/usr/bin/env python3
"""Renders bench.py result files as Markdown tables (one or two files side by side).

usage: summarize.py before.json [after.json]
"""
import json
import sys


def load(p):
    return json.load(open(p))


def g(d, *path, default=None):
    for k in path:
        if d is None:
            return default
        d = d.get(k) if isinstance(d, dict) else None
    return default if d is None else d


def fmt(v, nd=1):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:,.{nd}f}"
    return f"{v:,}" if isinstance(v, int) else str(v)


def perf_rows(r):
    p = r.get("perf", {})
    rows = [
        ("Decode, 1 stream, 1024 tok (tok/s, median)", g(p, "decode_single", "decode_tok_s", "median")),
        ("TTFT short prompt (s, median)", g(p, "decode_single", "ttft_s", "median")),
        ("GPU power during decode (W, both GPUs, mean)", g(p, "decode_single", "gpu", "power_total_w_mean")),
        ("Prefill ~8k tokens, cold (tok/s, mean)", g(p, "prefill_8000", "prefill_tok_s", "mean")),
        ("TTFT ~8k cold (s, mean)", g(p, "prefill_8000", "ttft_cold_s", "mean")),
        ("TTFT ~8k prefix-cache hit (s)", g(p, "prefill_8000", "ttft_cached_s")),
        ("Prefill ~30k tokens, cold (tok/s, mean)", g(p, "prefill_30000", "prefill_tok_s", "mean")),
        ("TTFT ~30k cold (s, mean)", g(p, "prefill_30000", "ttft_cold_s", "mean")),
        ("TTFT ~30k prefix-cache hit (s)", g(p, "prefill_30000", "ttft_cached_s")),
    ]
    for n in (1, 2, 4):
        rows.append((f"Aggregate throughput, {n} parallel x 512 tok (tok/s)", g(p, f"concurrency_{n}", "aggregate_tok_s")))
        rows.append((f"  per-stream decode at {n} parallel (tok/s, mean)",
                     g(p, f"concurrency_{n}", "per_stream_decode_tok_s", "mean")))
    rows.append(("Max VRAM used per GPU during run (MiB)",
                 max([g(p, k, "gpu", "mem_used_mib_max_per_gpu") or 0 for k in p] or [0]) or None))
    return rows


def quality_rows(r):
    q = r.get("quality", {})
    s = q.get("summary", {})
    rows = []
    for t in ("coding", "math", "logic", "tool_call", "json_extract", "needle_28k"):
        if t not in s:
            continue
        x = s[t]
        err = f", {x['server_errors']} server error(s)" if x.get("server_errors") else ""
        rows.append((t, f"{x['pass']}/{x['n']}{err}", g(x, "completion_tokens", "median"), g(x, "latency_s", "median")))
    rows.append(("total", f"{q.get('total_pass')}/{q.get('total')}", None, None))
    return rows


def main():
    rs = [load(p) for p in sys.argv[1:]]
    labels = [r["label"] for r in rs]
    print("| Metric | " + " | ".join(labels) + " |")
    print("|---|" + "---:|" * len(rs))
    rows = [perf_rows(r) for r in rs]
    for i, (name, _) in enumerate(rows[0]):
        print(f"| {name} | " + " | ".join(fmt(rr[i][1]) for rr in rows) + " |")
    print()
    print("| Task | " + " | ".join(f"{lab}: pass | median tokens | median latency (s)" for lab in labels) + " |")
    print("|---|" + "---:|---:|---:|" * len(rs))
    qs = [quality_rows(r) for r in rs]
    for i, row in enumerate(qs[0]):
        cells = []
        for q in qs:
            m = next((x for x in q if x[0] == row[0]), None)
            cells += [m[1], fmt(m[2], 0), fmt(m[3])] if m else ["–", "–", "–"]
        print(f"| {row[0]} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
