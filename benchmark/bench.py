#!/usr/bin/env python3
"""
Reproducible benchmark for the local vLLM endpoint (OpenAI-compatible API).

Stdlib only, so it runs unchanged on the inference host against localhost
(no Wi-Fi latency in the numbers). The same script and the same prompts are
used before and after a model change so the two result files are comparable.

Two parts:
  perf    -- latency/throughput: decode speed, prefill speed, prefix-cache hit,
             concurrency scaling, GPU power/memory sampled via nvidia-smi.
             Greedy decoding, thinking off, fixed output length (ignore_eos).
  quality -- a small functional task suite with automatically checked answers
             (coding with unit tests, exact-answer maths, logic, tool calling,
             JSON schema extraction, long-context retrieval). Thinking ON with
             the model card's recommended sampling, N repeats per task.

Usage:
  python3 bench.py --base http://localhost:8001/v1 --label qwen3.8 \
      --out results.json [--parts perf,quality] [--repeats 3]
"""
import argparse
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

# ----------------------------------------------------------------- HTTP utils


def http_json(url, payload=None, timeout=1800):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def stream_chat(base, payload, timeout=3600):
    """Streams a chat completion; returns timings, text, reasoning and usage."""
    payload = dict(payload)
    payload["stream"] = True
    payload["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None          # first token of any kind (reasoning or content)
    t_first_content = None
    t_last = None
    content, reasoning = [], []
    tool_calls = {}
    usage = None
    finish = None
    chunks_with_tokens = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                got = False
                rc = d.get("reasoning_content") or d.get("reasoning")
                if rc:
                    reasoning.append(rc)
                    got = True
                if d.get("content"):
                    content.append(d["content"])
                    got = True
                    if t_first_content is None:
                        t_first_content = time.perf_counter()
                for tc in d.get("tool_calls") or []:
                    got = True
                    slot = tool_calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]
                if got:
                    now = time.perf_counter()
                    chunks_with_tokens += 1
                    if t_first is None:
                        t_first = now
                    t_last = now
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    t_end = time.perf_counter()
    return {
        "t_total": t_end - t0,
        "ttft": (t_first - t0) if t_first else None,
        "t_first_content": (t_first_content - t0) if t_first_content else None,
        "t_gen": (t_last - t_first) if (t_first and t_last) else None,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls)],
        "usage": usage,
        "finish": finish,
        "chunks": chunks_with_tokens,
    }


# --------------------------------------------------------------- GPU sampler


class GpuSampler:
    """Samples power draw, memory and utilisation of all GPUs every 0.5 s."""

    def __init__(self, interval=0.5):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._t = None

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index,power.draw,memory.used,utilization.gpu",
                     "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
                row = []
                for line in out.strip().splitlines():
                    i, p, m, u = [x.strip() for x in line.split(",")]
                    row.append((int(i), float(p), float(m), float(u)))
                self.samples.append(row)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()

    def summary(self):
        if not self.samples:
            return None
        busy = [s for s in self.samples if sum(g[3] for g in s) > 20] or self.samples
        total_power = [sum(g[1] for g in s) for s in busy]
        mem = [max(g[2] for g in s) for s in self.samples]
        return {
            "samples": len(self.samples),
            "busy_samples": len(busy),
            "power_total_w_mean": round(statistics.mean(total_power), 1),
            "power_total_w_max": round(max(total_power), 1),
            "mem_used_mib_max_per_gpu": max(mem),
            "util_mean_pct": round(statistics.mean(sum(g[3] for g in s) / len(s) for s in busy), 1),
        }


# ---------------------------------------------------------------- utilities

FILLER_TOPICS = [
    "the history of the printing press", "photosynthesis in C4 plants", "the Roman road network",
    "the design of suspension bridges", "medieval monastic libraries", "plate tectonics",
    "the economics of shipping containers", "the invention of the telegraph", "coral reef ecology",
    "the development of double-entry bookkeeping", "glacier dynamics", "the Silk Road trade",
]


def filler_text(approx_tokens, seed):
    """Deterministic, non-repetitive English-like filler (≈1.3 tokens/word)."""
    rnd = random.Random(seed)
    words = ("system process river market signal theory record method structure growth pattern "
             "network value energy layer border season harbor engine archive model surface balance "
             "current measure origin factor region custom shelter journey ledger crystal").split()
    parts = []
    n_words = int(approx_tokens / 1.35)
    count = 0
    while count < n_words:
        topic = rnd.choice(FILLER_TOPICS)
        sent_len = rnd.randint(12, 26)
        sent = " ".join(rnd.choice(words) for _ in range(sent_len))
        parts.append(f"Regarding {topic}, the {sent}.")
        count += sent_len + 3
    return " ".join(parts)


def pct(values, q):
    v = sorted(values)
    k = (len(v) - 1) * q
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def agg(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"mean": round(statistics.mean(values), 3), "median": round(statistics.median(values), 3),
            "min": round(min(values), 3), "max": round(max(values), 3), "n": len(values)}


# ------------------------------------------------------------------- perf


def perf_suite(base, model, think_off, log):
    res = {}
    greedy = {"temperature": 0.0, "top_p": 1.0}

    def req(messages, max_tokens, ignore_eos=True, extra=None):
        p = {"model": model, "messages": messages, "max_tokens": max_tokens, **greedy, **think_off}
        if ignore_eos:
            p["ignore_eos"] = True
            p["min_tokens"] = max_tokens
        if extra:
            p.update(extra)
        return stream_chat(base, p)

    # warm-up (compiles/warms kernels; excluded from results)
    log("perf: warm-up")
    req([{"role": "user", "content": "Say hello."}], 32)

    # 1) single-stream decode: short prompt, 1024 output tokens, 3 runs
    log("perf: single-stream decode (3 x 1024 tokens)")
    runs = []
    with GpuSampler() as gs:
        for i in range(3):
            r = req([{"role": "user", "content":
                      f"[run {i}-{random.random():.6f}] Explain in depth how TCP congestion control works "
                      "(slow start, congestion avoidance, fast retransmit, fast recovery, CUBIC, BBR)."}], 1024)
            ct = r["usage"]["completion_tokens"]
            runs.append({"ttft_s": r["ttft"], "completion_tokens": ct,
                         "decode_tok_s": (ct - 1) / r["t_gen"] if r["t_gen"] else None,
                         "e2e_tok_s": ct / r["t_total"]})
    res["decode_single"] = {"runs": runs, "decode_tok_s": agg([x["decode_tok_s"] for x in runs]),
                            "ttft_s": agg([x["ttft_s"] for x in runs]), "gpu": gs.summary()}

    # 2) prefill: long unique prompts (no prefix-cache hit), then an exact repeat (cache hit)
    for target in (8000, 30000):
        log(f"perf: prefill ~{target} tokens (2 cold + 1 cached)")
        cold = []
        doc = None
        with GpuSampler() as gs:
            for i in range(2):
                doc = filler_text(target, seed=f"{target}-{i}-{time.time()}")
                msg = [{"role": "user", "content": doc + "\n\nIn one sentence: which topics were mentioned?"}]
                r = req(msg, 64)
                pt = r["usage"]["prompt_tokens"]
                cold.append({"prompt_tokens": pt, "ttft_s": r["ttft"], "prefill_tok_s": pt / r["ttft"]})
        # cached repeat of the last prompt
        r = req(msg, 64)
        res[f"prefill_{target}"] = {
            "cold": cold, "prefill_tok_s": agg([c["prefill_tok_s"] for c in cold]),
            "ttft_cold_s": agg([c["ttft_s"] for c in cold]),
            "ttft_cached_s": r["ttft"], "gpu": gs.summary()}

    # 3) concurrency scaling: N parallel streams x 512 tokens
    for n in (1, 2, 4):
        log(f"perf: concurrency {n} x 512 tokens")
        out = [None] * n

        def worker(k):
            out[k] = req([{"role": "user", "content":
                           f"[c{n}-{k}-{random.random():.6f}] Write a long, detailed essay about the history "
                           "of mechanical clocks."}], 512)

        with GpuSampler() as gs:
            t0 = time.perf_counter()
            th = [threading.Thread(target=worker, args=(k,)) for k in range(n)]
            [t.start() for t in th]
            [t.join() for t in th]
            wall = time.perf_counter() - t0
        tokens = sum(o["usage"]["completion_tokens"] for o in out)
        res[f"concurrency_{n}"] = {
            "streams": n, "total_tokens": tokens, "wall_s": round(wall, 2),
            "aggregate_tok_s": round(tokens / wall, 2),
            "per_stream_decode_tok_s": agg([(o["usage"]["completion_tokens"] - 1) / o["t_gen"] for o in out]),
            "ttft_s": agg([o["ttft"] for o in out]), "gpu": gs.summary()}
    return res


# ---------------------------------------------------------------- quality


def wait_healthy(base, log, limit_s=1800):
    """Polls /v1/models until the server answers again; returns seconds waited."""
    t0 = time.time()
    while time.time() - t0 < limit_s:
        try:
            http_json(base + "/models", timeout=10)
            waited = round(time.time() - t0, 1)
            log(f"  server back after {waited}s")
            return waited
        except Exception:
            time.sleep(15)
    raise SystemExit("server did not come back")


CODING_PROMPT = """Implement the following two Python functions. Return ONLY one Python code block, no explanations.

1. `merge_intervals(intervals: list[list[int]]) -> list[list[int]]`
   Merge all overlapping or touching closed intervals ([1,3] and [3,5] touch and merge) and
   return them sorted by start. Input may be unsorted and may be empty.

2. `lru_simulate(capacity: int, ops: list[tuple]) -> list`
   Simulate an LRU cache. `ops` contains ("put", key, value) and ("get", key) tuples.
   For every "get" append the stored value or -1 if missing to the result list; "put" appends
   nothing. A "get" hit or a "put" makes the key most recently used. When a "put" of a new key
   exceeds the capacity, evict the least recently used key first. capacity >= 1.
"""

CODING_TESTS = r'''
assert merge_intervals([]) == []
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([[5,7],[1,2],[2,3],[6,9]]) == [[1,3],[5,9]]
assert merge_intervals([[1,10],[2,3],[4,5]]) == [[1,10]]
assert merge_intervals([[3,3]]) == [[3,3]]
assert lru_simulate(2, [("put",1,1),("put",2,2),("get",1),("put",3,3),("get",2),("put",4,4),("get",1),("get",3),("get",4)]) == [1,-1,-1,3,4]
assert lru_simulate(1, [("put","a",1),("put","a",2),("get","a"),("put","b",3),("get","a"),("get","b")]) == [2,-1,3]
assert lru_simulate(2, [("get",9)]) == [-1]
assert lru_simulate(2, [("put",1,1),("put",2,2),("put",1,10),("put",3,3),("get",2),("get",1),("get",3)]) == [-1,10,3]
print("ALL_TESTS_PASSED")
'''


def check_code(text):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    code = blocks[-1] if blocks else text
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code + "\n\n" + CODING_TESTS)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=30)
        ok = "ALL_TESTS_PASSED" in p.stdout
        return ok, (p.stderr or "")[-300:]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        os.unlink(path)


def count_square_pairs():
    import math
    c = 0
    for a in range(1, 101):
        for b in range(1, 101):
            r = math.isqrt(a * b)
            if r * r == a * b:
                c += 1
    return c


MATH_ANSWER = count_square_pairs()
MATH_PROMPT = ("How many ordered pairs (a, b) of positive integers with 1 <= a <= 100 and 1 <= b <= 100 "
               "have the property that a*b is a perfect square? Reason carefully. End your answer with a "
               "final line of the form 'ANSWER: <integer>'.")

LOGIC_PROMPT = """Five people - Anna, Ben, Clara, David and Eva - each own exactly one different pet
(cat, dog, parrot, fish, rabbit) and live in five houses numbered 1 to 5 from left to right.
1. Clara lives in house 1.
2. The dog owner lives directly left of the cat owner.
3. Ben owns the parrot.
4. Eva does not own the dog and does not live in house 5.
5. The rabbit owner lives in house 3.
6. David lives directly left of Ben.
7. Anna owns the cat.
8. The fish owner lives directly next to the parrot owner.
Who owns the fish, and in which house does that person live? End with a final line
'ANSWER: <name>, <house number>'."""


def solve_logic():
    import itertools
    people = ["Anna", "Ben", "Clara", "David", "Eva"]
    pets = ["cat", "dog", "parrot", "fish", "rabbit"]
    sols = []
    for houses in itertools.permutations(range(1, 6)):
        h = dict(zip(people, houses))
        if h["Clara"] != 1 or h["Eva"] == 5 or h["David"] + 1 != h["Ben"]:
            continue
        for pp in itertools.permutations(pets):
            p = dict(zip(people, pp))
            owner = {v: k for k, v in p.items()}
            if p["Ben"] != "parrot" or p["Anna"] != "cat" or p["Eva"] == "dog":
                continue
            if h[owner["dog"]] + 1 != h[owner["cat"]] or h[owner["rabbit"]] != 3:
                continue
            if abs(h[owner["fish"]] - h[owner["parrot"]]) != 1:
                continue
            sols.append((owner["fish"], h[owner["fish"]]))
    assert len(sols) == 1, sols
    return sols[0]


LOGIC_ANSWER = solve_logic()

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city", "unit"]}}},
    {"type": "function", "function": {
        "name": "convert_currency", "description": "Convert an amount between ISO currencies.",
        "parameters": {"type": "object", "properties": {
            "amount": {"type": "number"}, "from_currency": {"type": "string"}, "to_currency": {"type": "string"}},
            "required": ["amount", "from_currency", "to_currency"]}}},
]
TOOL_PROMPT = ("I am flying to Tokyo tomorrow. Convert 250 euros to Japanese yen for me and tell me the current "
               "weather there in celsius. Use the tools.")


def check_tools(calls):
    seen = {}
    for c in calls:
        try:
            seen[c["name"]] = json.loads(c["arguments"] or "{}")
        except json.JSONDecodeError:
            return False, "invalid JSON arguments"
    w, cc = seen.get("get_weather"), seen.get("convert_currency")
    ok_w = bool(w) and "tokyo" in str(w.get("city", "")).lower() and w.get("unit") == "celsius"
    ok_c = bool(cc) and float(cc.get("amount", 0)) == 250 and str(cc.get("from_currency", "")).upper() == "EUR" \
        and str(cc.get("to_currency", "")).upper() == "JPY"
    # one turn may legitimately emit only one of the calls; full marks need both
    return ok_w and ok_c, f"weather={ok_w} currency={ok_c} calls={[c['name'] for c in calls]}"


JSON_TEXT = """Hi team, quick recap of the call on 14 March 2026: the customer (Nordlicht Logistik GmbH,
contact: Dr. Petra Lindqvist, petra.lindqvist@nordlicht-log.de) wants the pilot extended to 3 more warehouses.
Budget approved is EUR 48,500 (net). They asked for go-live no later than 30 June 2026. Risks: the
Hamburg site still runs the old scanner firmware; and their IT freeze starts 15 June. -- Jonas"""
JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "company": {"type": "string"}, "contact_name": {"type": "string"}, "contact_email": {"type": "string"},
        "additional_warehouses": {"type": "integer"}, "budget_eur": {"type": "number"},
        "go_live_deadline": {"type": "string", "description": "ISO date YYYY-MM-DD"},
        "risks": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["company", "contact_name", "contact_email", "additional_warehouses", "budget_eur",
                 "go_live_deadline", "risks"],
    "additionalProperties": False,
}


def check_json(text):
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return False, "no JSON"
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            return False, "invalid JSON"
    checks = {
        "company": "nordlicht" in d.get("company", "").lower(),
        "contact": "lindqvist" in d.get("contact_name", "").lower(),
        "email": d.get("contact_email") == "petra.lindqvist@nordlicht-log.de",
        "warehouses": d.get("additional_warehouses") == 3,
        "budget": float(d.get("budget_eur", 0) or 0) == 48500,
        "deadline": d.get("go_live_deadline") == "2026-06-30",
        "risks": isinstance(d.get("risks"), list) and len(d["risks"]) == 2,
    }
    return all(checks.values()), ",".join(k for k, v in checks.items() if not v) or "ok"


def needle_prompt(tokens, seed):
    rnd = random.Random(seed)
    code = f"{rnd.randint(1000, 9999)}-{rnd.choice(['ALPHA', 'KESTREL', 'MERIDIAN', 'OSPREY'])}-{rnd.randint(10, 99)}"
    hay = filler_text(tokens, seed=seed)
    cut = int(len(hay) * 0.62)
    cut = hay.rfind(". ", 0, cut) + 2
    doc = hay[:cut] + f"The access code for the north archive vault is {code}. " + hay[cut:]
    q = doc + "\n\nWhat is the access code for the north archive vault? Answer with the code only."
    return q, code


def quality_suite(base, model, think_on_kwargs, think_off, repeats, log, max_tokens):
    sampling = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
    tasks = []

    def run(name, messages, checker, extra=None, thinking=True):
        p = {"model": model, "messages": messages, "max_tokens": max_tokens, **sampling}
        p.update(think_on_kwargs if thinking else think_off)
        if extra:
            p.update(extra)
        try:
            r = stream_chat(base, p)
        except Exception as e:  # server error / engine crash: record it, wait for recovery
            rec = {"task": name, "ok": False, "note": f"REQUEST FAILED: {e}", "error": True,
                   "at": time.strftime("%H:%M:%S")}
            tasks.append(rec)
            log(f"  {name}: REQUEST FAILED ({e}); waiting for the server to come back")
            rec["recovery_s"] = wait_healthy(base, log)
            return
        ok, note = checker(r)
        u = r["usage"] or {}
        rec = {"task": name, "ok": ok, "note": note, "finish": r["finish"],
               "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
               "reasoning_chars": len(r["reasoning"]), "content_chars": len(r["content"]),
               "latency_s": round(r["t_total"], 2), "ttft_s": r["ttft"] and round(r["ttft"], 3),
               "answer_excerpt": (r["content"] or json.dumps(r["tool_calls"]))[-400:]}
        tasks.append(rec)
        log(f"  {name}: ok={ok} tokens={rec['completion_tokens']} t={rec['latency_s']}s note={note[:80]}")

    def final_answer(text):
        m = re.findall(r"ANSWER:\s*(.+)", text)
        return m[-1].strip() if m else ""

    for i in range(repeats):
        log(f"quality: repeat {i + 1}/{repeats}")
        run("coding", [{"role": "user", "content": CODING_PROMPT}], lambda r: check_code(r["content"]))
        run("math", [{"role": "user", "content": MATH_PROMPT}],
            lambda r: (re.sub(r"[^0-9]", "", final_answer(r["content"])) == str(MATH_ANSWER),
                       f"got={final_answer(r['content'])!r} want={MATH_ANSWER}"))
        run("logic", [{"role": "user", "content": LOGIC_PROMPT}],
            lambda r: (LOGIC_ANSWER[0].lower() in final_answer(r["content"]).lower()
                       and str(LOGIC_ANSWER[1]) in final_answer(r["content"]),
                       f"got={final_answer(r['content'])!r} want={LOGIC_ANSWER}"))
        run("tool_call", [{"role": "user", "content": TOOL_PROMPT}], lambda r: check_tools(r["tool_calls"]),
            extra={"tools": TOOLS, "tool_choice": "auto"})
        run("json_extract", [{"role": "user", "content":
                              "Extract the facts from this note as JSON matching the schema.\n\n" + JSON_TEXT}],
            lambda r: check_json(r["content"]),
            extra={"response_format": {"type": "json_schema",
                                       "json_schema": {"name": "recap", "schema": JSON_SCHEMA}}})
        q, code = needle_prompt(28000, seed=f"needle-{i}")
        run("needle_28k", [{"role": "user", "content": q}],
            lambda r, code=code: (code in r["content"], f"want={code} got={r['content'][-60:]!r}"),
            thinking=False)

    summary = {}
    for name in sorted({t["task"] for t in tasks}):
        ts = [t for t in tasks if t["task"] == name]
        summary[name] = {"pass": sum(t["ok"] for t in ts), "n": len(ts),
                         "server_errors": sum(1 for t in ts if t.get("error")),
                         "completion_tokens": agg([t.get("completion_tokens") for t in ts]),
                         "latency_s": agg([t.get("latency_s") for t in ts])}
    total_pass = sum(t["ok"] for t in tasks)
    return {"summary": summary, "total_pass": total_pass, "total": len(tasks), "runs": tasks,
            "sampling": sampling, "max_tokens": max_tokens}


# -------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8001/v1")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="perf,quality")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--think-off", default='{"chat_template_kwargs":{"enable_thinking":false}}',
                    help="JSON merged into requests that must not think")
    ap.add_argument("--think-on", default='{}', help="JSON merged into thinking requests")
    a = ap.parse_args()

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    model = http_json(a.base + "/models")["data"][0]["id"]
    think_off = json.loads(a.think_off)
    think_on = json.loads(a.think_on)
    result = {"label": a.label, "model": model, "base": a.base,
              "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "think_off": think_off, "think_on": think_on}
    log(f"model={model}")
    parts = a.parts.split(",")
    if "perf" in parts:
        result["perf"] = perf_suite(a.base, model, think_off, log)
        json.dump(result, open(a.out, "w"), indent=2)
    if "quality" in parts:
        result["quality"] = quality_suite(a.base, model, think_on, think_off, a.repeats, log, a.max_tokens)
    result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    json.dump(result, open(a.out, "w"), indent=2)
    log(f"written {a.out}")


if __name__ == "__main__":
    main()
