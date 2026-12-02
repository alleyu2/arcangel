#!/usr/bin/env python3
"""Same-conditions benchmark of any OpenAI-compatible Inkling 2 Mini server (ArcAngel or another engine).

usage: compare.py URL LABEL [--runs 3] [--users 1,4,8] [--skip-long] [--out results.json]
       e.g. compare.py http://127.0.0.1:8082 arcangel        compare.py http://127.0.0.1:6911 other

Everything is measured at the client from the streamed answer, so no engine's own counters are trusted:
  - decode tok/s = completion tokens after the first one / time from the first to the last token
  - prompt tok/s = prompt tokens / time to the first streamed token (reasoning or content)
Every run gets a unique first line, so no conversation or prompt cache can answer for free. Completion
tokens come from the server's usage report when it sends one, else from the chunk count (one token a chunk).
Long prompts are built from this repository's own source files, so two machines at the same commit send the
same text. Prints a table and writes every run to --out (JSON).
"""
import argparse, json, statistics, sys, threading, time, urllib.request, uuid
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

CODE = ("Write a complete, working Python module for an LRU cache with a TTL per entry: a class with get, put, "
        "delete and a size limit, thread-safe, with type hints and docstrings, then pytest tests for it.")
PROSE = "Write a 400-word essay on why the printing press changed Europe."


def long_text(n_tokens):
    """About n_tokens of this repository's C++ source (about 3.3 characters a token for code)."""
    want, parts = int(n_tokens * 3.3), []
    for f in sorted((REPO / "src").glob("*.cpp")) + sorted((REPO / "src").glob("*.h")):
        parts.append(f"// file: {f.name}\n" + f.read_text(errors="replace"))
        if sum(map(len, parts)) >= want:
            break
    return "".join(parts)[:want]


def cases(skip_long):
    c = [  # name, prompt, max_tokens, temperature
        ("code, greedy", CODE, 1024, 0.0),
        ("code, temp 0.7", CODE, 1024, 0.7),
        ("prose, greedy", PROSE, 600, 0.0),
        ("prose, temp 0.7", PROSE, 600, 0.7),
    ]
    if not skip_long:
        for n in (4096, 32768):
            c.append((f"prompt {n // 1024}k", "Summarise what this code does in three sentences.\n\n" + long_text(n), 64, 0.0))
    return c


def one(url, model, prompt, max_tokens, temp, reasoning):
    body = {"model": model, "messages": [{"role": "user", "content": f"[run {uuid.uuid4().hex[:12]}]\n{prompt}"}],
            "max_tokens": max_tokens, "temperature": temp, "stream": True, "stream_options": {"include_usage": True}}
    if temp > 0:
        body.update({"top_p": 0.95, "top_k": 20, "seed": 1234})
    if reasoning:
        body["reasoning_effort"] = reasoning
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = t_last = None; chunks = 0; usage = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    t_last = time.time()
                    t_first = t_first or t_last
                    chunks += 1
    n_out = usage.get("completion_tokens") or chunks
    n_in = usage.get("prompt_tokens") or 0
    ttft = (t_first or time.time()) - t0
    dec = (n_out - 1) / (t_last - t_first) if t_first and t_last and t_last > t_first and n_out > 1 else 0.0
    return {"prompt_tokens": n_in, "completion_tokens": n_out, "ttft_s": ttft,
            "prompt_tok_s": n_in / ttft if n_in and ttft > 0 else 0.0, "decode_tok_s": dec,
            "total_s": (t_last or time.time()) - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("label")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--users", default="", help="also measure N users at once, e.g. 4,8 (total tok/s)")
    ap.add_argument("--reasoning", default="low", help="reasoning_effort sent with every request ('' = none)")
    ap.add_argument("--skip-long", action="store_true", help="skip the 4k / 32k prompt cases")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    url = a.url.rstrip("/")
    out = {"label": a.label, "url": url, "reasoning": a.reasoning, "cases": {}}

    one(url, a.model, "Say hello.", 16, 0.0, a.reasoning)  # warm-up
    print(f"{a.label}: median of {a.runs} runs, measured at the client")
    print(f"  {'case':<18} {'decode tok/s':>13} {'prompt tok/s':>13} {'tokens in/out':>15}")
    for name, prompt, mt, temp in cases(a.skip_long):
        runs = [one(url, a.model, prompt, mt, temp, a.reasoning) for _ in range(a.runs)]
        out["cases"][name] = runs
        med = lambda k: statistics.median(r[k] for r in runs)
        print(f"  {name:<18} {med('decode_tok_s'):13.1f} {med('prompt_tok_s'):13.0f} "
              f"{int(med('prompt_tokens')):>7}/{int(med('completion_tokens')):<7}", flush=True)

    for n in [int(x) for x in a.users.split(",") if x.strip()]:
        res, errs = [], []
        def user(i):
            try:
                res.append(one(url, a.model, CODE if i % 2 == 0 else PROSE, 512, 0.7, a.reasoning))
            except Exception as e:  # noqa: BLE001 (report and go on)
                errs.append(str(e))
        t0 = time.time()
        th = [threading.Thread(target=user, args=(i,)) for i in range(n)]
        for t in th: t.start()
        for t in th: t.join()
        wall = time.time() - t0
        total = sum(r["completion_tokens"] for r in res)
        out["cases"][f"{n} users"] = {"wall_s": wall, "total_tokens": total, "errors": errs, "runs": res}
        print(f"  {f'{n} users at once':<18} {total / wall:13.1f} total tok/s over {wall:.1f} s"
              + (f", {len(errs)} errors" if errs else ""), flush=True)

    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
