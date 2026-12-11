"""Client, loop metric and replicate runner for the sampling experiments.

A reply counts as LOOPED if its thinking has 40 or more short lines (a single line of at
most 8 words containing a letter) that repeat an earlier line of the same block, ignoring
case. It counts as a RUNAWAY if, in addition, the model did not end the block itself:
the reply hit max_tokens while still thinking, or the server closed the block for it.

Environment: Q4_URL (default http://127.0.0.1:8080/v1/chat/completions), Q4_MODEL,
Q4_API_KEY.
"""
import json, os, re, time, urllib.error, urllib.request

URL = os.environ.get("Q4_URL", "http://127.0.0.1:8080/v1/chat/completions")
MODEL = os.environ.get("Q4_MODEL", "qwen4-35b-a3b")
LOOP_LINES = 40
# One engine ends an over-long thinking block itself by appending this sentence.
FORCED_CLOSE = "I have thought about this long enough; time to give my answer."
_LETTER = re.compile(r"[A-Za-z]")


def metrics(thinking):
    lines = [l.strip() for l in (thinking or "").split("\n") if l.strip() and l.strip() != FORCED_CLOSE]
    seen, flags = set(), []
    for l in lines:
        key = l.lower()
        short = len(key.split()) <= 8 and bool(_LETTER.search(key))
        flags.append(short and key in seen)
        if short:
            seen.add(key)
    tail = flags[-100:]
    return dict(lines=len(lines), repeated=sum(flags), tail_repeat_frac=round(sum(tail) / len(tail), 3) if tail else 0.0)


def classify(resp):
    choice = resp["choices"][0]
    msg = choice["message"]
    thinking = msg.get("reasoning_content") or ""
    m = metrics(thinking)
    forced = FORCED_CLOSE in thinking[-300:]
    unfinished = forced or (choice.get("finish_reason") == "length" and not (msg.get("content") or "").strip()
                            and not msg.get("tool_calls"))
    usage = resp.get("usage") or {}
    m.update(finish=choice.get("finish_reason"), prompt_tokens=usage.get("prompt_tokens"),
             completion_tokens=usage.get("completion_tokens"),
             tool_calls=[t["function"]["name"] for t in (msg.get("tool_calls") or [])],
             looped=m["repeated"] >= LOOP_LINES, runaway=bool(unfinished and m["tail_repeat_frac"] >= 0.8))
    return m


def post(payload, timeout=1800):
    headers = {"Content-Type": "application/json"}
    if os.environ.get("Q4_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["Q4_API_KEY"]
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from None


def run_cells(outdir, cells, n, max_tokens, seed0=1000):
    """n replies for each (name, payload) cell, appended to <outdir>/results.jsonl.

    Resumable. Replies are interleaved across cells (reply i of every cell before reply
    i+1 of any) because loop rates drift over time on a busy engine.
    """
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "results.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(r["cell"], r["i"]) for r in map(json.loads, open(path))}
    for i in range(n):
        for name, payload in cells:
            if (name, i) in done:
                continue
            req = {**payload, "model": MODEL, "stream": False, "max_tokens": max_tokens, "seed": seed0 + i}
            t0 = time.time()
            try:
                resp = post(req)
            except Exception as e:  # recorded, so a failed reply is visible in the results
                row = dict(cell=name, i=i, error=f"{type(e).__name__}: {e}")
                print(f"  {name} #{i}: ERROR {row['error'][:160]}", flush=True)
            else:
                msg = resp["choices"][0]["message"]
                row = dict(cell=name, i=i, seconds=round(time.time() - t0, 1), **classify(resp),
                           thinking=msg.get("reasoning_content") or "", content=msg.get("content") or "")
                flag = "RUNAWAY" if row["runaway"] else "LOOPED" if row["looped"] else "ok"
                print(f"  {name} #{i}: {flag:7s} repeated={row['repeated']:4d} lines={row['lines']:4d} "
                      f"tokens={row['completion_tokens']} finish={row['finish']} {row['seconds']}s", flush=True)
            with open(path, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(outdir):
    cells = {}
    for r in map(json.loads, open(os.path.join(outdir, "results.jsonl"))):
        cells.setdefault(r["cell"], []).append(r)
    print(f"{'cell':22s} {'n':>3} {'looped':>6} {'runaway':>7} {'errors':>6}")
    for name, rs in cells.items():
        ok = [r for r in rs if "error" not in r]
        print(f"{name:22s} {len(rs):3d} {sum(r['looped'] for r in ok):6d} {sum(r['runaway'] for r in ok):7d} {len(rs) - len(ok):6d}")
