#!/usr/bin/env python3
"""Run the eval queue: every model in models.json marked "ok", every split. Spec: QUEUE.md.

Thinking modes come from a model's "thinking" list in models.json (default: off only). Entries with
"server": "anthropic" go to the Claude API: no model loading, the four models run side by side, one sentence
is tried first for each setting (preflight), and the runs stop once logged spend passes --budget-usd.

Safe to kill and restart at any point: finished splits are skipped without loading the model, and run.py
skips rows it already logged without an error.

  python3 run_queue.py                      the whole queue
  python3 run_queue.py --only gemma-4-e4b   one model (by label), whatever its status
  python3 run_queue.py --server anthropic   only the Claude API entries (does not touch LM Studio)
  python3 run_queue.py --check-key          are there Claude credentials here (ant sign-in or API key), and do
                                            they work? (one tiny call)
  python3 run_queue.py --dry-run            print what would run

Events go to runs/queue.log (tab-separated: time, model, split, event, seconds, rows, error rows, note).
"""
import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
LMSTUDIO = os.environ.get("LMSTUDIO", "http://localhost:1234")
MLX_PORT = int(os.environ.get("MLX_PORT", "8080"))
CONDS = ("tashkeel", "irab", "explain_tashkeel")
LOG = os.path.join(HERE, "runs", "queue.log")

current = {"instance": None, "server": None}  # what this queue has loaded, for cleanup
ONLY_MODES = []                # --modes
STOP = threading.Event()       # set when the queue is interrupted
OVER = threading.Event()       # set when the Claude spend limit is reached mid-split
POLL_S = float(os.environ.get("QUEUE_POLL_S", "15"))  # how often a running split is checked against the limit
children = set()               # run.py processes in flight
CLAUDE = []                    # every Claude entry in models.json, for the spend total


def log(model, split, event, seconds="", rows="", errors="", note=""):
    line = "\t".join(str(x) for x in (time.strftime("%Y-%m-%d %H:%M:%S"), model, split, event,
                                        seconds, rows, errors, note))
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def api(path, body=None, timeout=60):
    req = urllib.request.Request(LMSTUDIO + path, json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"http_error": e.code, "body": e.read().decode(errors="replace")[:300]}
    except Exception as e:
        return {"http_error": None, "body": repr(e)[:300]}


def split_ids(split):
    with open(os.path.join(HERE, split + ".jsonl"), encoding="utf-8") as f:
        return [json.loads(l)["id"] for l in f if l.strip()]


def progress(out, ids):
    """(good rows, error rows, done?) for one out file."""
    good, errors = set(), 0
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            for l in f:
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                if r.get("cond") not in CONDS:
                    continue
                if r.get("error"):
                    errors += 1
                else:
                    good.add((r["id"], r["cond"]))
    need = {(i, c) for i in ids for c in CONDS}
    missing = need - good
    return len(good & need), (len(missing) if errors else 0), not missing


def modes(m):
    """Thinking modes to run for a model: its "thinking" list in models.json, off only when absent."""
    return [x for x in m.get("thinking", ["off"]) if not ONLY_MODES or x in ONLY_MODES]


def out_path(m, split, mode="off"):
    return os.path.join(HERE, "runs", m["label"], f"{split}.{mode}.r1.jsonl")


def tag(m, split, mode):
    """Split name for the log: plain for the old off-only local runs, split.mode otherwise."""
    return split if mode == "off" and m.get("server") != "anthropic" else f"{split}.{mode}"


def run_split(m, split, base_url, model_arg, mode="off", ids=None, claude_off="", budget=None):
    out = out_path(m, split, mode)
    cmd = [sys.executable, os.path.join(HERE, "run.py"), "--model", model_arg, "--label", m["label"],
           "--quant", m.get("quant", ""), "--thinking", mode, "--data", os.path.join(HERE, split + ".jsonl"),
           "--out", out, "--conditions", "tashkeel,irab,explain", "--workers", str(m.get("workers", 4))]
    if base_url:
        cmd += ["--base-url", base_url]
    if m.get("server") == "anthropic":
        cmd += ["--provider", "anthropic"]
        if claude_off and mode == "off":
            cmd += ["--claude-off", claude_off]
    if m.get("reasoning_effort") and mode == "off":  # the entry's value is its thinking-off setting
        cmd += ["--reasoning-effort", m["reasoning_effort"]]
    if m.get("allow_reasoning"):
        cmd.append("--allow-reasoning")
    if m.get("no_schema"):
        cmd.append("--no-schema")
    if ids:
        cmd += ["--ids", ",".join(ids)]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if STOP.is_set():
        return 130
    p = subprocess.Popen(cmd, cwd=HERE)
    children.add(p)
    try:
        while True:
            try:
                return p.wait(timeout=POLL_S)
            except subprocess.TimeoutExpired:
                if budget is not None and total_usd() > budget:  # hard stop: rows so far are kept
                    OVER.set()
                    p.terminate()
                    return p.wait()
    finally:
        children.discard(p)


def do_splits(m, base_url, model_arg, mode="off", claude_off="", budget=None):
    """Run every unfinished split, retrying error rows once. Returns False if the thinking guard fired,
    the spend limit was reached or the queue was interrupted."""
    for split in m.get("splits", []):
        name = tag(m, split, mode)
        ids = split_ids(split)
        out = out_path(m, split, mode)
        good, errs, done = progress(out, ids)
        if done:
            continue
        if STOP.is_set():
            return False
        if budget is not None and total_usd() > budget:
            log(m["label"], name, "budget", note=f"not started: Claude spend ${total_usd():.2f} is over the "
                                                 f"${budget:g} limit (--budget-usd)")
            return False
        for attempt in (1, 2):
            log(m["label"], name, "start" if attempt == 1 else "retry", rows=good)
            t = time.time()
            code = run_split(m, split, base_url, model_arg, mode, claude_off=claude_off, budget=budget)
            good, errs, done = progress(out, ids)
            secs = round(time.time() - t)
            if STOP.is_set():
                return False
            if budget is not None and OVER.is_set() and not done:
                log(m["label"], name, "budget", secs, good, errs,
                    f"stopped: Claude spend ${total_usd():.2f} reached the ${budget:g} limit (--budget-usd). "
                    "Rows so far are kept; a later start with a higher limit resumes")
                return False
            if code == 3:
                log(m["label"], name, "guard", secs, good, errs, "reasoning with thinking off; needs a settings fix")
                return False
            if done:
                log(m["label"], name, "done", secs, good, 0,
                    f"${usd(m):.2f} spent on this model so far" if m.get("server") == "anthropic" else "")
                break
            log(m["label"], name, "error", secs, good, errs, f"run.py exit {code}")
    return True


def pending(m):
    return any(not progress(out_path(m, s, mode), split_ids(s))[2] for mode in modes(m) for s in m.get("splits", []))


def rows_of(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for l in f:
                try:
                    yield json.loads(l)
                except ValueError:
                    continue


def usd(m):
    """Dollars spent on one Claude model so far, from the token usage logged in its run files
    (models.json "price": dollars per million input and output tokens)."""
    price_in, price_out = m.get("price", (0, 0))
    tin = tout = 0
    for path in glob.glob(os.path.join(HERE, "runs", m["label"], "*.jsonl")):
        for r in rows_of(path):
            for u in [r.get("usage")] + (r.get("usage_retries") or []):
                if isinstance(u, dict):
                    tin += sum(u.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens",
                                                       "cache_read_input_tokens"))
                    tout += u.get("output_tokens") or 0
    return (tin * price_in + tout * price_out) / 1e6


def total_usd():
    return sum(usd(m) for m in CLAUDE)


def off_mode_used(m):
    """The thinking_mode already in this model's thinking-off files, so a restart keeps the same setting."""
    for split in m.get("splits", []):
        for r in rows_of(out_path(m, split, "off")):
            if not r.get("error") and r.get("thinking_mode"):
                return r["thinking_mode"]
    return ""


def last_error(path):
    err = ""
    for r in rows_of(path):
        if r.get("error"):
            err = str(r["error"])
    return err


def preflight(m, mode, base):
    """Try one sentence (three calls) into the real out file before the full run. Returns (ok, claude_off)."""
    split = m["splits"][0]
    first = split_ids(split)[:1]
    out, name = out_path(m, split, mode), tag(m, split, mode)
    claude_off = off_mode_used(m) if mode == "off" else ""
    if progress(out, first)[2]:
        return True, claude_off
    t = time.time()
    run_split(m, split, base, m["key"], mode, ids=first, claude_off=claude_off)
    if progress(out, first)[2]:
        log(m["label"], name, "preflight", round(time.time() - t), note="ok")
        return True, claude_off
    err = last_error(out)
    if mode == "off" and not claude_off and "HTTP 400" in err and not STOP.is_set():
        # the API refused this model's thinking-off setting: use adaptive thinking at low effort, and say so
        run_split(m, split, base, m["key"], mode, ids=first, claude_off="adaptive")
        if progress(out, first)[2]:
            log(m["label"], name, "preflight", round(time.time() - t),
                note="ok, but thinking could not be switched off; using adaptive at low effort. API said: " + err[:160])
            return True, "adaptive"
        err = last_error(out)
    log(m["label"], name, "preflight", round(time.time() - t), note="FAILED, skipping this setting: " + err[:240])
    return False, claude_off


def run_anthropic(m, budget):
    """One Claude model: preflight every thinking mode first, then the full runs."""
    base = os.environ.get("ANTHROPIC_BASE_URL", "")
    if total_usd() > budget:
        log(m["label"], "-", "budget", note=f"not started: Claude spend ${total_usd():.2f} is over the "
                                            f"${budget:g} limit (--budget-usd)")
        return
    ready = []
    for mode in modes(m):
        if STOP.is_set():
            return
        ok, claude_off = preflight(m, mode, base)
        if ok:
            ready.append((mode, claude_off))
    for mode, claude_off in ready:
        if not do_splits(m, base, m["key"], mode, claude_off, budget):
            return


def run_lmstudio(m):
    t = time.time()
    r = api("/api/v1/models/load", {"model": m["key"], "context_length": 8192, "parallel": 4}, timeout=900)
    if not r.get("instance_id"):
        log(m["label"], "-", "error", round(time.time() - t), note="load failed: " + str(r.get("body", r))[:200])
        return
    current["instance"] = r["instance_id"]
    log(m["label"], "-", "load", round(time.time() - t))
    try:
        for mode in modes(m):
            if not do_splits(m, LMSTUDIO + "/v1", m["key"], mode):
                break
    finally:
        api("/api/v1/models/unload", {"instance_id": current["instance"]})
        log(m["label"], "-", "unload")
        current["instance"] = None


def server_up(timeout):
    end = time.time() + timeout
    while time.time() < end:
        if current["server"].poll() is not None:
            return False
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{MLX_PORT}/v1/models", timeout=5).read()
            return True
        except Exception:
            time.sleep(2)
    return False


def stop_server():
    p = current["server"]
    if p is None:
        return
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
    current["server"] = None


def run_mlx(m):
    loaded = [x["key"] for x in api("/api/v1/models").get("models", []) if x.get("loaded_instances")]
    if loaded:
        log(m["label"], "-", "warn", note="LM Studio has models loaded, sharing memory: " + ", ".join(loaded))
    t = time.time()
    logf = open(os.path.join(HERE, "runs", f"_server_{m['label']}.log"), "a")
    current["server"] = subprocess.Popen([os.path.join(HERE, "jais_server.sh"), m["size"]], cwd=HERE,
                                         stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
                                         env=dict(os.environ, PORT=str(MLX_PORT)))
    try:
        if not server_up(900):
            log(m["label"], "-", "error", round(time.time() - t), note=f"mlx_lm.server did not start; see {logf.name}")
            return
        log(m["label"], "-", "load", round(time.time() - t), note="mlx_lm.server")
        for mode in modes(m):
            if not do_splits(m, f"http://127.0.0.1:{MLX_PORT}/v1", "default_model", mode):
                break
    finally:
        stop_server()
        logf.close()
        log(m["label"], "-", "unload", note="server stopped")


def check_key():
    """Say where the Claude credentials come from and whether the API accepts them. Nothing secret is printed."""
    import run
    source, cred = run.claude_credentials(os.path.join(HERE, ".env"))
    if not source:
        print("No Claude credentials found. Any one of these works:\n"
              "  1. sign in once with the ant CLI:  ant auth login   (over SSH: ant auth login --no-browser)\n"
              "  2. export ANTHROPIC_API_KEY in this shell\n"
              "  3. put ANTHROPIC_API_KEY=... in the .env file here")
        if run._ANT["error"]:
            print("ant said:", run._ANT["error"])
        return 1
    print(f"Using {source}. Asking Claude Haiku 5.5 for one word...")
    base = os.environ.get("ANTHROPIC_BASE_URL", "") or "https://api.anthropic.com/v1"
    try:
        r = run.post_json(base.rstrip("/") + "/messages",
                          {"model": "claude-haiku-5-5", "max_tokens": 16, "thinking": {"type": "disabled"},
                           "messages": [{"role": "user", "content": "Reply with the single word: ready"}]},
                          dict({"content-type": "application/json", "anthropic-version": run.ANTHROPIC_VERSION},
                               **run.claude_headers(cred)), timeout=60, tries=2)
    except run.ApiError as e:
        print("The API did not accept the request:", str(e)[:300])
        return 1
    except Exception as e:
        print("Could not reach the API:", repr(e)[:200])
        return 1
    text = "".join(b.get("text") or "" for b in r.get("content") or [] if b.get("type") == "text").strip()
    print(f"It works. Haiku answered: {text!r}")
    return 0


def cleanup(*_):
    STOP.set()
    for p in list(children):
        if p.poll() is None:
            p.terminate()
    if current["instance"]:
        api("/api/v1/models/unload", {"instance_id": current["instance"]})
    stop_server()
    log("-", "-", "stopped", note="queue interrupted")
    sys.exit(130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated labels to run, whatever their status")
    ap.add_argument("--server", default="", help="only entries of this kind: lmstudio, mlx_lm or anthropic")
    ap.add_argument("--modes", default="", help="only these thinking modes, e.g. off or off,on")
    ap.add_argument("--budget-usd", type=float, default=30,
                    help="stop the Claude runs once their logged spend, all models and all earlier runs included, "
                         "passes this many dollars (default 30)")
    ap.add_argument("--check-key", "--check-auth", dest="check_key", action="store_true",
                    help="say where the Claude credentials come from and try them with one call")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.check_key:
        sys.exit(check_key())
    ONLY_MODES[:] = [x for x in a.modes.split(",") if x]
    with open(os.path.join(HERE, "models.json"), encoding="utf-8") as f:
        models = json.load(f)
    only = [x for x in a.only.split(",") if x]
    todo = [m for m in models if (m["label"] in only if only else m.get("status") == "ok")]
    if a.server:
        todo = [m for m in todo if m.get("server", "lmstudio") == a.server]
    CLAUDE[:] = [m for m in models if m.get("server") == "anthropic"]
    if a.dry_run:
        for m in todo:
            for mode in modes(m):
                for s in m.get("splits", []):
                    good, errs, done = progress(out_path(m, s, mode), split_ids(s))
                    print(f"{m['label']:22s} {s:10s} {mode:3s} {'done' if done else f'{good} rows so far'}"
                          f"  via {m.get('server', 'lmstudio')}")
        if CLAUDE:
            print(f"Claude spend logged so far: ${total_usd():.2f} (limit ${a.budget_usd:g})")
        return
    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)
    log("-", "-", "queue", note=f"{len(todo)} models")

    def safe(fn, m, *args):
        try:
            fn(m, *args)
        except Exception as e:  # never stop the queue for one model
            log(m["label"], "-", "error", note=repr(e)[:200])

    claude = [m for m in todo if m.get("server") == "anthropic" and pending(m)]
    if claude:
        from run import claude_credentials
        if not (os.environ.get("ANTHROPIC_BASE_URL") or claude_credentials(os.path.join(HERE, ".env"))[0]):
            log("-", "-", "error", note="no Claude credentials: sign in with `ant auth login`, or set "
                                        "ANTHROPIC_API_KEY, or put ANTHROPIC_API_KEY=... in .env")
        else:  # the API models do not share hardware, so they run side by side
            with ThreadPoolExecutor(max_workers=len(claude)) as ex:
                list(ex.map(lambda m: safe(run_anthropic, m, a.budget_usd), claude))
            log("-", "-", "cost", note=f"Claude spend logged so far: ${total_usd():.2f}")
    for m in todo:
        if m.get("server") == "anthropic" or not pending(m) or STOP.is_set():
            continue
        safe(run_mlx if m.get("server") == "mlx_lm" else run_lmstudio, m)
    log("-", "-", "queue", note="finished")


if __name__ == "__main__":
    main()
