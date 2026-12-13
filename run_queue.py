#!/usr/bin/env python3
"""Run the eval queue: every model in models.json marked "ok", every split, thinking off. Spec: QUEUE.md.

Safe to kill and restart at any point: finished splits are skipped without loading the model, and run.py
skips rows it already logged without an error.

  python3 run_queue.py                      the whole queue
  python3 run_queue.py --only gemma-4-e4b   one model (by label), whatever its status
  python3 run_queue.py --dry-run            print what would run

Events go to runs/queue.log (tab-separated: time, model, split, event, seconds, rows, error rows, note).
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
LMSTUDIO = os.environ.get("LMSTUDIO", "http://localhost:1234")
MLX_PORT = int(os.environ.get("MLX_PORT", "8080"))
CONDS = ("tashkeel", "irab", "explain_tashkeel")
LOG = os.path.join(HERE, "runs", "queue.log")

current = {"instance": None, "server": None}  # what this queue has loaded, for cleanup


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


def out_path(m, split):
    return os.path.join(HERE, "runs", m["label"], f"{split}.off.r1.jsonl")


def run_split(m, split, base_url, model_arg):
    cmd = [sys.executable, os.path.join(HERE, "run.py"), "--model", model_arg, "--label", m["label"],
           "--quant", m.get("quant", ""), "--thinking", "off", "--data", os.path.join(HERE, split + ".jsonl"),
           "--out", out_path(m, split), "--conditions", "tashkeel,irab,explain", "--workers", "4",
           "--base-url", base_url]
    if m.get("reasoning_effort"):
        cmd += ["--reasoning-effort", m["reasoning_effort"]]
    if m.get("allow_reasoning"):
        cmd.append("--allow-reasoning")
    if m.get("no_schema"):
        cmd.append("--no-schema")
    os.makedirs(os.path.dirname(out_path(m, split)), exist_ok=True)
    return subprocess.run(cmd, cwd=HERE).returncode


def do_splits(m, base_url, model_arg):
    """Run every unfinished split, retrying error rows once. Returns False if the thinking guard fired."""
    for split in m.get("splits", []):
        ids = split_ids(split)
        good, errs, done = progress(out_path(m, split), ids)
        if done:
            continue
        for attempt in (1, 2):
            log(m["label"], split, "start" if attempt == 1 else "retry", rows=good)
            t = time.time()
            code = run_split(m, split, base_url, model_arg)
            good, errs, done = progress(out_path(m, split), ids)
            secs = round(time.time() - t)
            if code == 3:
                log(m["label"], split, "guard", secs, good, errs, "reasoning with thinking off; needs a settings fix")
                return False
            if done:
                log(m["label"], split, "done", secs, good, 0)
                break
            log(m["label"], split, "error", secs, good, errs, f"run.py exit {code}")
    return True


def pending(m):
    return any(not progress(out_path(m, s), split_ids(s))[2] for s in m.get("splits", []))


def run_lmstudio(m):
    t = time.time()
    r = api("/api/v1/models/load", {"model": m["key"], "context_length": 8192, "parallel": 4}, timeout=900)
    if not r.get("instance_id"):
        log(m["label"], "-", "error", round(time.time() - t), note="load failed: " + str(r.get("body", r))[:200])
        return
    current["instance"] = r["instance_id"]
    log(m["label"], "-", "load", round(time.time() - t))
    try:
        do_splits(m, LMSTUDIO + "/v1", m["key"])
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
        do_splits(m, f"http://127.0.0.1:{MLX_PORT}/v1", "default_model")
    finally:
        stop_server()
        logf.close()
        log(m["label"], "-", "unload", note="server stopped")


def cleanup(*_):
    if current["instance"]:
        api("/api/v1/models/unload", {"instance_id": current["instance"]})
    stop_server()
    log("-", "-", "stopped", note="queue interrupted")
    sys.exit(130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated labels to run, whatever their status")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    with open(os.path.join(HERE, "models.json"), encoding="utf-8") as f:
        models = json.load(f)
    only = [x for x in a.only.split(",") if x]
    todo = [m for m in models if (m["label"] in only if only else m.get("status") == "ok")]
    if a.dry_run:
        for m in todo:
            for s in m.get("splits", []):
                good, errs, done = progress(out_path(m, s), split_ids(s))
                print(f"{m['label']:22s} {s:10s} {'done' if done else f'{good} rows so far'}"
                      f"  via {m.get('server', 'lmstudio')}")
        return
    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)
    log("-", "-", "queue", note=f"{len(todo)} models")
    for m in todo:
        if not pending(m):
            continue
        try:
            (run_mlx if m.get("server") == "mlx_lm" else run_lmstudio)(m)
        except Exception as e:  # never stop the queue for one model
            log(m["label"], "-", "error", note=repr(e)[:200])
    log("-", "-", "queue", note="finished")


if __name__ == "__main__":
    main()
