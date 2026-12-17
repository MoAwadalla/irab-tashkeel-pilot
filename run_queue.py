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
  python3 run_queue.py --server local --fetch --not-before 03:00
                                            the local models, unattended: wait until 03:00 and until LM Studio has
                                            answered no request for 30 minutes, then for each model download it if
                                            needed, run it, and delete it again (only what this queue downloaded is
                                            ever deleted; a model something else loaded is never unloaded)
  python3 run_queue.py --check-key          are there Claude credentials here (ant sign-in or API key), and do
                                            they work? (one tiny call)
  python3 run_queue.py --dry-run            print what would run

Events go to runs/queue.log (tab-separated: time, model, split, event, seconds, rows, error rows, note).
"""
import argparse
import datetime
import glob
import json
import os
import shutil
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
    """(good rows, error rows, done?) for one out file. A thinking-on call that ran out of room (cut_off) is
    settled: it is not an answer and is never scored, but it is not asked again either."""
    good, settled, errors = set(), set(), 0
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            for l in f:
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                if r.get("cond") not in CONDS:
                    continue
                if not r.get("error"):
                    good.add((r["id"], r["cond"]))
                elif r.get("cut_off"):
                    settled.add((r["id"], r["cond"]))
                else:
                    errors += 1
    need = {(i, c) for i in ids for c in CONDS}
    missing = need - good - settled
    return len(good & need), (len(missing) if errors else 0), not missing


def cut_rows(out, ids):
    """How many calls in this file were cut off while thinking and never answered."""
    good, cut = set(), set()
    for r in rows_of(out):
        if r.get("cond") in CONDS:
            (cut if r.get("error") and r.get("cut_off") else good if not r.get("error") else set()).add((r["id"], r["cond"]))
    return len((cut - good) & {(i, c) for i in ids for c in CONDS})


def modes(m):
    """Thinking modes to run for a model: its "thinking" list in models.json, off only when absent."""
    return [x for x in m.get("thinking", ["off"]) if not ONLY_MODES or x in ONLY_MODES]


def splits_for(m, mode):
    """Splits to run in one thinking mode. "thinking_splits" limits the thinking-on runs when present."""
    return m.get("thinking_splits", m.get("splits", [])) if mode in ("on", "off-plain") else m.get("splits", [])


def work_left(m, mode=None):
    return any(not progress(out_path(m, s, md), split_ids(s))[2]
               for md in modes(m) if mode in (None, md) and not (md == "on" and m["label"] in NO_THINKING)
               for s in splits_for(m, md))


def out_path(m, split, mode="off"):
    return os.path.join(HERE, "runs", m["label"], f"{split}.{mode}.r1.jsonl")


def tag(m, split, mode):
    """Split name for the log: plain for the old off-only local runs, split.mode otherwise."""
    return split if mode == "off" and m.get("server") != "anthropic" else f"{split}.{mode}"


def run_split(m, split, base_url, model_arg, mode="off", ids=None, claude_off="", budget=None, effort="", out=None,
              no_schema=False):
    out = out or out_path(m, split, mode)
    cmd = [sys.executable, os.path.join(HERE, "run.py"), "--model", model_arg, "--label", m["label"],
           "--quant", m.get("quant", ""), "--thinking", "on" if mode == "on" else "off",
           "--data", os.path.join(HERE, split + ".jsonl"),
           "--out", out, "--conditions", "tashkeel,irab,explain", "--workers", str(m.get("workers", 4))]
    if base_url:
        cmd += ["--base-url", base_url]
    if m.get("server") == "anthropic":
        cmd += ["--provider", "anthropic"]
        if claude_off and mode == "off":
            cmd += ["--claude-off", claude_off]
    if effort:
        cmd += ["--reasoning-effort", effort]
    elif m.get("reasoning_effort") and mode != "on":  # the entry's value is its thinking-off setting
        cmd += ["--reasoning-effort", m["reasoning_effort"]]
    if mode == "on" and m.get("on_mult"):  # room to reason before the answer (run.py's own default is 8)
        cmd += ["--max-tokens-mult", str(m["on_mult"])]
    if m.get("allow_reasoning"):
        cmd.append("--allow-reasoning")
    if m.get("no_schema") or no_schema or mode == "off-plain":  # off-plain: thinking off, same plain prompt as on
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


def do_splits(m, base_url, model_arg, mode="off", claude_off="", budget=None, effort="", no_schema=False):
    """Run every unfinished split, retrying error rows once. Returns False if the thinking guard fired,
    the spend limit was reached or the queue was interrupted."""
    for split in splits_for(m, mode):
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
            code = run_split(m, split, base_url, model_arg, mode, claude_off=claude_off, budget=budget, effort=effort,
                             no_schema=no_schema)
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
                n_cut = cut_rows(out, ids)
                log(m["label"], name, "done", secs, good, 0,
                    f"${usd(m):.2f} spent on this model so far" if m.get("server") == "anthropic" else
                    f"{n_cut} calls ran out of room or gave no answer while thinking: not scored" if n_cut else "")
                break
            log(m["label"], name, "error", secs, good, errs, f"run.py exit {code}")
    return True


def pending(m):
    return work_left(m)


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


def lmstudio_home():
    if os.environ.get("LMSTUDIO_HOME"):
        return os.environ["LMSTUDIO_HOME"]
    try:
        with open(os.path.expanduser("~/.lmstudio-home-pointer"), encoding="utf-8") as f:
            return f.read().strip() or os.path.expanduser("~/.lmstudio")
    except OSError:
        return os.path.expanduser("~/.lmstudio")


LM_HOME = lmstudio_home()
MODELS_ROOT = os.environ.get("LMSTUDIO_MODELS") or os.path.join(LM_HOME, "models")
MANIFEST = os.path.join(HERE, "runs", "_downloads.json")  # what this queue downloaded: it deletes nothing else
# Thinking on for a local model: (reasoning effort, plain prompt instead of a JSON schema?), tried in this order.
# The first one the server accepts and that really produces reasoning is used and logged in every row.
ON_TRIES = (("high", False), ("medium", False), ("on", False), ("xhigh", False), ("high", True), ("medium", True))
NO_THINKING = set()  # labels with no working thinking-on setting (kept in SKIPPED; --retry-thinking forgets them)
SKIPPED = os.path.join(HERE, "runs", "_thinking_skipped.json")
UNUSABLE = set()     # labels given up on in this start: could not be downloaded as asked, or could not be loaded
DOWN = threading.Event()  # LM Studio stopped answering: the local runs stop, and nothing more is deleted
OPTS = {"fetch": False, "keep": False, "min_free": 40.0, "max_loaded": 50.0}
DL_POLL_S = float(os.environ.get("QUEUE_DL_POLL_S", "30"))
STALL_S = float(os.environ.get("QUEUE_STALL_S", "1500"))
# LM Studio reports "failed" while it retries a file, and may then finish the download. So "failed" is final
# only after this long without recovering, and a download that did not finish is never deleted by the queue:
# LM Studio may still be writing into its folder.
FAIL_GRACE_S = float(os.environ.get("QUEUE_FAIL_GRACE_S", "1800"))


def lm_models():
    return {x.get("key"): x for x in api("/api/v1/models").get("models", []) if x.get("key")}


def lm_up():
    """LM Studio must answer before anything is downloaded or loaded. Waits up to 30 minutes for it."""
    tick = float(os.environ.get("QUEUE_TICK_S", "60"))
    end, told = time.time() + float(os.environ.get("QUEUE_DOWN_S", "1800")), False
    while not STOP.is_set():
        if "http_error" not in api("/api/v1/models"):
            return True
        if time.time() > end:
            break
        if not told:
            told = True
            log("-", "-", "wait", note="LM Studio is not answering: waiting up to 30 min for it")
        time.sleep(tick)
    return False


def others_loaded():
    """(key, GB) of every model loaded in LM Studio by something other than this queue."""
    return [(x["key"], (x.get("size_bytes") or 0) / 1e9) for x in lm_models().values()
            if x.get("type") != "embedding"
            and any(i.get("id") != current["instance"] for i in x.get("loaded_instances") or [])]


def fits(m):
    """This queue never unloads a model something else loaded. Is there room for this one next to them?"""
    others = others_loaded()
    used = sum(g for _, g in others)
    if others and used + float(m.get("gb", 0)) > OPTS["max_loaded"]:
        log(m["label"], "-", "memory",
            note=f"skipped for now: its {float(m.get('gb', 0)):g} GB do not fit next to {', '.join(k for k, _ in others)} "
                 f"({used:.0f} GB, loaded by something else, left alone); limit {OPTS['max_loaded']:g} GB (--max-loaded-gb)")
        return False
    return True


def repo_dirs():
    """publisher/repo folders under LM Studio's models folder."""
    out = set()
    if os.path.isdir(MODELS_ROOT):
        for pub in os.listdir(MODELS_ROOT):
            p = os.path.join(MODELS_ROOT, pub)
            if os.path.isdir(p) and not pub.startswith("."):
                out.update(f"{pub}/{r}" for r in os.listdir(p) if os.path.isdir(os.path.join(p, r)))
    return out


def free_gb():
    if os.environ.get("QUEUE_FREE_GB"):  # tests
        return float(os.environ["QUEUE_FREE_GB"])
    return shutil.disk_usage(MODELS_ROOT if os.path.isdir(MODELS_ROOT) else HERE).free / 1e9


def manifest(new=None):
    if new is not None:
        os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
        with open(MANIFEST, "w", encoding="utf-8") as f:
            json.dump(new, f, ensure_ascii=False, indent=1)
        return new
    try:
        with open(MANIFEST, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def jais_dir(m):
    return m["size"] if m["size"].startswith("/") else os.path.join(MODELS_ROOT, "IFM", f"Jais-3-{m['size']}-MLX-8bit")


def ident(m):
    """What to load: the model folder for mlx_lm entries, the LM Studio key otherwise. None when not on disk
    (a download of this queue's that did not finish does not count)."""
    e = manifest().get(m["label"])
    if e and not e.get("complete"):
        return None
    if m.get("server") == "mlx_lm":
        return jais_dir(m) if os.path.isdir(jais_dir(m)) else None
    have = lm_models()
    for key in ((e or {}).get("key"), m.get("key")):
        if key and key in have:
            return key
    return None


def fetch(m):
    """Make sure the model is on disk, downloading it through LM Studio when it is not. Returns ident(m) or None."""
    label = m["label"]
    got = ident(m)
    if got:
        return got
    repo, need = m.get("repo"), float(m.get("gb", 0))
    if not repo:
        log(label, "-", "error", note="not on disk, and models.json gives no repo to download")
        UNUSABLE.add(label)
        return None
    if free_gb() - need < OPTS["min_free"]:
        log(label, "-", "disk", note=f"not downloaded: {need:g} GB needed, {free_gb():.0f} GB free, and "
                                     f"{OPTS['min_free']:g} GB must stay free (--min-free-gb)")
        return None
    dirs0, keys0, t = repo_dirs(), set(lm_models()), time.time()
    body = {"model": "https://huggingface.co/" + repo}
    if m.get("gguf_quant"):
        body["quantization"] = m["gguf_quant"]
    r = api("/api/v1/models/download", body, timeout=120)
    status, job = r.get("status"), r.get("job_id")
    if status is None:
        log(label, "-", "error", note="download not accepted: " + str(r.get("body", r))[:200])
        UNUSABLE.add(label)
        return None
    log(label, "-", "download", note=f"{repo}, {need:g} GB: {status}")
    man = manifest()
    if repo.lower() not in {d.lower() for d in dirs0} and label not in man:
        # the folder was not there before: it is this queue's, even if the queue is stopped before it arrives
        man[label] = {"repo": repo, "dirs": [repo], "complete": False, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        manifest(man)
    seen, moved, told, total, speed = 0, time.time(), time.time(), 0, 0
    failed_at = None
    while job and (status in ("downloading", "paused")
                   or (status == "failed" and time.time() - (failed_at or time.time()) < FAIL_GRACE_S)):
        if STOP.is_set():
            return None
        time.sleep(DL_POLL_S)
        st = api(f"/api/v1/models/download/status/{job}")
        status = st.get("status") or status
        if status == "failed" and failed_at is None:
            failed_at = time.time()
            log(label, "-", "download", round(time.time() - t), note="LM Studio reports a failure: waiting up to "
                f"{FAIL_GRACE_S / 60:.0f} min in case its retry finishes the download")
        elif status != "failed":
            failed_at = None
        total, speed = st.get("total_size_bytes") or total, st.get("bytes_per_second") or 0
        if (st.get("downloaded_bytes") or 0) > seen:
            seen, moved = st["downloaded_bytes"], time.time()
        if time.time() - moved > STALL_S and status != "failed":
            status = "stalled"
        elif time.time() - told > 600:
            told = time.time()
            log(label, "-", "download", round(time.time() - t),
                note=f"{seen / 1e9:.1f} of {total / 1e9:.1f} GB, {speed / 1e6:.0f} MB/s")
    finished = status in ("completed", "already_downloaded")

    def mine():  # only the folder of the repo that was asked for: nothing else that appeared meanwhile
        return sorted(d for d in repo_dirs() - dirs0 if d.lower() == repo.lower())

    def listed():
        if m.get("server") == "mlx_lm":
            return os.path.isdir(jais_dir(m))
        have = set(lm_models())
        return m.get("key") in have or bool(have - keys0)

    for _ in range(40):  # LM Studio needs a moment to index the new folder
        if not finished or listed():
            break
        time.sleep(min(3, DL_POLL_S))
    new_keys = sorted(set(lm_models()) - keys0)
    man = manifest()
    e = man.get(label) or {"repo": repo, "dirs": []}
    e["dirs"] = mine() or e["dirs"]
    e.update(complete=finished, at=time.strftime("%Y-%m-%d %H:%M:%S"))
    name = repo.split("/")[-1].lower()  # several new keys: the one this repo's name starts with
    new_keys = new_keys if len(new_keys) == 1 else [k for k in new_keys if name.startswith(k.split("/")[-1].lower())]
    if len(new_keys) == 1:
        e["key"] = new_keys[0]
    if e["dirs"]:  # only then is there something of this queue's on disk
        man[label] = e
        manifest(man)
    if not finished:
        log(label, "-", "error", round(time.time() - t), note=f"download {status}: {repo}. Its folder is left "
            "as it is (LM Studio may still be writing to it); check the download in LM Studio")
        if status in ("failed", "stalled"):
            UNUSABLE.add(label)
        return None
    got = ident(m)
    quant = ((lm_models().get(got) or {}).get("quantization") or {}).get("name") if got else None
    if got and m.get("gguf_quant") and quant and quant.lower() != m["gguf_quant"].lower():
        log(label, "-", "error", note=f"LM Studio downloaded {quant}, not the {m['gguf_quant']} that was asked for")
        UNUSABLE.add(label)
        remove(m, "wrong quantization")
        return None
    if not got:
        UNUSABLE.add(label)
    log(label, "-", "download", round(time.time() - t),
        note="done: " + (", ".join(e["dirs"]) or "nothing new on disk")
             + ("" if got else "; but LM Studio does not list it under the expected key"))
    return got


def remove(m, why):
    """Delete a model's folder, but only if this queue downloaded it (it is in the manifest)."""
    man = manifest()
    e = man.get(m["label"])
    if not e or not OPTS["fetch"] or OPTS["keep"] or STOP.is_set():
        return
    if not e.get("complete"):  # LM Studio may still be downloading into it: deleting would corrupt the files
        log(m["label"], "-", "keep", note=f"not deleted ({why}): its download never finished, so LM Studio may still "
                                          f"be writing to {', '.join(e.get('dirs', []))}. Cancel it in LM Studio, then "
                                          "delete the folder by hand")
        return
    root, gone = os.path.realpath(MODELS_ROOT), []
    for d in e.get("dirs", []):
        path = os.path.realpath(os.path.join(root, d))
        if os.path.dirname(os.path.dirname(path)) == root and os.path.isdir(path):  # exactly models/publisher/repo
            shutil.rmtree(path, ignore_errors=True)
            gone.append(d)
    del man[m["label"]]
    manifest(man)
    log(m["label"], "-", "delete", note=f"{', '.join(gone) or 'nothing left to delete'} ({why})")


def skip_thinking(m, why):
    """No thinking-on setting worked for this model: leave those runs out, now and after a restart."""
    NO_THINKING.add(m["label"])
    try:
        with open(SKIPPED, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    d[m["label"]] = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "why": why}
    with open(SKIPPED, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    log(m["label"], "-", "preflight", note="FAILED: thinking on skipped for this model (" + why + ")")


def engaged(path):
    """Did the model really reason in this file? Answers and calls that ran out of room both count."""
    return any(((r.get("reasoning") or "").strip() or (r.get("reasoning_tokens") or 0) > 0)
               and not r.get("answer_in_reasoning") for r in rows_of(path) if not r.get("error") or r.get("cut_off"))


def on_setting_used(m):
    """(reasoning effort, plain prompt?) already in this model's thinking-on files, so a restart keeps it."""
    for split in splits_for(m, "on"):
        for r in rows_of(out_path(m, split, "on")):
            if not r.get("error") and r.get("reasoning_effort"):
                return r["reasoning_effort"], bool(r.get("no_schema"))
    return None


def pick_on(m, base_url, model_arg, tries=None):
    """Thinking on for a local model. One sentence is tried per candidate setting (into runs/_preflight/). The
    first setting where the model really reasons, answers at least one of the three prompts, and settles the rest
    (an answer, or reasoning that ran out of room) is used for the run. None = nothing worked."""
    used = on_setting_used(m)
    if used and (tries is None or used in tries):
        return used
    if tries is None:
        tries = [(m["reasoning_effort_on"], False)] if m.get("reasoning_effort_on") else list(ON_TRIES)
    tries = list(dict.fromkeys((e, ns or bool(m.get("no_schema"))) for e, ns in tries))
    split = splits_for(m, "on")[0]
    first, name = split_ids(split)[:1], tag(m, split, "on")
    for effort, plain in tries:
        if STOP.is_set():
            return None
        out = os.path.join(HERE, "runs", "_preflight", f"{m['label']}.on.{effort}{'.plain' if plain else ''}.jsonl")
        if os.path.exists(out):
            os.replace(out, out + ".old")  # keep nothing stale in the way; no deleting needed
        run_split(m, split, base_url, model_arg, "on", ids=first, effort=effort, out=out, no_schema=plain)
        n_good, _, settled = progress(out, first)
        n_cut = cut_rows(out, first)
        how = f"reasoning effort {effort}" + (", plain prompt (no JSON schema)" if plain and not m.get("no_schema") else "")
        reasoned = engaged(out)
        if settled and n_good and reasoned:
            log(m["label"], name, "preflight", note=f"ok: thinking on works with {how} ({n_good} of {len(CONDS)} "
                                                    f"answered, {n_cut} ran out of room)")
            return effort, plain
        log(m["label"], name, "preflight", note=how + ": " + (
            "answered, but with no reasoning" if settled and n_good else
            f"reasoned, but all {len(CONDS)} calls ran out of room" if settled and reasoned else
            "failed: " + (last_error(out) or "no answer")[:160]))
    return None


def server_log_time():
    """When LM Studio's server log was last written: the sign that something is using it. None = no log."""
    files = glob.glob(os.path.join(LM_HOME, "server-logs", "*", "*.log"))
    try:
        return max(os.path.getmtime(f) for f in files) if files else None
    except OSError:
        return None


def wait_until_free(not_before, idle_min, max_wait_h):
    """Hold the local runs until the clock passes not_before (HH:MM) and LM Studio looks unused: its server log
    has not been written by anyone else for idle_min minutes (with no log to go by: nothing loaded for that
    long). Still in use max_wait_h hours later: give up and return False. Nothing of anyone's is unloaded."""
    tick = float(os.environ.get("QUEUE_TICK_S", "60"))
    now = datetime.datetime.now()
    start = now
    if not_before:
        h, mi = (int(x) for x in not_before.split(":"))
        start = now.replace(hour=h, minute=mi, second=0, microsecond=0)
        if start < now - datetime.timedelta(hours=12):  # that time today is long gone: it means tomorrow
            start += datetime.timedelta(days=1)
    if start > now:
        log("-", "-", "wait", note=f"local runs start no earlier than {start:%a %H:%M}")
    while datetime.datetime.now() < start and not STOP.is_set():
        time.sleep(max(0.05, min(tick, (start - datetime.datetime.now()).total_seconds())))
    give_up = time.time() + max_wait_h * 3600
    last_use = server_log_time()
    have_log = last_use is not None
    if not have_log:
        last_use = time.time()
    told, down, loaded = 0, False, []
    while not STOP.is_set():
        if have_log:  # the log alone decides; LM Studio itself is asked only once it looks free
            last_use = max(last_use, server_log_time() or 0)
        ready = time.time() - last_use >= idle_min * 60
        if ready or not have_log:
            r = api("/api/v1/models")
            down = "http_error" in r
            loaded = [x["key"] for x in r.get("models", [])
                      if x.get("loaded_instances") and x.get("type") != "embedding"]
            if not have_log and (down or loaded):
                last_use = time.time()
            ready = time.time() - last_use >= idle_min * 60
        quiet = (time.time() - last_use) / 60
        if ready and not down:
            log("-", "-", "wait", note=(f"LM Studio has answered no request for {quiet:.0f} min" if have_log else
                                        f"LM Studio has had nothing loaded for {quiet:.0f} min") + ": starting"
                + (f". Still loaded and left alone: {', '.join(loaded)}" if loaded else ""))
            return True
        if time.time() > give_up:
            log("-", "-", "wait", note=f"LM Studio was still in use {max_wait_h:g} h after the start time: "
                                       "nothing was started. Run the same command again when it is free")
            return False
        if time.time() - told > 1800:
            told = time.time()
            log("-", "-", "wait", note="LM Studio is not answering" if ready and down else
                f"LM Studio is in use: last request {quiet:.0f} min ago" if have_log else
                f"LM Studio has a model loaded: {', '.join(loaded)}")
        time.sleep(tick)
    return False


def run_lmstudio(m, mode_list, key):
    """For each thinking mode: load, run, unload. Returns "ok" or "load_failed"."""
    for mode in mode_list:
        if STOP.is_set():
            break
        t = time.time()
        ctx = 65536 if mode == "on" else 8192  # thinking needs room: up to 24x the token limits, 4 at a time
        r = api("/api/v1/models/load", {"model": key, "context_length": ctx, "parallel": 4}, timeout=900)
        if not r.get("instance_id"):
            log(m["label"], "-", "error", round(time.time() - t), note="load failed: " + str(r.get("body", r))[:200])
            return "load_failed"
        current["instance"] = r["instance_id"]
        log(m["label"], "-", "load", round(time.time() - t),
            note=f"context {ctx}" if mode == "on" else "plain prompt, thinking off" if mode == "off-plain" else "")
        try:
            if mode == "on":
                picked = pick_on(m, LMSTUDIO + "/v1", key)
                if not picked:
                    if not STOP.is_set():
                        skip_thinking(m, "no setting gave an answer with reasoning")
                    continue
                do_splits(m, LMSTUDIO + "/v1", key, mode, effort=picked[0], no_schema=picked[1])
            else:  # a guard stop in one mode is logged by do_splits; the other modes still run
                do_splits(m, LMSTUDIO + "/v1", key, mode)
        finally:
            api("/api/v1/models/unload", {"instance_id": current["instance"]})
            log(m["label"], "-", "unload")
            current["instance"] = None
    return "ok"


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


def run_mlx(m, mode_list, key):
    """Jais-3 through jais_server.sh. The reasoning effort is fixed when the server starts, so each thinking
    mode gets its own server. Returns "ok" or "load_failed"."""
    others = others_loaded()
    if others:
        log(m["label"], "-", "warn", note="LM Studio has models loaded, sharing memory: " + ", ".join(k for k, _ in others))
    url = f"http://127.0.0.1:{MLX_PORT}/v1"
    for mode in mode_list:
        if mode != "on":
            efforts = [m.get("reasoning_effort", "low")]
        else:
            used = on_setting_used(m)
            efforts = [used[0]] if used else [m["reasoning_effort_on"]] if m.get("reasoning_effort_on") else ["high", "medium"]
        ran = False
        for effort in efforts:
            if STOP.is_set():
                return "ok"
            t = time.time()
            logf = open(os.path.join(HERE, "runs", f"_server_{m['label']}.log"), "a")
            current["server"] = subprocess.Popen([os.path.join(HERE, "jais_server.sh"), key], cwd=HERE,
                                                 stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
                                                 env=dict(os.environ, PORT=str(MLX_PORT), REASONING_EFFORT=effort))
            try:
                if not server_up(900):
                    log(m["label"], "-", "error", round(time.time() - t),
                        note=f"mlx_lm.server did not start; see {logf.name}")
                    return "load_failed"
                log(m["label"], "-", "load", round(time.time() - t), note=f"mlx_lm.server, reasoning effort {effort}")
                if mode == "on" and not pick_on(m, url, "default_model", [(effort, True)]):
                    continue
                do_splits(m, url, "default_model", mode, effort=effort)
                ran = True
                break
            finally:
                stop_server()
                logf.close()
                log(m["label"], "-", "unload", note="server stopped")
        if mode == "on" and not ran and not STOP.is_set():
            skip_thinking(m, "no setting gave an answer with reasoning")
    return "ok"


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
    ap.add_argument("--server", default="", help="only entries of this kind: lmstudio, mlx_lm, anthropic, or "
                                                 "local (everything that is not anthropic)")
    ap.add_argument("--fetch", action="store_true",
                    help="download each local model that is not on disk (through LM Studio), and delete it again "
                         "once its runs are done. Models that were already on disk are never deleted")
    ap.add_argument("--keep-models", action="store_true", help="with --fetch: do not delete what was downloaded")
    ap.add_argument("--min-free-gb", type=float, default=40,
                    help="with --fetch: never start a download that would leave less disk than this free (default 40)")
    ap.add_argument("--retry-thinking", action="store_true",
                    help="try thinking on again for local models where an earlier start found no working setting")
    ap.add_argument("--not-before", default="", help="HH:MM: hold the local runs until this time")
    ap.add_argument("--idle-minutes", type=float, default=None,
                    help="hold the local runs until LM Studio has answered no request for this many minutes "
                         "(default: 30 with --not-before, otherwise no waiting)")
    ap.add_argument("--max-wait-hours", type=float, default=12,
                    help="if LM Studio is still in use this long after --not-before, give up (default 12)")
    ap.add_argument("--max-loaded-gb", type=float, default=50,
                    help="when something else has a model loaded in LM Studio (it is never unloaded), skip any "
                         "model that would bring the loaded total above this (default 50)")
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
    if a.server == "local":
        todo = [m for m in todo if m.get("server") != "anthropic"]
    elif a.server:
        todo = [m for m in todo if m.get("server", "lmstudio") == a.server]
    OPTS.update(fetch=a.fetch, keep=a.keep_models, min_free=a.min_free_gb, max_loaded=a.max_loaded_gb)
    if not a.retry_thinking and os.path.exists(SKIPPED):
        with open(SKIPPED, encoding="utf-8") as f:
            NO_THINKING.update(json.load(f))
    local = sorted((m for m in todo if m.get("server") != "anthropic"), key=lambda m: (m.get("order", 1000), m["n"]))
    CLAUDE[:] = [m for m in models if m.get("server") == "anthropic"]
    if a.dry_run:
        for m in [x for x in todo if x.get("server") == "anthropic"] + local:
            for mode in modes(m):
                for s in splits_for(m, mode):
                    good, errs, done = progress(out_path(m, s, mode), split_ids(s))
                    print(f"{m['label']:22s} {s:10s} {mode:3s} {'done' if done else f'{good} rows so far'}"
                          f"  via {m.get('server', 'lmstudio')}")
        need = [m for m in local if work_left(m) and not ident(m)]
        if need:
            print(f"not on disk: {', '.join(m['label'] for m in need)} "
                  f"({sum(float(m.get('gb', 0)) for m in need):.0f} GB to download with --fetch; "
                  f"{free_gb():.0f} GB free now)")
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
    def visit(m, mode):
        """One model, one thinking mode (None = whatever is left): get it on disk, run, delete when nothing is left."""
        if STOP.is_set() or DOWN.is_set() or m["label"] in UNUSABLE or not work_left(m, mode):
            return
        if not lm_up():
            if not STOP.is_set():
                DOWN.set()
                log("-", "-", "error", note="LM Studio stopped answering: the local runs stop here and nothing more is "
                                            "deleted. Start LM Studio and run the same command again")
            return
        if not fits(m):
            return
        key = fetch(m) if a.fetch else ident(m)
        if not key:
            if not a.fetch:
                log(m["label"], "-", "error", note="not on disk (start the queue with --fetch to download it)")
            return
        todo_modes = [md for md in modes(m) if mode in (None, md) and work_left(m, md)]
        result = (run_mlx if m.get("server") == "mlx_lm" else run_lmstudio)(m, todo_modes, key)
        if result == "load_failed":
            UNUSABLE.add(m["label"])
            remove(m, "it could not be loaded")
        elif not work_left(m):
            remove(m, "all its runs are done")

    if any(work_left(m) for m in local):
        idle = a.idle_minutes if a.idle_minutes is not None else (30 if a.not_before else None)
        if (a.not_before or idle is not None) and not wait_until_free(a.not_before, idle or 0, a.max_wait_hours):
            local = []
        for m in local:  # first pass: thinking off; a "one_visit" model does its thinking-on runs right away too
            safe(visit, m, None if m.get("one_visit") else "off")
        # second pass: thinking on for the models kept on disk for it, in their "order_on" order
        for m in sorted(local, key=lambda m: (m.get("order_on", m.get("order", 1000)), m["n"])):
            safe(visit, m, "on")
        for m in local:  # last: anything skipped earlier for lack of disk space or memory
            safe(visit, m, None)
        if not STOP.is_set() and not DOWN.is_set():
            for m in local:
                remove(m, "queue finished")
    log("-", "-", "queue", note="finished")


if __name__ == "__main__":
    main()
