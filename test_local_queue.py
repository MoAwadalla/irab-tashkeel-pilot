#!/usr/bin/env python3
"""Offline test of the unattended local queue (run_queue.py --server local --fetch). No model, no network.

A stand-in for LM Studio (model list, load, unload, download, chat) and a stand-in for jais_server.sh answer
every prompt with the gold, in a scratch copy of the repo with its own models folder. A clean pass means: the
queue downloads what is missing, runs thinking off and on in the right order, finds a thinking-on setting that
really reasons (or leaves those runs out), settles calls that were cut off, deletes exactly what it downloaded,
never touches a model that was already there or that something else loaded, and waits while LM Studio is in use.

  python3 test_local_queue.py
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run  # noqa: E402

ITEMS = {}
for _l in open(os.path.join(HERE, "pilot.jsonl"), encoding="utf-8"):
    _it = json.loads(_l)
    ITEMS[_it["text"]] = _it
AR_CASE = {v: k for k, v in run.CASES.items()}
AR_SIGN = {v: k for k, v in run.SIGNS.items()}
ALL = {"none", "low", "medium", "high", "xhigh", "on"}
# repo -> how the stand-in treats it
SPECS = {
    "pub/M-Once-MLX-8bit": dict(key="m-once-mlx", gb=10, thinks={"high", "medium"}),
    "pub/M-Kept-MLX-8bit": dict(key="m-kept-mlx", gb=12, thinks={"high"}, schema_blocks=True, cuts="s02"),
    "pub/M-Plain-GGUF": dict(key="m-plain", gb=8, quant="Q8_0", accepts={"none"}),
    "pub/M-WrongQ-GGUF": dict(key="m-wrongq", gb=8, quant="Q4_K_M"),
    "pub/M-NoLoad-MLX-8bit": dict(key="m-noload-mlx", gb=9, load_fails=True),
    "pub/M-DlFail-MLX-8bit": dict(key="m-dlfail-mlx", gb=9, download="failed"),
    "pub/M-Blip-GGUF": dict(key="m-blip", gb=8, quant="Q8_0", download="blip"),
    "local/M-Mine": dict(key="m-mine-mlx", gb=11, accepts={"none", "medium"}, thinks={"medium"}),
    "pub/M-NoThink-MLX-8bit": dict(key="m-nothink-mlx", gb=5),
    "local/Their-Model": dict(key="their-model", gb=12.8),
    "pub/M-Big-MLX-8bit": dict(key="m-big-mlx", gb=45),
    "pub/M-NoDisk-MLX-8bit": dict(key="m-nodisk-mlx", gb=30),
    "IFM/Jais-3-0.9B-MLX-8bit": dict(key="jais-3-0.9b-mlx", gb=1.2),
    # thinking-on edge cases: tashkeel needs more room than 8x gives; an answer missing or only in the reasoning;
    # a model that reasons only without the schema (for the thinking-off plain-prompt control)
    "pub/M-Verbose-MLX-8bit": dict(key="m-verbose-mlx", gb=5, thinks={"high"}, tash_needs=5000),
    "pub/M-Roomy-MLX-8bit": dict(key="m-roomy-mlx", gb=5, thinks={"high"}, tash_needs=5000),
    "pub/M-Odd-MLX-8bit": dict(key="m-odd-mlx", gb=5, thinks={"high"}, silent="s02", tail="s03"),
    "pub/M-Ctl-MLX-8bit": dict(key="m-ctl-mlx", gb=5, thinks={"high"}, schema_blocks=True),
}
BY_KEY = {sp["key"]: (repo, sp) for repo, sp in SPECS.items()}
STATE = dict(root="", loaded={}, jobs={}, loads=[], unloads=[], downloads=[], most=0, chats={}, requests=[])
LOCK = threading.Lock()


def gold(messages):
    user = next(m["content"] for m in messages if m["role"] == "user")
    it = ITEMS[user.split("الجملة: ", 1)[1].split("\n", 1)[0]]
    tashkeel = user.startswith(run.TASHKEEL_PROMPT[:12]) or messages[-1]["content"] == run.FOLLOWUP_TASHKEEL
    out = {"tashkeel": it["gold"]} if tashkeel else {"irab": [
        {"word": t["word"], "role": t["roles"][0], "case": AR_CASE[t["case"]], "sign": AR_SIGN[t["sign"]]}
        for t in it["targets"]]}
    return it, tashkeel, json.dumps(out, ensure_ascii=False)


def put(repo, complete=True):
    d = os.path.join(STATE["root"], repo)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "weights." + SPECS[repo].get("quant", "8bit")), "w").close()
    if complete:
        open(os.path.join(d, "complete"), "w").close()


def on_disk(repo):
    return os.path.exists(os.path.join(STATE["root"], repo, "complete"))


class JsonHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        return json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")


class LMStudio(JsonHandler):
    def do_GET(self):
        with LOCK:
            if self.path == "/api/v1/models":
                return self.reply(200, {"models": [
                    {"key": sp["key"], "type": "llm", "size_bytes": int(sp["gb"] * 1e9),
                     "quantization": {"name": sp.get("quant", "8bit")},
                     "loaded_instances": [{"id": sp["key"], "config": {"context_length": STATE["loaded"][sp["key"]]}}]
                     if sp["key"] in STATE["loaded"] else []}
                    for repo, sp in SPECS.items() if on_disk(repo)]})
            if self.path.startswith("/api/v1/models/download/status/"):
                j = STATE["jobs"][self.path.rsplit("/", 1)[1]]
                j["polls"] += 1
                how = SPECS[j["repo"]].get("download", "completed")
                if how == "blip" and j["status"] in ("downloading", "failed"):  # fails once, then LM Studio's retry finishes
                    j["status"] = "failed" if j["polls"] == 2 else "completed" if j["polls"] >= 4 else j["status"]
                    if j["status"] == "completed":
                        put(j["repo"])
                elif j["polls"] >= 2 and j["status"] == "downloading":
                    j["status"] = how
                    if j["status"] == "completed":
                        put(j["repo"])
                size = int(SPECS[j["repo"]]["gb"] * 1e9)
                return self.reply(200, {"job_id": j["id"], "status": j["status"], "total_size_bytes": size,
                                        "downloaded_bytes": min(size, j["polls"] * size // 2), "bytes_per_second": 5e7})
        self.reply(404, {"error": "no such path"})

    def do_POST(self):
        b = self.body()
        with LOCK:
            if self.path == "/api/v1/models/download":
                repo = b["model"].split("huggingface.co/", 1)[1]
                STATE["downloads"].append((repo, b.get("quantization")))
                if repo not in SPECS:
                    return self.reply(404, {"error": "model not found"})
                if on_disk(repo):
                    return self.reply(200, {"status": "already_downloaded"})
                j = {"id": f"job_{len(STATE['jobs'])}", "repo": repo, "polls": 0, "status": "downloading"}
                STATE["jobs"][j["id"]] = j
                if SPECS[repo].get("download") == "failed":
                    put(repo, complete=False)  # what a broken download leaves behind
                return self.reply(200, {"job_id": j["id"], "status": "downloading"})
            if self.path == "/api/v1/models/load":
                repo, sp = BY_KEY.get(b["model"], (None, None))
                if not repo or not on_disk(repo):
                    return self.reply(404, {"error": "model not found: " + b["model"]})
                if sp.get("load_fails"):
                    return self.reply(500, {"error": "failed to load model"})
                STATE["loaded"][sp["key"]] = b["context_length"]
                STATE["loads"].append((sp["key"], b["context_length"]))
                STATE["most"] = max(STATE["most"], len([k for k in STATE["loaded"] if k != "their-model"]))
                return self.reply(200, {"type": "llm", "instance_id": sp["key"], "status": "loaded"})
            if self.path == "/api/v1/models/unload":
                STATE["unloads"].append(b["instance_id"])
                STATE["loaded"].pop(b["instance_id"], None)
                return self.reply(200, {"instance_id": b["instance_id"]})
            if self.path == "/v1/chat/completions":
                if b["model"] not in STATE["loaded"]:
                    return self.reply(404, {"error": "model not loaded"})
                sp = BY_KEY[b["model"]][1]
                effort = b.get("reasoning_effort")
                if effort not in sp.get("accepts", ALL):
                    return self.reply(400, {"error": f"reasoning_effort {effort} is not supported"})
                it, tashkeel, text = gold(b["messages"])
                STATE["chats"][b["model"]] = STATE["chats"].get(b["model"], 0) + 1
                thinking = effort in sp.get("thinks", ()) and not (sp.get("schema_blocks") and "response_format" in b)
                STATE["requests"].append((b["model"], effort, "response_format" in b, b.get("max_tokens")))
                finish, rsn = "stop", "weighing the endings"
                if thinking and sp.get("cuts") == it["id"] and not tashkeel:
                    text, finish = "", "length"  # thought until the token limit
                elif thinking and tashkeel and (b.get("max_tokens") or 0) < sp.get("tash_needs", 0):
                    text, finish = "", "length"  # needs more room than it was given
                elif thinking and sp.get("silent") == it["id"] and not tashkeel:
                    text, rsn = "", "back and forth, and no decision"  # stopped without an answer
                elif thinking and sp.get("tail") == it["id"] and not tashkeel:
                    text, rsn = "", "weighing it all, then the answer:\n" + text  # answer left inside the reasoning
                elif "response_format" not in b:
                    text = "```json\n" + text + "\n```"
                msg = {"role": "assistant", "content": text}
                if thinking:
                    msg["reasoning_content"] = rsn
                return self.reply(200, {"choices": [{"message": msg, "finish_reason": finish}],
                                        "usage": {"prompt_tokens": 300, "completion_tokens": 90,
                                                  "completion_tokens_details": {"reasoning_tokens": 40 if thinking else 0}}})
        self.reply(404, {"error": "no such path"})


def fake_mlx(model_dir):
    """Stand-in for mlx_lm.server, started by the scratch repo's jais_server.sh."""
    if not os.path.isdir(model_dir):
        sys.exit("no such model folder: " + model_dir)
    effort = os.environ.get("REASONING_EFFORT", "low")
    with open(os.environ["FAKE_MLX_LOG"], "a", encoding="utf-8") as f:
        f.write(f"{effort}\t{model_dir}\n")

    class Mlx(JsonHandler):
        def do_GET(self):
            self.reply(200, {"data": [{"id": "default_model"}]})

        def do_POST(self):
            _, _, text = gold(self.body()["messages"])
            if effort != "low":
                text = "<ifm|think>\nweighing the endings\n</ifm|think>\n" + text
            self.reply(200, {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": 300, "completion_tokens": 90}})

    ThreadingHTTPServer(("127.0.0.1", int(os.environ["PORT"])), Mlx).serve_forever()


def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []


def good(path):
    return {(r["id"], r["cond"]) for r in rows(path) if not r.get("error")}


def free_port():
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        return so.getsockname()[1]


def entry(n, label, key, repo, gb, **kw):
    d = {"n": n, "label": label, "key": key, "quant": "8bit", "format": "mlx", "splits": ["pilot", "classical"],
         "status": "ok", "gb": gb, "order": n}
    if repo:
        d["repo"] = repo
    d.update(kw)
    return d


def scratch(tmp, name, models):
    q = os.path.join(tmp, name)
    os.makedirs(q)
    for f in ("run.py", "run_queue.py"):
        shutil.copy(os.path.join(HERE, f), q)
    with open(os.path.join(q, "jais_server.sh"), "w") as f:
        f.write('#!/bin/bash\nexec "$PYTHON" "$TEST_FILE" --fake-mlx "$1"\n')
    os.chmod(os.path.join(q, "jais_server.sh"), 0o755)
    its = list(ITEMS.values())
    for split, part in (("pilot", its[:3]), ("classical", its[3:5])):
        with open(os.path.join(q, split + ".jsonl"), "w", encoding="utf-8") as f:
            for it in part:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    json.dump(models, open(os.path.join(q, "models.json"), "w"))
    return q


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), LMStudio)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    tmp = tempfile.mkdtemp(prefix="local_queue_test_")
    home = os.path.join(tmp, "lmstudio")
    STATE["root"] = os.path.join(home, "models")
    logdir = os.path.join(home, "server-logs", "2026-12")
    os.makedirs(logdir)
    serverlog = os.path.join(logdir, "2026-12-13.1.log")
    open(serverlog, "w").close()
    os.utime(serverlog, (time.time() - 7200,) * 2)  # last request two hours ago
    put("local/M-Mine")
    put("local/Their-Model")
    STATE["loaded"]["their-model"] = 8192  # loaded by something else: never to be unloaded
    env = dict(os.environ, LMSTUDIO=f"http://127.0.0.1:{srv.server_address[1]}", LMSTUDIO_HOME=home,
               MLX_PORT=str(free_port()), QUEUE_DL_POLL_S="0.05", QUEUE_FAIL_GRACE_S="0.5", QUEUE_POLL_S="0.2", QUEUE_TICK_S="0.1",
               QUEUE_FREE_GB="300", FAKE_MLX_LOG=os.path.join(tmp, "mlx_starts.log"), PYTHON=sys.executable,
               TEST_FILE=os.path.abspath(__file__))
    env.pop("LMSTUDIO_MODELS", None)
    checks = [0]

    def ok(cond, what):
        checks[0] += 1
        if not cond:
            print("FAIL:", what)
            sys.exit(1)

    def queue(q, *args):
        p = subprocess.run([sys.executable, "run_queue.py", "--server", "local", *args], cwd=q, env=env,
                           capture_output=True, text=True)
        return p, open(os.path.join(q, "runs", "queue.log"), encoding="utf-8").read()

    def has(logtxt, label, event, text=""):
        return any(c[1] == label and c[3] == event and text in c[7]
                   for c in (l.split("\t") for l in logtxt.splitlines()) if len(c) > 7)

    TH = {"thinking": ["off", "on"], "thinking_splits": ["pilot"]}
    Q8 = {"quant": "Q8_0", "format": "gguf", "gguf_quant": "Q8_0"}
    q = scratch(tmp, "repo", [
        entry(1, "m-once", "m-once-mlx", "pub/M-Once-MLX-8bit", 10, one_visit=True, **TH),
        entry(2, "m-kept", "a-wrong-guess", "pub/M-Kept-MLX-8bit", 12, order_on=2, **TH),
        entry(3, "m-plain", "m-plain", "pub/M-Plain-GGUF", 8, **Q8),
        entry(4, "m-wrongq", "m-wrongq", "pub/M-WrongQ-GGUF", 8, **Q8),
        entry(5, "m-noload", "m-noload-mlx", "pub/M-NoLoad-MLX-8bit", 9),
        entry(6, "m-dlfail", "m-dlfail-mlx", "pub/M-DlFail-MLX-8bit", 9),
        entry(7, "m-mine", "m-mine-mlx", "", 11, order_on=1, **TH),
        entry(8, "j-small", "default_model", "IFM/Jais-3-0.9B-MLX-8bit", 1.2, server="mlx_lm", size="0.9B",
              reasoning_effort="low", no_schema=True, one_visit=True, **TH),
        entry(9, "m-nothink", "m-nothink-mlx", "pub/M-NoThink-MLX-8bit", 5, one_visit=True, **TH),
        entry(10, "m-big", "m-big-mlx", "pub/M-Big-MLX-8bit", 45),
        entry(11, "m-nodisk", "m-nodisk-mlx", "pub/M-NoDisk-MLX-8bit", 30),
        entry(12, "m-blip", "m-blip", "pub/M-Blip-GGUF", 8, **Q8),
        entry(13, "m-verbose", "m-verbose-mlx", "pub/M-Verbose-MLX-8bit", 5, one_visit=True, **TH),
        entry(14, "m-roomy", "m-roomy-mlx", "pub/M-Roomy-MLX-8bit", 5, one_visit=True, on_mult=24, **TH),
        entry(15, "m-odd", "m-odd-mlx", "pub/M-Odd-MLX-8bit", 5, one_visit=True, **TH),
        entry(16, "m-ctl", "m-ctl-mlx", "pub/M-Ctl-MLX-8bit", 5, one_visit=True, thinking=["off", "off-plain", "on"],
              thinking_splits=["pilot"]),
    ])
    runs = os.path.join(q, "runs")

    # 1. the whole queue, unattended
    p, logtxt = queue(q, "--fetch", "--min-free-gb", "275")  # 300 GB "free": room for all but the 30 GB model
    ok(p.returncode == 0 and has(logtxt, "-", "queue", "finished"), f"queue run\n{p.stdout[-900:]}{p.stderr[-600:]}")
    P, C = 9, 6  # rows in a complete pilot and classical file here (3 and 2 sentences, three prompts each)

    def done(label, off=True, on=None):
        if off:
            ok(len(good(f"{runs}/{label}/pilot.off.r1.jsonl")) == P and len(good(f"{runs}/{label}/classical.off.r1.jsonl")) == C,
               f"{label}: thinking-off runs complete")
        if on is not None:
            ok(len(good(f"{runs}/{label}/pilot.on.r1.jsonl")) == on, f"{label}: {on} good thinking-on rows")
            ok(not os.path.exists(f"{runs}/{label}/classical.on.r1.jsonl"), f"{label}: thinking on only where asked")

    # one visit: off, then on, then deleted
    done("m-once", on=P)
    on = [r for r in rows(f"{runs}/m-once/pilot.on.r1.jsonl") if not r.get("error")]
    ok({r["reasoning_effort"] for r in on} == {"high"} and all(r.get("reasoning") for r in on)
       and not any(r.get("no_schema") for r in on), "m-once: thinking on at effort high, with the schema, reasoning in every row")
    ok({r["reasoning_effort"] for r in rows(f"{runs}/m-once/pilot.off.r1.jsonl")} == {"none"}
       and not any(r.get("reasoning") for r in rows(f"{runs}/m-once/pilot.off.r1.jsonl")), "m-once: thinking off sends none")
    ok(has(logtxt, "m-once", "delete", "all its runs are done") and not os.path.exists(f"{STATE['root']}/pub/M-Once-MLX-8bit"),
       "m-once: deleted once done")
    # kept for the second pass; key found although models.json guessed wrong; schema blocks thinking -> plain prompt
    done("m-kept", on=P - 2)
    kept = rows(f"{runs}/m-kept/pilot.on.r1.jsonl")
    ok({r["reasoning_effort"] for r in kept} == {"high"} and all(r.get("no_schema") for r in kept),
       "m-kept: thinking on needed the plain prompt, and the rows say so")
    ok(has(logtxt, "m-kept", "preflight", "answered, but with no reasoning")
       and has(logtxt, "m-kept", "preflight", "ok: thinking on works with reasoning effort high, plain prompt"),
       "m-kept: the preflight says what it tried")
    cut = [(r["id"], r["cond"]) for r in kept if r.get("cut_off")]
    ok(sorted(cut) == [("s02", "explain_tashkeel"), ("s02", "irab")] and all(r["error"] == "max_tokens" for r in kept if r.get("cut_off")),
       f"m-kept: the cut-off call and the turn after it are settled, once each ({cut})")
    ok(has(logtxt, "m-kept", "done", "2 calls ran out of room"), "m-kept: the log counts the cut-off calls")
    ok(not has(logtxt, "m-kept", "retry"), "m-kept: a cut-off call is not asked again")
    ok(has(logtxt, "m-kept", "delete", "all its runs are done") and not os.path.exists(f"{STATE['root']}/pub/M-Kept-MLX-8bit"),
       "m-kept: deleted after its second visit")
    # GGUF: the quantization is asked for, and checked
    done("m-plain")
    ok(("pub/M-Plain-GGUF", "Q8_0") in STATE["downloads"], "m-plain: Q8_0 asked for by name")
    ok(not os.path.exists(f"{runs}/m-plain/pilot.on.r1.jsonl") and not os.path.exists(f"{STATE['root']}/pub/M-Plain-GGUF"),
       "m-plain: no thinking-on run; deleted")
    ok(has(logtxt, "m-wrongq", "error", "not the Q8_0") and not os.path.exists(f"{runs}/m-wrongq")
       and not os.path.exists(f"{STATE['root']}/pub/M-WrongQ-GGUF"), "m-wrongq: wrong quantization is not run, and is deleted")
    ok(STATE["downloads"].count(("pub/M-WrongQ-GGUF", "Q8_0")) == 1, "m-wrongq: not downloaded again in the same start")
    ok(has(logtxt, "m-noload", "error", "load failed") and has(logtxt, "m-noload", "delete", "could not be loaded")
       and not os.path.exists(f"{STATE['root']}/pub/M-NoLoad-MLX-8bit"), "m-noload: load failure is logged, model deleted")
    ok(has(logtxt, "m-dlfail", "error", "download failed") and has(logtxt, "m-dlfail", "keep", "never finished")
       and os.path.exists(f"{STATE['root']}/pub/M-DlFail-MLX-8bit") and not has(logtxt, "m-dlfail", "delete"),
       "m-dlfail: failed download logged and its folder left alone (LM Studio may still be writing), queue went on")
    ok(has(logtxt, "m-blip", "download", "LM Studio reports a failure") and len(good(f"{runs}/m-blip/pilot.off.r1.jsonl")) == P
       and has(logtxt, "m-blip", "delete", "all its runs are done"), "m-blip: a failure LM Studio recovers from is waited out")
    # a model that was already on disk: run, never deleted
    done("m-mine", on=P)
    ok({r["reasoning_effort"] for r in rows(f"{runs}/m-mine/pilot.on.r1.jsonl")} == {"medium"}
       and has(logtxt, "m-mine", "preflight", "reasoning effort high: failed"), "m-mine: effort high refused, medium used")
    ok(on_disk("local/M-Mine") and not has(logtxt, "m-mine", "delete") and not has(logtxt, "m-mine", "download"),
       "m-mine: already on disk, so neither downloaded nor deleted")
    # Jais through its own server: one server per thinking mode
    done("j-small", on=P)
    starts = [l.split("\t")[0] for l in open(env["FAKE_MLX_LOG"], encoding="utf-8").read().splitlines()]
    ok(starts == ["low", "high"], f"j-small: one server at low, then one at high ({starts})")
    js = rows(f"{runs}/j-small/pilot.on.r1.jsonl")
    ok(all(r.get("reasoning") for r in js) and all(r["parsed"] for r in js), "j-small: reasoning split from the answer")
    ok(not os.path.exists(f"{STATE['root']}/IFM/Jais-3-0.9B-MLX-8bit"), "j-small: deleted")
    # a model that never reasons: thinking on left out, and remembered
    done("m-nothink")
    ok(has(logtxt, "m-nothink", "preflight", "FAILED: thinking on skipped") and not good(f"{runs}/m-nothink/pilot.on.r1.jsonl"),
       "m-nothink: no thinking-on rows without reasoning")
    ok(len([1 for l in logtxt.splitlines() if "\tm-nothink\t" in l and "\tpreflight\t" in l and "no reasoning" in l]) == 6,
       "m-nothink: all six settings tried")
    ok("m-nothink" in json.load(open(f"{runs}/_thinking_skipped.json")) and not os.path.exists(f"{STATE['root']}/pub/M-NoThink-MLX-8bit"),
       "m-nothink: remembered, and deleted")
    # limits: memory next to someone else's model, disk
    ok(has(logtxt, "m-big", "memory", "do not fit next to their-model") and ("pub/M-Big-MLX-8bit", None) not in STATE["downloads"],
       "m-big: would not fit next to the model something else loaded, so not even downloaded")
    ok(has(logtxt, "m-nodisk", "disk", "not downloaded") and ("pub/M-NoDisk-MLX-8bit", None) not in STATE["downloads"],
       "m-nodisk: disk guard")
    # nothing of anyone else's touched; nothing of the queue's left
    ok("their-model" in STATE["loaded"] and "their-model" not in STATE["unloads"] and on_disk("local/Their-Model"),
       "the model something else loaded is still loaded and on disk")
    left = sorted(f"{a}/{b}" for a in os.listdir(STATE["root"]) for b in os.listdir(os.path.join(STATE["root"], a)))
    ok(left == ["local/M-Mine", "local/Their-Model", "pub/M-DlFail-MLX-8bit"],
       f"models folder is as it was before, plus the unfinished download ({left})")
    ok(list(json.load(open(f"{runs}/_downloads.json"))) == ["m-dlfail"], "only the unfinished download is still listed")
    ok(STATE["most"] == 1 and list(STATE["loaded"]) == ["their-model"], "one model of the queue's loaded at a time, none left")
    ok([c for k, c in STATE["loads"] if k == "m-once-mlx"] == [8192, 65536]
       and [c for k, c in STATE["loads"] if k == "m-plain"] == [8192], "context 8192 for off, 65536 for on")
    # thinking on: reasoning that runs out of room on some calls still passes the preflight
    vb = rows(f"{runs}/m-verbose/pilot.on.r1.jsonl")
    ok(has(logtxt, "m-verbose", "preflight", "ok: thinking on works with reasoning effort high (1 of 3 answered, 2 ran out of room)"),
       "m-verbose: preflight passes with one answer and two calls out of room")
    ok(sum(1 for r in vb if not r.get("error")) == 3 and sum(1 for r in vb if r.get("cut_off")) == 6
       and has(logtxt, "m-verbose", "done", "6 calls ran out of room or gave no answer"),
       "m-verbose: i'rab answered, tashkeel calls settled as out of room, and the log counts them")
    rm = rows(f"{runs}/m-roomy/pilot.on.r1.jsonl")
    ok(len(rm) == 9 and not any(r.get("error") for r in rm)
       and {mt for k, e, sc, mt in STATE["requests"] if k == "m-roomy-mlx" and e == "high"} >= {400 * 24},
       "m-roomy: on_mult 24 gives the room it needs (tashkeel limit 9600), nothing cut off")
    od = {(r["id"], r["cond"]): r for r in rows(f"{runs}/m-odd/pilot.on.r1.jsonl")}
    ok(od[("s02", "irab")].get("no_answer") and od[("s02", "irab")].get("cut_off")
       and od[("s02", "explain_tashkeel")].get("cut_off"), "m-odd: a call that stops with no answer is settled, and so is its explain turn")
    ok(od[("s03", "irab")].get("answer_from_reasoning_tail") and od[("s03", "irab")]["parsed"]
       and json.loads(od[("s03", "irab")]["raw"]) == od[("s03", "irab")]["parsed"]
       and not od[("s03", "explain_tashkeel")].get("error"), "m-odd: an answer left at the end of the reasoning is used")
    # the thinking-off plain-prompt control
    ctl = rows(f"{runs}/m-ctl/pilot.off-plain.r1.jsonl")
    ok(len(ctl) == 9 and all(r.get("no_schema") and r["thinking"] == "off" and not r.get("error") for r in ctl)
       and not os.path.exists(f"{runs}/m-ctl/classical.off-plain.r1.jsonl"),
       "m-ctl: off-plain control ran on the thinking-on splits, thinking off, no schema")
    ok(sum(1 for k, e, sc, mt in STATE["requests"] if k == "m-ctl-mlx" and e == "none" and not sc) == 9
       and [c for k, c in STATE["loads"] if k == "m-ctl-mlx"] == [8192, 8192, 65536]
       and all(r.get("no_schema") for r in rows(f"{runs}/m-ctl/pilot.on.r1.jsonl")),
       "m-ctl: control requests had no schema and no reasoning; thinking on then used the plain prompt")
    order = [k for k, c in STATE["loads"]]
    ok(order.index("m-plain") < order.index("m-mine-mlx") < order.index("m-nothink-mlx")
       and STATE["loads"][-2:] == [("m-mine-mlx", 65536), ("m-kept-mlx", 65536)],
       f"first pass in order; the kept models' thinking-on runs come last, in their order_on order ({STATE['loads']})")

    # 2. a restart does nothing that is already done
    chats, n_dl = dict(STATE["chats"]), len(STATE["downloads"])
    p, logtxt2 = queue(q, "--fetch", "--min-free-gb", "275")
    again = {r for r, _ in STATE["downloads"][n_dl:]}
    ok(p.returncode == 0 and STATE["chats"] == chats, "restart: no prompt is sent twice")
    ok(again == {"pub/M-WrongQ-GGUF", "pub/M-NoLoad-MLX-8bit", "pub/M-DlFail-MLX-8bit"},
       f"restart: only the three that failed are tried again, not the model without thinking ({again})")

    # 3. waiting while LM Studio is in use
    def tiny(name):
        return scratch(tmp, name, [entry(1, "m-plain", "m-plain", "pub/M-Plain-GGUF", 8, **Q8)])

    def touch_for(seconds):
        def go():
            end = time.time() + seconds
            while time.time() < end:
                os.utime(serverlog, None)
                time.sleep(0.03)
        t = threading.Thread(target=go, daemon=True)
        t.start()
        return t

    n_loads = len(STATE["loads"])
    q2 = tiny("wait")
    t0, th = time.time(), touch_for(1.5)
    p, lg = queue(q2, "--fetch", "--idle-minutes", "0.02", "--not-before", time.strftime("%H:%M"))
    ok(p.returncode == 0 and has(lg, "-", "wait", "LM Studio is in use") and has(lg, "-", "wait", "answered no request")
       and "Still loaded and left alone: their-model" in lg, "waiting: held while the server log was being written")
    ok(time.time() - t0 > 2.5 and len(good(f"{q2}/runs/m-plain/pilot.off.r1.jsonl")) == P,
       "waiting: started only 1.2 s after the last request, then ran")
    th.join()
    q3 = tiny("giveup")
    n_loads, n_dl = len(STATE["loads"]), len(STATE["downloads"])
    th = touch_for(3)
    p, lg = queue(q3, "--fetch", "--idle-minutes", "0.5", "--max-wait-hours", "0.0002")
    ok(p.returncode == 0 and has(lg, "-", "wait", "nothing was started") and len(STATE["loads"]) == n_loads
       and len(STATE["downloads"]) == n_dl, "still in use at the deadline: nothing downloaded, nothing loaded")
    th.join()

    # 4. without --fetch nothing is downloaded; with --keep-models nothing is deleted
    q4 = tiny("nofetch")
    n_dl = len(STATE["downloads"])
    p, lg = queue(q4)
    ok(has(lg, "m-plain", "error", "not on disk") and len(STATE["downloads"]) == n_dl, "no --fetch: no download")
    p, lg = queue(q4, "--fetch", "--keep-models")
    ok(len(good(f"{q4}/runs/m-plain/classical.off.r1.jsonl")) == C and on_disk("pub/M-Plain-GGUF")
       and not has(lg, "m-plain", "delete"), "--keep-models: run, and left on disk")

    # 5. LM Studio not answering: stop cleanly instead of failing every model in turn
    q5 = tiny("down")
    env["LMSTUDIO"], env["QUEUE_DOWN_S"] = f"http://127.0.0.1:{free_port()}", "0.3"
    p, lg = queue(q5, "--fetch")
    ok(p.returncode == 0 and has(lg, "-", "error", "LM Studio stopped answering") and not has(lg, "m-plain", "error"),
       "LM Studio down: the queue stops with one clear line")

    if os.environ.get("KEEP_TEST_DIR"):
        print("kept:", tmp)
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"Local queue: all {checks[0]} checks passed (stand-in LM Studio and Jais server, no network)")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--fake-mlx":
        fake_mlx(sys.argv[2])
    else:
        main()
