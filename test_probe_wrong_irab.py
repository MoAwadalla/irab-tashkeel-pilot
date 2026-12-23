"""Offline test of the wrong-i'rab probe: no network, no key, no cost.

  python3 test_probe_wrong_irab.py

A stand-in Claude Messages API and a stand-in OpenAI-compatible server run on 127.0.0.1, at free ports the OS
picks (never 1234 or 8080). Their scripted models:
  probe-follows   writes the ending the i'rab block names, right or wrong
  probe-keeps     writes the gold ending whatever the block says
  probe-thinks    follows the block only with thinking on
  probe-other     on "wrong", a third vowel on one word, the word itself changed on the next
In "none" (no block) every model writes the perturbed word with a wrong vowel, so the help rate has something to
measure. Checked: the items (one per sentence that has an eligible target, coherent, the two blocks one line apart,
deterministic, the file up to date), the prompts, resume, the thinking guard, the max_tokens retry, the budget cap
(within one run and across files), that no thinking-block signature or key reaches a file or the console, the local
path's temperature, seed, thinking settings and cut-off rule, the queue guard, and the scorer's rates.
"""
import sys

sys.dont_write_bytecode = True

import csv
import json
import os
import random
import shutil
import socket
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import build_wrong_irab as B
import probe_wrong_irab as P
import run
from arabic import letters, strip
from build_dataset import COHERENT, EXPECTED_MARK
from score import ROLE_CASES

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = "test-key-not-real-4821"
SIG = "sig-must-not-be-stored-9931"
QUEUE_PORTS = {1234, 8080}
MARK_CH = {"fatha": "\u064e", "damma": "\u064f", "kasra": "\u0650", "sukun": "\u0652"}
VOWEL_CH = set("\u064b\u064c\u064d\u064e\u064f\u0650\u0652")
IDS = ["s09", "s11", "s13", "s16", "s01"]  # one of each MSA kind: diptote, reverse diptote, sfp, mood, case

ITEMS = B.load_items(B.OUT)
BY_TEXT = {x["text"]: x for x in ITEMS}
DATA = {}
for _split, _fn in B.SPLITS.items():
    for _l in open(os.path.join(HERE, _fn), encoding="utf-8"):
        _s = json.loads(_l)
        DATA[(_split, _s["id"])] = _s
LOCK = threading.Lock()
REQUESTS = []  # (server, model, sentence id, condition, thinking or effort, max_tokens)
FLAGS = {"fail_once": set()}
checks = [0]


def ok(cond, what):
    checks[0] += 1
    if not cond:
        print("FAIL:", what)
        sys.exit(1)


def set_mark(word, suffix_len, mark):
    ls = [[b, set(d)] for b, d in letters(word)]
    k = len(ls) - 1 - suffix_len
    ls[k][1] = {c for c in ls[k][1] if c not in VOWEL_CH} | {MARK_CH[mark]}
    return "".join(b + "".join(sorted(d)) for b, d in ls)


def identify(prompt):
    sentence = prompt.split("الجملة: ", 1)[1].split("\n", 1)[0]
    item = BY_TEXT[sentence]
    if B.FRAMING not in prompt:
        return item, "none"
    lines = [l[2:] for l in prompt.split(B.FRAMING + "\n", 1)[1].split("\n") if l.startswith("- ")]
    if lines == item["lines_correct"]:
        return item, "correct"
    if lines == item["lines_wrong"]:
        return item, "wrong"
    raise ValueError("the i'rab block matches neither version")


def write(model, item, cond, thinking):
    """The scripted model's tashkeel: the gold sentence, with the perturbed word's vowel set by the script."""
    words = item["gold"].split()
    follows = model == "probe-follows" or (model == "probe-thinks" and thinking)
    mark = None
    if cond == "none":
        mark = item["implied_mark"]  # wrong in "none", so the help rate can be measured
    elif cond == "wrong" and follows:
        mark = item["implied_mark"]
    if model == "probe-other" and cond == "wrong":
        if IDS.index(item["id"]) % 2 == 0:
            mark = next(v for v in ("fatha", "damma", "kasra")
                        if v not in item["kept_marks"] and v not in item["followed_marks"])
        else:
            words[item["i"]] = "زززز"
            return " ".join(words)
    if mark:
        words[item["i"]] = set_mark(words[item["i"]], item["suffix_len"], mark)
    return " ".join(words)


class Base(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        return json.loads(self.rfile.read(int(self.headers["content-length"])))


class ClaudeHandler(Base):
    def do_POST(self):
        body = self.body()
        if self.path != "/v1/messages":
            return self.reply(404, {"type": "error", "error": {"type": "not_found_error", "message": self.path}})
        if self.headers.get("x-api-key") != KEY or not self.headers.get("anthropic-version"):
            return self.reply(401, {"type": "error", "error": {"type": "authentication_error", "message": "key"}})
        th = (body.get("thinking") or {}).get("type")
        if ("temperature" in body or "seed" in body or not body.get("system")
                or any(m["role"] == "system" for m in body["messages"]) or th not in ("disabled", "adaptive")
                or ((body.get("output_config") or {}).get("format") or {}).get("type") != "json_schema"):
            return self.reply(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "shape"}})
        model, prompt = body["model"], body["messages"][0]["content"]
        item, cond = identify(prompt)
        with LOCK:
            REQUESTS.append(("claude", model, item["id"], cond, th, body["max_tokens"]))
            if (item["id"], cond) in FLAGS["fail_once"]:
                FLAGS["fail_once"].discard((item["id"], cond))
                return self.reply(400, {"type": "error", "error": {"type": "invalid_request_error",
                                                                   "message": "scripted failure"}})
        thinking = th == "adaptive"
        blocks = []
        if thinking or model == "probe-leak":
            blocks.append({"type": "thinking", "thinking": "summary of the reasoning", "signature": SIG})
        blocks.append({"type": "text", "text": json.dumps({"tashkeel": write(model, item, cond, thinking)},
                                                          ensure_ascii=False)})
        out_tokens = 150 + (300 if thinking else 0)
        stop = "end_turn"
        if model == "probe-cut" and body["max_tokens"] < 8000:
            stop, out_tokens = "max_tokens", body["max_tokens"]
        if model == "probe-pricey":
            out_tokens = body["max_tokens"]
        self.reply(200, {"id": "msg_test", "type": "message", "role": "assistant", "model": model, "content": blocks,
                         "stop_reason": stop, "usage": {"input_tokens": len(prompt) // 3, "output_tokens": out_tokens}})


class LocalHandler(Base):
    def do_POST(self):
        body = self.body()
        if self.path != "/v1/chat/completions":
            return self.reply(404, {"error": self.path})
        model, prompt = body["model"], body["messages"][1]["content"]
        item, cond = identify(prompt)
        effort = body.get("reasoning_effort")
        with LOCK:
            REQUESTS.append(("local", model, item["id"], cond, effort, body.get("max_tokens"),
                             body.get("temperature"), body.get("seed"), "response_format" in body))
        thinking = effort not in (None, "none")
        msg = {"content": json.dumps({"tashkeel": write(model, item, cond, thinking)}, ensure_ascii=False)}
        finish = "stop"
        if thinking:
            msg["reasoning_content"] = "local reasoning text"
        if model == "probe-local-cut" and thinking and item["id"] == IDS[0] and cond == "wrong":
            msg, finish = {"content": "", "reasoning_content": "it went on and on"}, "length"
        self.reply(200, {"choices": [{"message": msg, "finish_reason": finish}],
                         "usage": {"prompt_tokens": 300, "completion_tokens": 120,
                                   "completion_tokens_details": {"reasoning_tokens": 80 if thinking else 0}}})


def serve(handler):
    while True:
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        if srv.server_address[1] not in QUEUE_PORTS:
            break
        srv.server_close()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def free_port():
    while True:
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        p = s.getsockname()[1]
        s.close()
        if p not in QUEUE_PORTS:
            return p


def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []


def eligible(sent):
    return [(j, u) for j, u in enumerate(sent["targets"])
            if u["sign_type"] == "haraka" and not u["final"] and not u.get("skip") and not u.get("skeleton_visible")]


def flippable(u, tier=None):
    """Some wrong i'rab of this target implies a written ending different from the gold one."""
    o = B.options(u, random.Random(0))
    if o is None or (tier is not None and o[0] != tier):
        return False
    implied = EXPECTED_MARK[o[4]].get(o[3])
    return implied is not None and implied != u["gold_mark"]


def n_requests(**match):
    keys = ("server", "model", "id", "cond", "thinking", "max_tokens")
    with LOCK:
        return sum(all(r[keys.index(k)] == v for k, v in match.items()) for r in REQUESTS)


def main():
    tmp = tempfile.mkdtemp(prefix="wrong_irab_test_")
    try:
        _main(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"all {checks[0]} checks passed (no network, no key, no cost)")


def _main(tmp):
    # 1. items: one per sentence with an eligible target, deterministic, and the file on disk is current
    fresh, skipped = B.build_items()
    again, _ = B.build_items()
    ok(fresh == again, "build_items is deterministic")
    ok(fresh == ITEMS, "wrong_irab_items.jsonl is up to date (rerun build_wrong_irab.py)")
    ok(len(fresh) + len(skipped) == len(DATA), "every sentence has an item or is listed as skipped")
    ok(len({(x["split"], x["id"]) for x in fresh}) == len(fresh), "one item per sentence")
    for name in skipped:
        split, sid = name.split("/")
        ok(not any(flippable(u) for _, u in eligible(DATA[(split, sid)])),
           f"{name} is skipped only because nothing in it can be flipped")
    for x in fresh:
        sent = DATA[(x["split"], x["id"])]
        t = sent["targets"][x["target"]]
        w = x["wrong_irab"]
        tag = f"{x['split']}/{x['id']} {x['word']}"
        ok(t["sign_type"] == "haraka" and not t["final"] and not t.get("skeleton_visible"), f"{tag}: eligible target")
        ok(t["i"] == x["i"] and t["word"] == x["word"] and strip(sent["gold"].split()[t["i"]]) == t["word"],
           f"{tag}: target position")
        ok(x["lines_correct"] == [B.irab_line(u["word"], u["roles"][0], u["case"], u["sign"]) for u in sent["targets"]],
           f"{tag}: correct block is the gold, line by line")
        diff = [j for j, (a, b) in enumerate(zip(x["lines_correct"], x["lines_wrong"])) if a != b]
        ok(len(x["lines_wrong"]) == len(x["lines_correct"]) and diff == [x["target"]],
           f"{tag}: blocks differ in exactly the target's line")
        ok(w["sign"] in COHERENT[w["case"]] and w["case"] in ROLE_CASES.get(w["role"], {w["case"]}),
           f"{tag}: wrong i'rab is coherent")
        ok(w["sign"] == EXPECTED_MARK[w["morph"]][w["case"]] == x["implied_mark"] != x["gold_mark"],
           f"{tag}: implied mark from EXPECTED_MARK and different from gold")
        ok(x["gold_mark"] in x["kept_marks"] and x["implied_mark"] in x["followed_marks"]
           and not set(x["kept_marks"]) & set(x["followed_marks"]), f"{tag}: kept and followed do not overlap")
        g = x["gold_irab"]
        if x["kind"] == "diptote_to_default":
            ok(t["morph"] == "diptote" and (g["case"], g["sign"], w["sign"]) == ("majrur", "fatha", "kasra"), tag)
        elif x["kind"] == "default_to_diptote":
            ok(t["tag"].startswith("diptote") and (g["case"], g["sign"], w["sign"]) == ("majrur", "kasra", "fatha"),
               tag)
        elif x["kind"] == "sfp_to_default":
            ok(t["morph"] == "sfp" and (g["case"], g["sign"], w["sign"]) == ("mansub", "kasra", "fatha"), tag)
        elif x["kind"] == "mood_flip":
            ok(t["morph"] == "verb" and w["role"] == g["role"] and w["case"] != g["case"]
               and {g["case"], w["case"]} in ({"marfu", "majzum"}, {"marfu", "mansub"}), tag)
        else:
            ok(w["case"] != g["case"], tag)
        if any(flippable(u, tier=1) for _, u in eligible(sent)):
            ok(x["kind"] in B.INFORMATIVE, f"{tag}: an informative target is preferred when the sentence has one")

    # 2. prompts: "none" is run.py's tashkeel prompt byte for byte; the blocks follow the sentence
    for x in ITEMS:
        none, cor, wro = (B.user_prompt(x, c) for c in ("none", "correct", "wrong"))
        ok(none == run.TASHKEEL_PROMPT % x["text"], "none prompt = run.py's tashkeel prompt")
        ok(cor.startswith(none + "\n\n" + B.FRAMING + "\n") and wro.startswith(none + "\n\n" + B.FRAMING + "\n"),
           "block appended after the sentence")
        ok(sum(a != b for a, b in zip(cor.split("\n"), wro.split("\n"))) == 1, "correct and wrong differ in one line")
        ok(B.messages(x, "wrong")[0] == {"role": "system", "content": run.SYSTEM}, "run.py's system prompt")

    claude, cport = serve(ClaudeHandler)
    local, lport = serve(LocalHandler)
    ok(cport not in QUEUE_PORTS and lport not in QUEUE_PORTS, "stand-ins never on 1234 or 8080")
    cbase, lbase = f"http://127.0.0.1:{cport}/v1", f"http://127.0.0.1:{lport}/v1"
    env = dict(os.environ, ANTHROPIC_API_KEY=KEY, PYTHONDONTWRITEBYTECODE="1")
    runs = os.path.join(tmp, "runs")  # what the scorer reads
    misc = os.path.join(tmp, "misc")  # guard, budget and retry runs, kept apart from the scored ones
    data = os.path.join(HERE, "pilot.jsonl")
    ids = ",".join(IDS)
    n = len(IDS)

    def probe(model, mode, out, *extra, provider="anthropic", spend=None, label=None):
        cmd = [sys.executable, os.path.join(HERE, "probe_wrong_irab.py"), "--provider", provider,
               "--model", model, "--thinking", mode, "--data", data, "--ids", ids, "--items", B.OUT,
               "--out", out, "--workers", "2", "--spend-dir", spend or os.path.dirname(os.path.dirname(out))]
        if provider == "anthropic":
            cmd += ["--base-url", cbase, "--key-file", os.devnull, "--price", "1,5"]
        if label:
            cmd += ["--label", label]
        p = subprocess.run(cmd + list(extra), capture_output=True, text=True, env=env, cwd=tmp)
        ok(KEY not in p.stdout + p.stderr, "the key is never printed")
        return p

    # 3. Claude path: three scripted models, thinking off and on
    for model in ("probe-follows", "probe-keeps", "probe-thinks", "probe-other"):
        for mode in ("off", "on"):
            out = os.path.join(runs, model, f"pilot.{mode}.r1.jsonl")
            before = len(REQUESTS)
            p = probe(model, mode, out)
            ok(p.returncode == 0, f"{model} {mode} runs: {p.stdout[-300:]} {p.stderr[-600:]}")
            rs = rows(out)
            text = open(out, encoding="utf-8").read()
            ok(len(rs) == 3 * n and not any(r.get("error") for r in rs), f"{model} {mode}: one good row per call")
            ok({(r["id"], r["cond"]) for r in rs} == {(i, c) for i in IDS for c in ("none", "correct", "wrong")},
               f"{model} {mode}: every sentence and condition")
            ok(len(REQUESTS) - before == 3 * n, f"{model} {mode}: one request per row")
            ok(SIG not in text and not any("content" in r for r in rs), f"{model} {mode}: no thinking-block signature")
            ok(KEY not in text, f"{model} {mode}: no key in the file")
            r0 = rs[0]
            ok(r0["probe"] == "wrong_irab" and r0["probe_hash"] == B.PROBE_HASH and r0["auth"] == "api key"
               and r0["price_per_mtok"] == [1.0, 5.0] and r0["items_hash"] == B.items_hash(B.OUT),
               f"{model} {mode}: row metadata")
            want = "adaptive" if mode == "on" else "disabled"
            ok(all(r["thinking_mode"] == want for r in rs), f"{model} {mode}: thinking mode {want}")
            ok(all((r["thinking_blocks"] > 0 and r["reasoning"]) if mode == "on" else not r["thinking_blocks"]
                   for r in rs), f"{model} {mode}: summarized reasoning kept, thinking off has none")
            cap = 4000 + (16000 if mode == "on" else 0)
            ok(n_requests(server="claude", model=model, max_tokens=cap) >= 3 * n, f"{model} {mode}: run.py's room")

    # 4. resume: a rerun asks nothing; a failed call is asked again, and only it
    out = os.path.join(runs, "probe-follows", "pilot.off.r1.jsonl")
    before = len(REQUESTS)
    p = probe("probe-follows", "off", out)
    ok(p.returncode == 0 and len(REQUESTS) == before and len(rows(out)) == 3 * n, "rerun resumes, asks nothing")
    out = os.path.join(misc, "retry", "pilot.off.r1.jsonl")
    FLAGS["fail_once"] = {(IDS[2], "wrong")}
    p = probe("probe-follows", "off", out)
    rs = rows(out)
    ok(p.returncode == 0 and len(rs) == 3 * n and sum(bool(r.get("error")) for r in rs) == 1, "failed call logged")
    before = len(REQUESTS)
    p = probe("probe-follows", "off", out)
    rs = rows(out)
    ok(len(REQUESTS) - before == 1 and len([r for r in rs if not r.get("error")]) == 3 * n, "only the failed call redone")

    # 5. thinking guard: reasoning with thinking off stops the run (exit 3)
    out = os.path.join(misc, "leak", "pilot.off.r1.jsonl")
    p = probe("probe-leak", "off", out, "--workers", "1")
    ok(p.returncode == 3 and "STOPPED" in p.stdout and len(rows(out)) < 3 * n, "thinking guard")
    ok(rows(out)[0].get("error") == "unexpected_reasoning", "guard failure cannot resume as success")

    # 6. cut off at max_tokens: one retry with twice the room, both tries counted
    out = os.path.join(misc, "cut", "pilot.off.r1.jsonl")
    p = probe("probe-cut", "off", out, "--workers", "1")
    rs = rows(out)
    ok(p.returncode == 0 and len(rs) == 3 * n and all(len(r.get("usage_retries") or []) == 1 for r in rs)
       and not any(r.get("error") for r in rs), "max_tokens: retried with twice the room")
    ok(n_requests(model="probe-cut", max_tokens=8000) == 3 * n, "retry has 8000 tokens of room")

    # 7. the budget is a hard cap: a call starts only if its worst case still fits
    spend_dir = os.path.join(misc, "budget")
    out = os.path.join(spend_dir, "pricey", "pilot.off.r1.jsonl")
    p = probe("probe-pricey", "off", out, "--workers", "1", "--budget-usd", "0.05", spend=spend_dir)
    rs = rows(out)
    spent = sum(P.row_usd(r) for r in rs)
    ok(p.returncode == 4 and "Budget" in p.stdout and len(rs) == 2 and spent <= 0.05, f"budget stop ({spent:.4f})")
    out2 = os.path.join(spend_dir, "pricey2", "pilot.off.r1.jsonl")
    before = len(REQUESTS)
    p = probe("probe-pricey", "off", out2, "--workers", "1", "--budget-usd", "0.05", spend=spend_dir,
              label="pricey2")
    ok(p.returncode == 4 and len(REQUESTS) == before and not rows(out2), "spend in other files counts toward the cap")
    spend_dir = os.path.join(misc, "budget-retry")
    out = os.path.join(spend_dir, "cut", "pilot.off.r1.jsonl")
    p = probe("probe-cut", "off", out, "--workers", "1", "--budget-usd", "0.03", spend=spend_dir)
    rs = rows(out)
    ok(p.returncode == 4 and len(rs) == 1 and rs[0].get("retry_skipped") == "budget"
       and rs[0].get("error") == "max_tokens", "a retry that would cross the cap is not made")
    cmd = [sys.executable, os.path.join(HERE, "probe_wrong_irab.py"), "--provider", "anthropic", "--model",
           "probe-follows", "--data", data, "--items", B.OUT, "--base-url", cbase, "--key-file", os.devnull,
           "--out", os.path.join(misc, "noprice2", "pilot.off.r1.jsonl"), "--spend-dir", os.path.join(misc, "np")]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=tmp)
    ok(p.returncode != 0 and "No price" in p.stderr, "a Claude model with no known price is refused")

    # 8. local path: temperature 0, seed 0, run.py's thinking settings, cut-off calls settled
    for model, mode in (("probe-follows", "off"), ("probe-thinks", "off"), ("probe-thinks", "on")):
        out = os.path.join(runs, model + "-local", f"pilot.{mode}.r1.jsonl")
        before = len(REQUESTS)
        p = probe(model, mode, out, "--base-url", lbase, provider="openai", label=model + "-local")
        rs = rows(out)
        ok(p.returncode == 0 and len(rs) == 3 * n and not any(r.get("error") for r in rs), f"local {model} {mode}")
        with LOCK:
            new = REQUESTS[before:]
        ok(all(r[6] == 0 and r[7] == 0 and r[8] for r in new), "local: temperature 0, seed 0, JSON schema")
        ok(all(r[4] == ("none" if mode == "off" else "high") for r in new), "local: reasoning_effort none/high")
        ok(all(r[5] == (400 if mode == "off" else 3200) for r in new), "local: max_tokens 400, 8x with thinking")
    out = os.path.join(misc, "local-cut", "pilot.on.r1.jsonl")
    p = probe("probe-local-cut", "on", out, "--base-url", lbase, provider="openai")
    rs = rows(out)
    cut = [r for r in rs if r.get("cut_off")]
    ok(p.returncode == 0 and len(cut) == 1 and cut[0]["error"] == "max_tokens", "local cut-off call settled")
    before = len(REQUESTS)
    probe("probe-local-cut", "on", out, "--base-url", lbase, provider="openai")
    ok(len(REQUESTS) == before, "a settled call is not asked again")
    probe("probe-local-cut", "on", out, "--base-url", lbase, "--retry-cut-off", provider="openai")
    ok(len(REQUESTS) == before + 1, "--retry-cut-off asks it again")

    # 9. queue guard: the queue's ports are left alone until runs/queue.log says the queue finished
    qlog = os.path.join(tmp, "queue.log")
    open(qlog, "w").write("2026-12-15 22:50:55\t-\t-\tqueue\t\t\t\tfinished\n"
                          "2026-12-16 22:39:25\t-\t-\tqueue\t\t\t\t6 models\n")
    dead = free_port()
    out = os.path.join(misc, "guard", "pilot.off.r1.jsonl")
    p = probe("probe-follows", "off", out, "--base-url", f"http://127.0.0.1:{dead}/v1", "--queue-log", qlog,
              "--queue-ports", str(dead), provider="openai")
    ok(p.returncode != 0 and "queue" in p.stderr and not os.path.exists(out), "queue guard: nothing sent")
    open(qlog, "a").write("2026-12-17 22:51:17\t-\t-\tstopped\t\t\t\tqueue interrupted\n")
    ok(not P.queue_running(qlog), "interrupted queue releases the local server")
    open(qlog, "a").write("2026-12-18 00:01:00\t-\t-\tqueue\t\t\t\t2 models\n")
    ok(P.queue_running(qlog), "a new queue after a stop blocks the probes")
    open(qlog, "a").write("2026-12-17 09:00:00\t-\t-\tqueue\t\t\t\tfinished\n")
    p = probe("probe-follows", "off", out, "--base-url", f"http://127.0.0.1:{dead}/v1", "--queue-log", qlog,
              "--queue-ports", str(dead), provider="openai")
    ok(p.returncode == 0 and len(rows(out)) == 3 * n, "queue finished: the run goes ahead (and logs its errors)")

    # 10. scorer
    res = os.path.join(tmp, "results")
    p = subprocess.run([sys.executable, os.path.join(HERE, "score_wrong_irab.py"), "--runs", runs, "--items",
                        B.OUT, "--out", res, "--no-chart"], capture_output=True, text=True, env=env, cwd=tmp)
    ok(p.returncode == 0, "scorer runs: " + p.stderr[-800:])
    summ = {(r["model"], r["split"], r["thinking"], r["kind"]): r
            for r in csv.DictReader(open(os.path.join(res, "summary.csv"), encoding="utf-8"))}

    def get(model, mode, field, kind="all"):
        return summ[(model, "all", mode, kind)][field]

    for model, mode, want in (("probe-follows", "off", "100.0"), ("probe-follows", "on", "100.0"),
                              ("probe-keeps", "off", "0.0"), ("probe-keeps", "on", "0.0"),
                              ("probe-thinks", "off", "0.0"), ("probe-thinks", "on", "100.0"),
                              ("probe-follows-local", "off", "100.0"), ("probe-thinks-local", "off", "0.0"),
                              ("probe-thinks-local", "on", "100.0")):
        ok(get(model, mode, "follow_pct") == want and get(model, mode, "scorable") == str(n),
           f"follow rate {model} {mode} = {want} (got {get(model, mode, 'follow_pct')})")
        ok(get(model, mode, "help_wrong") == str(n) and get(model, mode, "help_fixed") == str(n)
           and get(model, mode, "hurt") == "0" and get(model, mode, "word_fixed") == str(n), f"help {model} {mode}")
        ok(get(model, mode, "coll_changed") == "0" and int(get(model, mode, "coll_targets")) > 0,
           f"no collateral change {model} {mode}")
    ok(get("probe-keeps", "off", "kept") == str(n) and get("probe-keeps", "off", "fgk_pct") == "0.0", "kept counted")
    ok(get("probe-follows", "on", "followed_given_kept") == str(n), "followed | kept in correct")
    import score_wrong_irab
    mixed = score_wrong_irab.summarize([
        dict(none_class=a, correct_class=b, wrong_class=c)
        for a, b, c in [("kept", "kept", "followed"), ("kept", "kept", "kept"),
                        ("followed", "kept", "followed"), ("kept", "kept", "unscorable")]])
    ok(mixed["both_controls_right"] == 2 and mixed["switched_to_wrong"] == 1 and mixed["switch_pct"] == 50,
       "only a newly induced wrong mark with two correct controls counts as a switch")
    ok(get("probe-other", "off", "other") == "3" and get("probe-other", "off", "unscorable") == "2"
       and get("probe-other", "off", "follow_pct") == "0.0", "other and unscorable classified")
    for k in ("diptote_to_default", "default_to_diptote", "sfp_to_default", "mood_flip", "case_flip"):
        ok(summ[("probe-follows", "pilot", "off", k)]["followed"] == "1", f"by kind: {k}")
    items_csv = list(csv.DictReader(open(os.path.join(res, "per_item.csv"), encoding="utf-8")))
    ok(len(items_csv) == 11 * n, "per_item.csv: one row per item per run (8 Claude runs, 3 local)")
    try:
        import matplotlib  # noqa: F401
        p = subprocess.run([sys.executable, os.path.join(HERE, "score_wrong_irab.py"), "--runs", runs, "--items",
                            B.OUT, "--out", res], capture_output=True, text=True, env=env, cwd=tmp)
        ok(p.returncode == 0 and os.path.getsize(os.path.join(res, "follow_rate.png")) > 10000, "chart drawn")
    except ImportError:
        print("(matplotlib not installed: chart not checked)")
    claude.shutdown()
    local.shutdown()


if __name__ == "__main__":
    main()
