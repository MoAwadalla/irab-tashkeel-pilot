#!/usr/bin/env python3
"""Offline test of the Claude path in run.py and run_queue.py. No key, no network, no cost.

A local stand-in for the Messages API enforces the request rules read from Anthropic's docs on Dec 13, 2026
(no sampling parameters, which models accept which thinking setting, what a JSON schema may contain, thinking
blocks sent back unchanged) and answers every prompt with the gold. So a clean pass means: the requests are
well formed for all four models in both thinking modes, the answers survive the round trip, and score.py
gives them full marks.

  python3 test_claude_adapter.py
"""
import hashlib
import json
import os
import shutil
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
# thinking settings other than "adaptive" that each model accepts
ACCEPTS = {"claude-haiku-5-5": {"disabled"}, "claude-sonnet-5-5": {"between_tools"},
           "claude-opus-5-5": set(), "claude-fable-5-2": set(), "claude-haiku-5-5-leak": {"disabled"}}
DEFAULT_EFFORT = {"claude-haiku-5-5": "medium", "claude-opus-5-5": "medium"}
FLAGS = {"reject_prior_thinking": False, "reject_between_tools": False, "hiccups": 2, "delay": 0,
         "bearer_calls": 0}
SEEN = []  # (model, thinking type, effort) of every accepted request
LOCK = threading.Lock()


def sig(model, system, first_user):
    return hashlib.sha256(f"{model}|{system}|{first_user}".encode()).hexdigest()[:32]


def bad_schema(s, path="schema"):
    if isinstance(s, list):
        for i, x in enumerate(s):
            r = bad_schema(x, f"{path}[{i}]")
            if r:
                return r
    if not isinstance(s, dict):
        return None
    for k in ("maxLength", "minLength", "maxItems", "minimum", "maximum", "multipleOf"):
        if k in s:
            return f"{path}: '{k}' is not supported"
    if s.get("minItems", 0) not in (0, 1):
        return f"{path}: minItems above 1 is not supported"
    if s.get("type") == "object" and s.get("additionalProperties") is not False:
        return f"{path}: additionalProperties must be false"
    if "enum" in s and not all(isinstance(x, str) for x in s["enum"]):
        return f"{path}: enum values must be strings"
    for k, v in s.items():
        r = bad_schema(v, f"{path}.{k}")
        if r:
            return r
    return None


def check(headers, body):
    """Return an error message for a request the real API would answer with HTTP 400, else None."""
    if not headers.get("x-api-key") and not headers.get("authorization"):
        return "missing credentials"
    if headers.get("anthropic-version") != "2026-10-21":
        return "anthropic-version must be 2026-10-21"
    for k in ("temperature", "top_p", "top_k", "seed"):
        if k in body:
            return f"{k} is not accepted"
    model = body.get("model")
    if model not in ACCEPTS:
        return f"unknown model {model}"
    if not isinstance(body.get("max_tokens"), int) or body["max_tokens"] < 1:
        return "max_tokens required"
    if not isinstance(body.get("system", ""), str):
        return "system must be a string here"
    oc = body.get("output_config") or {}
    if set(oc) - {"effort", "format"}:
        return "unknown output_config field"
    effort = oc.get("effort") or DEFAULT_EFFORT.get(model, "high")
    if effort not in ("low", "medium", "high", "xhigh", "max"):
        return "bad effort"
    th = body.get("thinking") or {"type": "adaptive"}
    typ = th.get("type")
    if typ == "adaptive":
        if set(th) - {"type", "display"} or th.get("display", "omitted") not in ("summarized", "omitted"):
            return "bad adaptive thinking config"
    elif typ in ("disabled", "between_tools"):
        if typ not in ACCEPTS[model] or (typ == "between_tools" and FLAGS["reject_between_tools"]):
            return f"thinking.type {typ} is not supported on {model}"
        if set(th) != {"type"}:
            return f"thinking.type {typ} accepts no other field"
        if effort in ("xhigh", "max"):
            return f"{typ} needs effort high or below"
    else:
        return f"thinking.type {typ} is not accepted"
    if "format" in oc:
        f = oc["format"]
        if f.get("type") != "json_schema" or not isinstance(f.get("schema"), dict):
            return "bad output_config.format"
        err = bad_schema(f["schema"])
        if err:
            return err
    msgs = body.get("messages") or []
    if not msgs or [m.get("role") for m in msgs] != ["user", "assistant"][:1] * 1 + ["assistant", "user"] * ((len(msgs) - 1) // 2) \
            or len(msgs) % 2 == 0:
        return "messages must alternate user/assistant and end with user"
    if not isinstance(msgs[0]["content"], str):
        return "first user content must be text"
    want = sig(model, body.get("system", ""), msgs[0]["content"])
    for m in msgs:
        if m["role"] == "assistant" and isinstance(m["content"], list):
            kinds = [b.get("type") for b in m["content"]]
            if "text" not in kinds:
                return "assistant turn has no text block"
            for b in m["content"]:
                if b.get("type") == "thinking":
                    if FLAGS["reject_prior_thinking"]:
                        return "The block is bound to a different conversation"
                    if b.get("signature") != want or b.get("thinking") not in ("", "summary of the reasoning"):
                        return "thinking blocks cannot be modified"
    SEEN.append((model, typ, effort))
    return None


def answer(body):
    model, msgs = body["model"], body["messages"]
    first = msgs[0]["content"]
    if "الجملة: " not in first:  # not an eval prompt (the --check-key call): a plain one-word reply
        return {"id": "msg_test", "type": "message", "role": "assistant", "model": model,
                "content": [{"type": "text", "text": "ready"}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 12, "output_tokens": 1}}
    sentence = first.split("الجملة: ", 1)[1].split("\n", 1)[0]
    it = ITEMS[sentence]
    want_tashkeel = first.startswith(run.TASHKEEL_PROMPT[:12]) or msgs[-1]["content"] == run.FOLLOWUP_TASHKEEL
    if want_tashkeel:
        out = {"tashkeel": it["gold"]}
    else:
        out = {"irab": [{"word": t["word"], "role": t["roles"][0], "case": AR_CASE[t["case"]],
                         "sign": AR_SIGN[t["sign"]]} for t in it["targets"]]}
    th = body.get("thinking") or {"type": "adaptive"}
    effort = (body.get("output_config") or {}).get("effort") or DEFAULT_EFFORT.get(model, "high")
    blocks = []
    thinks = th["type"] == "adaptive" and not (effort == "low" and int(it["id"][1:]) % 2 == 0)  # low effort may skip it
    if thinks or model.endswith("-leak"):
        text = "summary of the reasoning" if th.get("display") == "summarized" else ""
        blocks.append({"type": "thinking", "thinking": text, "signature": sig(model, body.get("system", ""), first)})
    blocks.append({"type": "text", "text": json.dumps(out, ensure_ascii=False)})
    cut = body["max_tokens"] < 200
    return {"id": "msg_test", "type": "message", "role": "assistant", "model": model, "content": blocks,
            "stop_reason": "max_tokens" if cut else "end_turn", "usage": {"input_tokens": 500, "output_tokens": 200}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, obj, extra=()):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path != "/v1/messages":
            return self.reply(404, {"type": "error", "error": {"type": "not_found_error", "message": self.path}})
        with LOCK:
            hiccup = FLAGS["hiccups"]
            if hiccup:
                FLAGS["hiccups"] -= 1
        if hiccup == 2:
            return self.reply(429, {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}},
                              [("retry-after", "0")])
        if hiccup == 1:
            return self.reply(529, {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}},
                              [("retry-after", "0")])
        auth = self.headers.get("authorization") or ""
        if auth:  # a sign-in token: tok-1 runs out after four calls, tok-2 is its replacement
            with LOCK:
                FLAGS["bearer_calls"] += 1
                good = auth == "Bearer tok-2" or (auth == "Bearer tok-1" and FLAGS["bearer_calls"] <= 4)
            if not good:
                return self.reply(401, {"type": "error", "error": {"type": "authentication_error",
                                                                   "message": "token expired"}})
        with LOCK:
            err = check(self.headers, body)
        if err:
            return self.reply(400, {"type": "error", "error": {"type": "invalid_request_error", "message": err}})
        time.sleep(FLAGS["delay"])
        self.reply(200, answer(body))


def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    tmp = tempfile.mkdtemp(prefix="claude_adapter_test_")
    env = dict(os.environ, ANTHROPIC_API_KEY="test-key-not-real")
    ids = "s01,s02,s03"
    n_targets = sum(len(it["targets"]) for it in ITEMS.values() if it["id"] in ids.split(","))
    checks = [0]

    def ok(cond, what):
        checks[0] += 1
        if not cond:
            print("FAIL:", what)
            sys.exit(1)

    def harness(model, mode, out, extra=(), e=env, key_file=os.devnull):
        cmd = [sys.executable, os.path.join(HERE, "run.py"), "--provider", "anthropic", "--base-url", base,
               "--model", model, "--thinking", mode, "--data", os.path.join(HERE, "pilot.jsonl"), "--ids", ids,
               "--out", out, "--workers", "2", "--key-file", key_file, *extra]
        return subprocess.run(cmd, capture_output=True, text=True, env=e)

    # 1. schema: what the API rejects is stripped, the rest is intact
    s = run.claude_schema(run.irab_schema(3))
    ok(bad_schema(s) is None and s["properties"]["irab"]["items"]["properties"]["role"]["enum"] == run.ROLES,
       "claude_schema output")
    ok(bad_schema(run.irab_schema(3)) is not None, "the stand-in rejects the unconverted schema")

    # 2. every model, both modes: well-formed requests, all rows parsed, gold answers score 100%
    expect_off = {"claude-haiku-5-5": ("disabled", "medium"), "claude-sonnet-5-5": ("between_tools", "high"),
                  "claude-opus-5-5": ("adaptive", "low"), "claude-fable-5-2": ("adaptive", "low")}
    for model, (off_mode, off_effort) in expect_off.items():
        for mode in ("off", "on"):
            del SEEN[:]
            out = os.path.join(tmp, f"{model}.{mode}.jsonl")
            p = harness(model, mode, out)
            ok(p.returncode == 0, f"{model} {mode}: run.py exit {p.returncode}\n{p.stdout[-400:]}{p.stderr[-400:]}")
            rs = rows(out)
            ok(len(rs) == 9 and not any(r.get("error") for r in rs), f"{model} {mode}: 9 clean rows, got {len(rs)}")
            ok(all(r.get("parsed") for r in rs), f"{model} {mode}: every row parsed")
            want = (off_mode, off_effort) if mode == "off" else ("adaptive", "high")
            ok({(t, e) for _, t, e in SEEN} == {want}, f"{model} {mode}: sent {set(SEEN)}, wanted {want}")
            ok({r["thinking_mode"] for r in rs} == {want[0]} and {r["provider"] for r in rs} == {"anthropic"},
               f"{model} {mode}: rows carry the thinking mode")
            n_think = sum(1 for r in rs if r.get("thinking_blocks"))
            if want[0] != "adaptive":
                ok(n_think == 0, f"{model} off: no thinking blocks")
            elif mode == "on":
                ok(n_think == 9 and all(r.get("reasoning") for r in rs), f"{model} on: thinking in every row")
            else:
                ok(0 < n_think < 9, f"{model} off at low effort: thinking in some rows only ({n_think})")
            kept = [r for r in rs if r["cond"] == "explain_tashkeel" and r.get("prior_thinking")]
            irab_think = [r for r in rs if r["cond"] == "irab" and r.get("content")]
            ok(len(kept) == len(irab_think) and all(r["prior_thinking"] == "kept" for r in kept),
               f"{model} {mode}: explain turn resends thinking blocks unchanged")
            js = os.path.join(tmp, "score.json")
            sc = subprocess.run([sys.executable, os.path.join(HERE, "score.py"), "--data",
                                 os.path.join(HERE, "pilot.jsonl"), "--runs", out, "--brief", "--json", js],
                                capture_output=True, text=True)
            ok(sc.returncode == 0, f"score.py failed: {sc.stderr[-300:]}")
            S = json.load(open(js))
            for part in ("independent", "explain_first"):
                a, b = S[part]["irab_irab_ok"]
                c, d = S[part]["case_ending_acc"]
                ok(a == b == n_targets and c == d and d > 0, f"{model} {mode} {part}: gold answers must score 100% "
                                                             f"(i'rab {a}/{b}, endings {c}/{d})")

    # 3. rerun resumes: nothing new is sent
    del SEEN[:]
    p = harness("claude-haiku-5-5", "off", os.path.join(tmp, "claude-haiku-5-5.off.jsonl"))
    ok(p.returncode == 0 and not SEEN, "a finished file is not run again")

    # 4. thinking guard: a model that thinks although it was switched off stops the run with exit 3
    p = harness("claude-haiku-5-5-leak", "off", os.path.join(tmp, "leak.jsonl"))
    ok(p.returncode == 3 and "STOPPED" in p.stdout, f"guard exit code {p.returncode}")

    # 5. the API refuses an earlier turn's thinking blocks: that turn is resent as text and the row says so
    FLAGS["reject_prior_thinking"] = True
    out = os.path.join(tmp, "refused.jsonl")
    p = harness("claude-opus-5-5", "on", out)
    FLAGS["reject_prior_thinking"] = False
    ex = [r for r in rows(out) if r["cond"] == "explain_tashkeel"]
    ok(p.returncode == 0 and len(ex) == 3 and all(r.get("prior_thinking") == "dropped" and r.get("parsed") for r in ex),
       "fallback to a text-only earlier turn")

    # 6. cut-off answer: retried once with more room, then logged as an error so a rerun tries again
    r = run.chat_claude(base, "claude-haiku-5-5", [{"role": "user", "content": run.TASHKEEL_PROMPT % ITEMS_FIRST}],
                        run.TASHKEEL_SCHEMA, 100, "k", True, {"type": "disabled"}, None, {})
    ok(r["finish"] == "max_tokens", "stand-in cuts off small max_tokens")

    # 7. keys: none -> clear exit and no rows; key file works; the key never reaches a row or the output
    # no key, and a PATH with no ant on it (a real sign-in on this machine must not leak into the test)
    nobin = os.path.join(tmp, "nobin")
    os.makedirs(nobin)
    bare = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
    bare["PATH"] = nobin
    out = os.path.join(tmp, "nokey.jsonl")
    p = harness("claude-haiku-5-5", "off", out, e=bare, key_file=os.path.join(tmp, "missing.env"))
    ok(p.returncode != 0 and "No Claude credentials" in p.stderr and not rows(out), "no credentials: clear exit")
    kf = os.path.join(tmp, "key.env")
    open(kf, "w").write('# comment\nexport ANTHROPIC_API_KEY="secret-test-value"\n')
    out = os.path.join(tmp, "keyfile.jsonl")
    p = harness("claude-haiku-5-5", "off", out, e=bare, key_file=kf)
    ok(p.returncode == 0 and len(rows(out)) == 9, "key file is read")
    ok("secret-test-value" not in open(out, encoding="utf-8").read() + p.stdout + p.stderr, "key is never written")

    # 8. the queue, in a scratch copy of the repo: preflight, both modes, spend, restart, off-setting fallback
    q = os.path.join(tmp, "repo")
    os.makedirs(q)
    for f in ("run.py", "run_queue.py"):
        shutil.copy(os.path.join(HERE, f), q)
    with open(os.path.join(q, "pilot.jsonl"), "w", encoding="utf-8") as f:
        for it in list(ITEMS.values())[:3]:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    models = [m for m in json.load(open(os.path.join(HERE, "models.json"), encoding="utf-8"))
              if m.get("server") == "anthropic"]
    ok(len(models) == 4, "four Claude entries in models.json")
    for m in models:
        m["splits"], m["status"] = ["pilot"], "ok"
    json.dump(models, open(os.path.join(q, "models.json"), "w"))
    qenv = dict(env, ANTHROPIC_BASE_URL=base)
    FLAGS["reject_between_tools"] = True  # pretend the API refuses Sonnet's thinking-off setting
    p = subprocess.run([sys.executable, "run_queue.py", "--server", "anthropic"], cwd=q, env=qenv,
                       capture_output=True, text=True)
    FLAGS["reject_between_tools"] = False
    logtxt = open(os.path.join(q, "runs", "queue.log"), encoding="utf-8").read()
    ok(p.returncode == 0 and "FAILED" not in logtxt, f"queue run\n{p.stdout[-600:]}{p.stderr[-300:]}")
    for m in models:
        for mode in ("off", "on"):
            rs = rows(os.path.join(q, "runs", m["label"], f"pilot.{mode}.r1.jsonl"))
            good = {(r["id"], r["cond"]) for r in rs if not r.get("error")}
            ok(len(good) == 9, f"queue: {m['label']} {mode} complete ({len(good)}/9)")
    son = rows(os.path.join(q, "runs", "claude-sonnet-5-5", "pilot.off.r1.jsonl"))
    ok({r["thinking_mode"] for r in son if not r.get("error")} == {"adaptive"} and "could not be switched off" in logtxt,
       "queue: a refused thinking-off setting falls back to adaptive at low effort, and the log says so")
    ok(logtxt.count("\tpreflight\t") == 8 and "Claude spend logged so far: $" in logtxt, "queue: preflight and spend lines")
    del SEEN[:]
    p = subprocess.run([sys.executable, "run_queue.py", "--server", "anthropic"], cwd=q, env=qenv,
                       capture_output=True, text=True)
    ok(p.returncode == 0 and not SEEN, "queue: a second start sends nothing")
    p = subprocess.run([sys.executable, "run_queue.py", "--server", "anthropic", "--dry-run"], cwd=q, env=qenv,
                       capture_output=True, text=True)
    ok(p.stdout.count(" done ") == 8, "queue: dry run shows 8 finished settings")

    # 9. --check-key: finds the key, tries it, never prints it; and says so plainly when there is none
    p = subprocess.run([sys.executable, "run_queue.py", "--check-key"], cwd=q, capture_output=True, text=True,
                       env=dict(qenv, ANTHROPIC_API_KEY="secret-test-value"))
    ok(p.returncode == 0 and "It works" in p.stdout and "this shell" in p.stdout
       and "secret-test-value" not in p.stdout + p.stderr, f"--check-key with a key: {p.stdout} {p.stderr[-200:]}")
    p = subprocess.run([sys.executable, "run_queue.py", "--check-key"], cwd=q, capture_output=True, text=True,
                       env=dict(bare, ANTHROPIC_BASE_URL=base))
    ok(p.returncode == 1 and "No Claude credentials found" in p.stdout, "--check-key without credentials")

    # 11. no API key at all: the ant CLI's sign-in is used, and a token that runs out mid-run is replaced
    fake = os.path.join(tmp, "fakebin")
    os.makedirs(fake)
    with open(os.path.join(fake, "ant"), "w") as f:  # stand-in for the ant CLI: tok-1 first, then tok-2
        f.write('#!/bin/sh\n[ "$1 $2 $3" = "auth print-credentials --access-token" ] || { echo "unexpected: $*" >&2; exit 2; }\n'
                'n=$(cat "$ANT_STATE" 2>/dev/null || echo 0); n=$((n+1)); echo $n > "$ANT_STATE"\n'
                '[ $n -eq 1 ] && echo tok-1 || echo tok-2\n')
    os.chmod(os.path.join(fake, "ant"), 0o755)
    state = os.path.join(tmp, "ant_state")
    signed_in = dict(bare, PATH=fake + os.pathsep + "/usr/bin" + os.pathsep + "/bin", ANT_STATE=state)
    FLAGS["bearer_calls"] = 0
    out = os.path.join(tmp, "ant.jsonl")
    p = harness("claude-haiku-5-5", "off", out, e=signed_in, key_file=os.path.join(tmp, "missing.env"))
    rs = rows(out)
    ok(p.returncode == 0 and len(rs) == 9 and not any(r.get("error") for r in rs) and all(r.get("parsed") for r in rs),
       f"ant sign-in: 9 clean rows ({len(rs)})\n{p.stdout[-300:]}{p.stderr[-300:]}")
    ok({r.get("auth") for r in rs} == {"ant sign-in"} and int(open(state).read()) >= 2,
       "ant sign-in: rows say so, and the expired token was replaced")
    ok("tok-" not in open(out, encoding="utf-8").read() + p.stdout + p.stderr, "ant sign-in: the token is never written")
    p = subprocess.run([sys.executable, "run_queue.py", "--check-key"], cwd=q, capture_output=True, text=True,
                       env=dict(signed_in, ANTHROPIC_BASE_URL=base))
    ok(p.returncode == 0 and "ant CLI sign-in" in p.stdout and "It works" in p.stdout and "tok-" not in p.stdout,
       f"--check-key with an ant sign-in: {p.stdout} {p.stderr[-200:]}")

    # 10. spend limit: the runs stop once logged spend passes it, keep their rows, and a restart sends nothing
    q2 = os.path.join(tmp, "repo2")
    os.makedirs(q2)
    for f in ("run.py", "run_queue.py", "pilot.jsonl", "models.json"):
        shutil.copy(os.path.join(q, f), q2)
    FLAGS["delay"] = 0.25
    lim = dict(qenv, QUEUE_POLL_S="0.2")
    p = subprocess.run([sys.executable, "run_queue.py", "--server", "anthropic", "--budget-usd", "0.2"], cwd=q2,
                       env=lim, capture_output=True, text=True)
    FLAGS["delay"] = 0
    logtxt = open(os.path.join(q2, "runs", "queue.log"), encoding="utf-8").read()
    n_rows = sum(len(rows(os.path.join(q2, "runs", m["label"], f"pilot.{mode}.r1.jsonl")))
                 for m in models for mode in ("off", "on"))
    ok(p.returncode == 0 and "\tbudget\t" in logtxt and 0 < n_rows < 72,
       f"spend limit stops the runs early ({n_rows} of 72 rows)\n{logtxt[-500:]}")
    del SEEN[:]
    p = subprocess.run([sys.executable, "run_queue.py", "--server", "anthropic", "--budget-usd", "0.2"], cwd=q2,
                       env=lim, capture_output=True, text=True)
    ok(p.returncode == 0 and not SEEN, "over the limit: a restart sends nothing")

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Claude adapter: all {checks[0]} checks passed (stand-in API, no network)")


ITEMS_FIRST = next(iter(ITEMS))

if __name__ == "__main__":
    main()
