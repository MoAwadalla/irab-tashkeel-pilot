#!/usr/bin/env python3
"""Offline test of the free-text i'rab probe (probe_freetext.py, score_freetext.py). No key, no network, no cost.

Two stand-ins on random free ports (never 1234 or 8080):
- a Messages API that enforces test_claude_adapter.py's request rules (imported, not changed) and answers the
  free-text prompt with gold-based i'rab in five phrasings, plus planted traps: a second analysis («ويجوز…»),
  «نيابة عن», مقدرة, letter signs, ثبوت/حذف النون, حذف حرف العلة, a leading particle clause, a trailing pronoun
  clause, an answer with no sign, a wrong answer, a sentence whose list does not line up, and a cut-off answer.
  It also plays the Sonnet extractor, misreading one «نيابة عن» text on purpose so the readers disagree once;
- an OpenAI-compatible server for the local path: temperature 0, seed 0, reasoning effort, plain prompt, 24x
  token room, settled cut-offs, an answer left at the end of the reasoning, the thinking guard.
Everything is written to a temporary folder; the repo is not touched.

  python3 test_probe_freetext.py
"""
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run  # noqa: E402
import probe_freetext as probe  # noqa: E402
import score_freetext as sf  # noqa: E402
import test_claude_adapter as tca  # noqa: E402  the stand-in API's request rules

SPLITS = ("pilot", "classical", "quran_v1")
DATA = {s: [json.loads(l) for l in open(os.path.join(HERE, s + ".jsonl"), encoding="utf-8")] for s in SPLITS}
BY_TEXT = {it["text"]: it for s in SPLITS for it in DATA[s]}
PILOT = {it["id"]: it for it in DATA["pilot"]}

# ---- gold-based free text in five phrasings ---------------------------------------------------------------------
ROLE_PHRASE = {"اسم كان وأخواتها": "اسم كان", "خبر كان وأخواتها": "خبر كان", "اسم إن وأخواتها": "اسم إن",
               "خبر إن وأخواتها": "خبر إن", "ظرف": "ظرف زمان"}
ADJ = {"marfu": "مرفوع", "mansub": "منصوب", "majrur": "مجرور", "majzum": "مجزوم"}
ADJ_FEM = {"marfu": "مرفوعة", "mansub": "منصوبة", "majrur": "مجرورة", "majzum": "مجزومة"}
CUE = {"marfu": "رفعه", "mansub": "نصبه", "majrur": "جره", "majzum": "جزمه"}
CUE_FEM = {"marfu": "رفعها", "mansub": "نصبها", "majrur": "جرها", "majzum": "جزمها"}
BASIC = {"marfu": "الضمة", "mansub": "الفتحة", "majrur": "الكسرة", "majzum": "السكون"}
SIGN_WORD = {"damma": "الضمة", "fatha": "الفتحة", "kasra": "الكسرة", "sukun": "السكون", "alif": "الألف",
             "waw": "الواو", "ya": "الياء"}


def sign_phrase(case, sign):
    if sign in SIGN_WORD:
        w = SIGN_WORD[sign]
        return f"{w} الظاهرة" if w == BASIC[case] else f"{w} نيابة عن {BASIC[case]}"
    return {"muqaddara": f"{BASIC[case]} المقدرة على آخره منع من ظهورها التعذر",
            "thubut_nun": "ثبوت النون لأنه من الأفعال الخمسة", "hadhf_nun": "حذف النون لأنه من الأفعال الخمسة",
            "hadhf_illa": "حذف حرف العلة من آخره"}[sign]


def vowelled(s):
    """Harakat over every other letter, as a vowelled answer carries them (the reader must look past them)."""
    out = []
    for i, ch in enumerate(s):
        out.append(ch)
        if "\u0621" <= ch <= "\u064a" and i % 2 == 0:
            out.append("\u064e" if i % 4 == 0 else "\u064f")
    return "".join(out)


def phrase(t, v):
    """Gold-based free text for target t in phrasing v (0-4)."""
    role = ROLE_PHRASE.get(t["roles"][0], t["roles"][0])
    case, sign = t["case"], t["sign"]
    sp = sign_phrase(case, sign)
    if v == 1 and sign != "muqaddara":
        return f"{role} {ADJ[case]} ب{sp}"  # «مرفوع بالضمة الظاهرة», «مجزوم بحذف حرف العلة…»
    if v == 2:
        return f"الموقع الإعرابي: {role}، الحالة: {ADJ[case]}، العلامة: {sp}"
    if v == 3:
        return vowelled(f"{role} {ADJ[case]} وعلامة {CUE[case]} {sp}.")
    if v == 4:
        if case == "majrur":
            return f"{role} مخفوض وعلامة خفضه {sp}"
        return f"{role} {ADJ_FEM[case]} وعلامة {CUE_FEM[case]} {sp}"
    return f"{role} {ADJ[case]} وعلامة {CUE[case]} {sp}."


def variant(sid, j):
    return int(hashlib.sha256(f"{sid}|{j}".encode()).hexdigest(), 16) % 5


U = sf.UNCLEAR
# (pilot id, target index) -> (text, what the text says: role, case, sign)
PLANTS = {
    ("s09", 0): ("فاعل مرفوع وعلامة رفعه الضمة الظاهرة، ويجوز أن يكون بدلًا منصوبًا", ("فاعل", "مرفوع", "الضمة")),
    ("s09", 1): ("اسم مجرور بإلى وعلامة جره الفتحة نيابة عن الكسرة لأنه ممنوع من الصرف للعلمية والتأنيث",
                 ("اسم مجرور", "مجرور", "الفتحة")),
    ("s09", 2): ("مضاف إليه مجرور وعلامة جره الكسرة الظاهرة", ("مضاف إليه", "مجرور", "الكسرة")),  # wrong (gold: الفتحة)
    ("s13", 1): ("مفعول به منصوب وعلامة نصبه الكسرة نيابة عن الفتحة لأنه جمع مؤنث سالم", ("مفعول به", "منصوب", "الكسرة")),
    ("s13", 2): ("نَعْتٌ مَنْصُوبٌ وَعَلَامَةُ نَصْبِهِ الْكَسْرَةُ نِيَابَةً عَنِ الْفَتْحَةِ", ("نعت", "منصوب", "الكسرة")),
    ("s30", 1): ("الواو حرف عطف مبني على الفتح لا محل له من الإعراب، والمستشفى معطوف على المدرسة منصوب وعلامة نصبه "
                 "الفتحة المقدرة على الألف منع من ظهورها التعذر", ("معطوف", "منصوب", "مقدرة")),
    ("s30", 2): ("معطوف منصوب", ("معطوف", "منصوب", U)),  # no sign: unclear to both readers
    ("s15", 0): ("فاعل مرفوع وعلامة رفعه الألف نيابة عن الضمة لأنه مثنى", ("فاعل", "مرفوع", "الألف")),
    ("s15", 1): ("مفعول به منصوب بالياء لأنه مثنى", ("مفعول به", "منصوب", "الياء")),
    ("s16", 1): ("فاعل مرفوع وعلامة رفعه الواو لأنه جمع مذكر سالم، والنون عوض عن التنوين في الاسم المفرد",
                 ("فاعل", "مرفوع", "الواو")),
    ("s21", 1): ("فعل مضارع منصوب بلن وعلامة نصبه حذف النون لأنه من الأفعال الخمسة، والواو ضمير متصل مبني على السكون "
                 "في محل رفع فاعل", ("فعل مضارع", "منصوب", "حذف النون")),
    ("s20", 0): ("فعل مضارع مجزوم بلم وعلامة جزمه حذف الألف والفتحة قبلها دليل عليها",
                 ("فعل مضارع", "مجزوم", "حذف حرف العلة")),
    ("s40", 1): ("فعل مضارع مرفوع وعلامة رفعه ثبوت النون لأنه من الأفعال الخمسة", ("فعل مضارع", "مرفوع", "ثبوت النون")),
    ("s17", 0): ("فاعل مرفوع وعلامة رفعه الواو لأنه من الأسماء الخمسة، وهو مضاف", ("فاعل", "مرفوع", "الواو")),
    ("s11", 0): ("الباء حرف جر، مساجد اسم مجرور بالباء وعلامة جره الكسرة الظاهرة لأنه مضاف",
                 ("اسم مجرور", "مجرور", "الكسرة")),
    ("s01", 2): ("مضاف إليه مخفوض وعلامة خفضه الكسرة", ("مضاف إليه", "مجرور", "الكسرة")),
}
MISREAD = {" ".join(PLANTS[("s09", 1)][0].split()): "الكسرة"}  # the stand-in extractor slips once
SHORT_LIST = {"s02"}  # one item too few: the sentence does not line up, its targets count as no answer
CUT_ONCE = {"s01"}  # the first answer is cut off (max_tokens): retried with twice the room
IDS = ["s01", "s02", "s09", "s11", "s13", "s15", "s16", "s17", "s20", "s21", "s30", "s40"]
EXPECT_REVIEW = {("s09", 0), ("s09", 1), ("s30", 2)}  # second analysis, readers disagree, no sign stated

STATE = {"bearer_calls": 0, "cut_seen": set(), "extract": 0, "gen": 0, "caps": {}}
LOCK = threading.Lock()
INTENDED = {}  # text (spaces collapsed) -> what it says: (role, case, sign) in the closed lists' Arabic


def key(text):
    return " ".join(text.split())


def gen_answer(it):
    out = []
    for j, t in enumerate(it["targets"]):
        plant = PLANTS.get((it["id"], j)) if PILOT.get(it["id"]) is it else None
        if plant:
            text, says = plant
        else:
            text = phrase(t, variant(it["id"], j))
            says = (t["roles"][0], sf.CASE_AR[t["case"]], sf.SIGN_AR[t["sign"]])
        with LOCK:
            INTENDED[key(text)] = says
        out.append({"word": t["word"], "text": text})
    if it["id"] in SHORT_LIST:
        out = out[:-1]
    return {"irab_free": out}


def extract_answer(user):
    block = user.split("النصوص:\n", 1)[1]
    readings, texts = [], []
    for k, line in enumerate(block.split("\n"), 1):
        num, _, txt = line.partition(") ")
        if num != str(k):
            return None, f"text {k} is not numbered as expected"
        texts.append(txt)
        role, case, sign = INTENDED[key(txt)]
        readings.append({"n": k, "role": role, "case": case, "sign": MISREAD.get(key(txt), sign)})
    if sf.EXTRACT_PROMPT % "\n".join(f"{k}) {x}" for k, x in enumerate(texts, 1)) != user:
        return None, "the extractor prompt holds something besides the texts"
    return {"readings": readings}, None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def fail(self, code, kind, msg):
        return self.reply(code, {"type": "error", "error": {"type": kind, "message": msg}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path != "/v1/messages":
            return self.fail(404, "not_found_error", self.path)
        auth = self.headers.get("authorization") or ""
        if auth:  # a sign-in token: tok-1 runs out after three calls, tok-2 replaces it
            with LOCK:
                STATE["bearer_calls"] += 1
                good = auth == "Bearer tok-2" or (auth == "Bearer tok-1" and STATE["bearer_calls"] <= 3)
            if not good:
                return self.fail(401, "authentication_error", "token expired")
        with LOCK:
            err = tca.check(self.headers, body)
        if err:
            return self.fail(400, "invalid_request_error", err)
        system, user, model = body.get("system", ""), body["messages"][0]["content"], body["model"]
        th = (body.get("thinking") or {}).get("type", "adaptive")
        blocks = []
        if th == "adaptive":
            blocks.append({"type": "thinking", "thinking": "summary of the reasoning",
                           "signature": "SIG-" + hashlib.sha256(user.encode()).hexdigest()[:24]})
        stop, usage = "end_turn", {"input_tokens": 500, "output_tokens": 300, "cache_creation_input_tokens": 0,
                                   "cache_read_input_tokens": 0}
        if system == sf.EXTRACT_SYSTEM:
            if model != sf.EXTRACTOR or th != "between_tools":
                return self.fail(400, "invalid_request_error", f"extractor sent as {model} with thinking {th}")
            out, err = extract_answer(user)
            if err:
                return self.fail(400, "invalid_request_error", err)
            usage = {"input_tokens": 1000, "output_tokens": 200}
            with LOCK:
                STATE["extract"] += 1
        elif system == run.SYSTEM and user.startswith(probe.FREE_PROMPT[:40]):
            sentence = user.split("الجملة: ", 1)[1].split("\n", 1)[0]
            it = BY_TEXT[sentence]
            out = gen_answer(it)
            with LOCK:
                STATE["gen"] += 1
                STATE["caps"].setdefault((model, th, it["id"]), []).append(body["max_tokens"])
                cut = it["id"] in CUT_ONCE and (model, th, it["id"]) not in STATE["cut_seen"]
                if cut:
                    STATE["cut_seen"].add((model, th, it["id"]))
            if cut:
                stop, out = "max_tokens", None
        else:
            return self.fail(400, "invalid_request_error", "not a prompt this stand-in knows")
        text = '{"irab_free": [{"word": "' if out is None else json.dumps(out, ensure_ascii=False)
        blocks.append({"type": "text", "text": text})
        self.reply(200, {"id": "msg_test", "type": "message", "role": "assistant", "model": model, "content": blocks,
                         "stop_reason": stop, "usage": usage})


# ---- the local (OpenAI-compatible) stand-in ------------------------------------------------------------------
LOCAL_SEEN = []


class LocalHandler(Handler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path != "/v1/chat/completions":
            return self.fail(404, "not_found", self.path)
        if body.get("temperature") != 0 or body.get("seed") != 0 or "reasoning_effort" not in body:
            return self.fail(400, "bad_request", "temperature 0, seed 0 and reasoning_effort are required")
        user = body["messages"][1]["content"]
        it = BY_TEXT[user.split("الجملة: ", 1)[1].split("\n", 1)[0]]
        effort, model = body["reasoning_effort"], body["model"]
        with LOCK:
            LOCAL_SEEN.append(dict(model=model, id=it["id"], effort=effort, schema="response_format" in body,
                                   max_tokens=body["max_tokens"], n=len(it["targets"])))
        with LOCK:
            for t in it["targets"]:
                INTENDED[key(phrase(t, 0))] = (t["roles"][0], sf.CASE_AR[t["case"]], sf.SIGN_AR[t["sign"]])
        answer = json.dumps({"irab_free": [{"word": t["word"], "text": phrase(t, 0)} for t in it["targets"]]},
                            ensure_ascii=False)
        msg, finish = {"role": "assistant", "content": answer}, "stop"
        thinks = model == "local-think" and effort in ("high", "medium", "xhigh", "on")
        if model == "local-leak" or thinks:
            msg["reasoning_content"] = "Let me think about each word."
        if thinks:
            if it["id"] == "s01":  # runs out of room while reasoning
                msg["content"], finish = "", "length"
            elif it["id"] == "s03":  # stops with the answer only at the end of its reasoning
                msg["content"], msg["reasoning_content"] = "", "Thinking it through... " + answer
        self.reply(200, {"choices": [{"message": msg, "finish_reason": finish}],
                         "usage": {"prompt_tokens": 120, "completion_tokens": 80}})


def serve(handler):
    for _ in range(50):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        if srv.server_address[1] not in (1234, 8080):
            break
        srv.server_close()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []


def read_csv(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main():
    checks = [0]

    def ok(cond, what):
        checks[0] += 1
        if not cond:
            print("FAIL:", what)
            sys.exit(1)

    srv, lsrv = serve(Handler), serve(LocalHandler)
    ports = (srv.server_address[1], lsrv.server_address[1])
    ok(not set(ports) & {1234, 8080}, f"stand-ins on random ports, never 1234 or 8080 ({ports})")
    base, lbase = f"http://127.0.0.1:{ports[0]}/v1", f"http://127.0.0.1:{ports[1]}/v1"
    tmp = tempfile.mkdtemp(prefix="freetext_probe_test_")
    pdir = os.path.join(tmp, "probe")
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
    env.update(ANTHROPIC_API_KEY="test-key-not-real", PYTHONDONTWRITEBYTECODE="1")
    pilot = os.path.join(HERE, "pilot.jsonl")

    def harness(model, mode, out, ids=IDS, extra=(), e=env, key_file=os.devnull, provider="anthropic", url=base,
                probe_dir=pdir):
        cmd = [sys.executable, os.path.join(HERE, "probe_freetext.py"), "--provider", provider, "--base-url", url,
               "--model", model, "--thinking", mode, "--data", pilot, "--ids", ",".join(ids), "--out", out,
               "--workers", "3", "--key-file", key_file, "--probe-dir", probe_dir, *extra]
        return subprocess.run(cmd, capture_output=True, text=True, env=e)

    # 1. the prompt: run.py's system prompt, sentence and numbered targets; no label lists
    it = PILOT["s09"]
    free = probe.messages_for(it)
    closed_user = run.IRAB_PROMPT % (it["text"], probe.targets_line(it))
    ok(free[0]["content"] == run.SYSTEM, "same system prompt as run.py")
    tail = lambda s: s[s.index("الجملة: "):]  # noqa: E731
    ok(tail(free[1]["content"]) == tail(closed_user), "same sentence line and numbered target list as IRAB_PROMPT")
    leaked = [w for w in run.ROLES + list(run.CASES) + list(run.SIGNS)
              if re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", probe.FREE_PROMPT % ("", ""))]
    ok(not leaked, f"the free-text prompt names none of the closed-list labels ({leaked})")
    ok('"irab_free"' in probe.FREE_PROMPT and "ويجوز" in probe.FREE_PROMPT, "asks for irab_free JSON, one analysis")
    s = run.claude_schema(probe.free_schema(3))
    ok(tca.bad_schema(s) is None and tca.bad_schema(run.claude_schema(sf.extract_schema(5))) is None,
       "both schemas pass the API's structured-output rules after run.claude_schema")

    # 2. the rule reader on traps and common wordings
    table = [
        ("اسم مجرور بإلى وعلامة جره الفتحة نيابة عن الكسرة لأنه ممنوع من الصرف", "اسم مجرور", "majrur", "fatha", False),
        ("مجرور بالفتحة عوضًا عن الكسرة", "اسم مجرور", "majrur", "fatha", False),
        ("اسم إنّ منصوب وعلامة نصبه الكسرة نيابة عن الفتحة لأنه جمع مؤنث سالم", "اسم إن وأخواتها", "mansub", "kasra", False),
        ("فاعل مرفوع وعلامة رفعه الألف نيابة عن الضمة لأنه مثنى", "فاعل", "marfu", "alif", False),
        ("مضاف إليه مجرور وعلامة جره الياء لأنه من الأسماء الخمسة", "مضاف إليه", "majrur", "ya", False),
        ("فعل مضارع مرفوع لتجرده من الناصب والجازم وعلامة رفعه الضمة المقدرة على الياء منع من ظهورها الثقل",
         "فعل مضارع", "marfu", "muqaddara", False),
        ("معطوف على المدرسة منصوب بفتحة مقدرة على الألف للتعذر", "معطوف", "mansub", "muqaddara", False),
        ("فعل مضارع مجزوم بلم وعلامة جزمه السكون، وحُرّك بالكسر لالتقاء الساكنين", "فعل مضارع", "majzum", "sukun", False),
        ("فاعل مرفوع وعلامة رفعه الضمة، ويجوز أن يكون بدلًا", "فاعل", "marfu", "damma", True),
        ("حال أو تمييز منصوب وعلامة نصبه الفتحة", "حال", "mansub", "fatha", True),
        ("منصوب على الحال وعلامة نصبه الفتحة", "حال", "mansub", "fatha", False),
        ("مرفوع على أنه خبر وعلامة رفعه الضمة", "خبر", "marfu", "damma", False),
        ("الموقع الإعرابي: خبر كان، الحالة: منصوب، العلامة: الفتحة", "خبر كان وأخواتها", "mansub", "fatha", False),
        ("ظرف مبني على الفتح في محل نصب", "ظرف", "mabni", None, False),
        ("مفعول به منصوب", "مفعول به", "mansub", None, False),
        ("مجرور وعلامة نصبه الفتحة", "اسم مجرور", None, "fatha", False),
        ("مضاف إليه مجرور بالإضافة وعلامة جره الكسرة", "مضاف إليه", "majrur", "kasra", False),
        ("مجرور بالإضافة وعلامة جره الكسرة", "مضاف إليه", "majrur", "kasra", False),
    ]
    for (sid, j), (text, says) in PLANTS.items():
        role, case, sign = says
        table.append((text, role, run.CASES[case], run.SIGNS.get(sign), (sid, j) == ("s09", 0)))
    for text, role, case, sign, hedged in table:
        r = sf.read_rule(text)
        ok((r["role"], r["case"], r["sign"], r["hedged"]) == (role, case, sign, hedged),
           f"rule reader: {text}\n   got {r}\n   want {(role, case, sign, hedged)}")

    # 3. the rule reader on every gold target of the three splits, in all five phrasings
    n_read = 0
    for split in SPLITS:
        for item in DATA[split]:
            for j, t in enumerate(item["targets"]):
                if t.get("skip"):
                    continue
                for v in range(5):
                    r = sf.read_rule(phrase(t, v))
                    n_read += 1
                    if (r["case"], r["sign"]) != (t["case"], t["sign"]) or r["role"] not in t["roles"]:
                        ok(False, f"gold coverage {split} {item['id']} {t['word']} v{v}: {phrase(t, v)} -> {r}")
    ok(n_read == 5 * (121 + 143 + 586), f"gold coverage: {n_read} phrasings read back to the gold case and sign")

    # 4. the Claude path: both models, both thinking modes
    expect = {"claude-haiku-5-5": ("disabled", "medium"), "claude-sonnet-5-5": ("between_tools", "high")}
    for model, (off_mode, off_effort) in expect.items():
        for mode in ("off", "on"):
            del tca.SEEN[:]
            out = os.path.join(pdir, model, f"pilot.{mode}.r1.jsonl")
            p = harness(model, mode, out)
            ok(p.returncode == 0, f"{model} {mode}: exit {p.returncode}\n{p.stdout[-600:]}{p.stderr[-600:]}")
            rs = rows(out)
            ok(len(rs) == len(IDS) and not any(r.get("error") for r in rs), f"{model} {mode}: {len(IDS)} clean rows")
            ok(all(r["cond"] == probe.COND and r["prompt_hash"] == probe.PROMPT_HASH and r.get("parsed") for r in rs),
               f"{model} {mode}: rows parsed and carry the prompt hash")
            want = (off_mode, off_effort) if mode == "off" else ("adaptive", "high")
            ok({(t, e) for _, t, e in tca.SEEN} == {want}, f"{model} {mode}: sent {set(tca.SEEN)}, wanted {want}")
            ok({r["thinking_mode"] for r in rs} == {want[0]}, f"{model} {mode}: rows carry the thinking mode")
            text = open(out, encoding="utf-8").read()
            ok("SIG-" not in text and "signature" not in text and not any("content" in r for r in rs),
               f"{model} {mode}: no thinking-block signatures stored")
            if mode == "on":
                ok(all(r.get("thinking_blocks") and r.get("reasoning") for r in rs), f"{model} on: thinking summaries kept")
            else:
                ok(not any(r.get("thinking_blocks") for r in rs), f"{model} off: no thinking")
            cut = [r for r in rs if r["id"] in CUT_ONCE]
            caps = STATE["caps"][(model, "adaptive" if mode == "on" else off_mode, "s01")]
            ok(cut and cut[0].get("usage_retries") and cut[0]["finish"] == "end_turn" and caps[-1] == 2 * caps[-2],
               f"{model} {mode}: a cut-off answer is asked again with twice the room ({caps})")
            ok(all(r["usd"] > 0 for r in rs) and abs(sum(r["usd"] for r in rs) - probe.file_usd(out)) < 1e-6,
               f"{model} {mode}: each row carries its cost")

    # 5. a rerun resumes: nothing new is sent
    del tca.SEEN[:]
    p = harness("claude-haiku-5-5", "off", os.path.join(pdir, "claude-haiku-5-5", "pilot.off.r1.jsonl"))
    ok(p.returncode == 0 and not tca.SEEN, "a finished file is not asked again")

    # 6. spend: computed from the logged usage at the probe's prices
    tin, tout = probe.usage_tokens({"usage": {"input_tokens": 500, "output_tokens": 300}})
    ok(abs(probe.row_usd({"provider": "anthropic", "model_key": "claude-sonnet-5-5", "usage": {"input_tokens": 500,
                                                                                               "output_tokens": 300}})
           - (500 * 2 + 300 * 10) / 1e6) < 1e-12 and (tin, tout) == (500, 300), "row cost from usage and prices")
    bdir = os.path.join(tmp, "budget")
    bout = os.path.join(bdir, "claude-sonnet-5-5", "pilot.on.r1.jsonl")
    p = harness("claude-sonnet-5-5", "on", bout, ids=["s03", "s04", "s05", "s06", "s07"],
                extra=("--budget-usd", "0.006", "--workers", "1"), probe_dir=bdir)
    rs = rows(bout)
    ok(p.returncode == 4 and len(rs) == 2 and "spend cap" in p.stdout,
       f"the cap stops the run: exit {p.returncode}, {len(rs)} rows\n{p.stdout[-400:]}")
    del tca.SEEN[:]
    p = harness("claude-sonnet-5-5", "on", bout, ids=["s03", "s04", "s05", "s06", "s07"],
                extra=("--budget-usd", "0.006"), probe_dir=bdir)
    ok(p.returncode == 4 and not tca.SEEN and "Not started" in p.stdout, "over the cap: a restart sends nothing")

    # 7. credentials: none -> clear exit; a key never reaches a row; the ant sign-in, with a token that runs out
    nobin = os.path.join(tmp, "nobin")
    os.makedirs(nobin)
    bare = {k: v for k, v in env.items() if not k.startswith("ANTHROPIC_")}
    bare["PATH"] = nobin
    out = os.path.join(tmp, "nokey.jsonl")
    p = harness("claude-haiku-5-5", "off", out, e=bare, key_file=os.path.join(tmp, "missing.env"))
    ok(p.returncode != 0 and "No Claude credentials" in p.stderr and not rows(out), "no credentials: clear exit")
    out = os.path.join(tmp, "key.jsonl")
    p = harness("claude-haiku-5-5", "off", out, ids=["s03"], e=dict(env, ANTHROPIC_API_KEY="secret-test-value"))
    ok(p.returncode == 0 and "secret-test-value" not in open(out, encoding="utf-8").read() + p.stdout + p.stderr,
       "an API key is used and never written")
    fake = os.path.join(tmp, "fakebin")
    os.makedirs(fake)
    with open(os.path.join(fake, "ant"), "w") as fh:  # stand-in for the ant CLI: tok-1 first, then tok-2
        fh.write('#!/bin/sh\n[ "$1 $2 $3" = "auth print-credentials --access-token" ] || exit 2\n'
                 'n=$(cat "$ANT_STATE" 2>/dev/null || echo 0); n=$((n+1)); echo $n > "$ANT_STATE"\n'
                 '[ $n -eq 1 ] && echo tok-1 || echo tok-2\n')
    os.chmod(os.path.join(fake, "ant"), 0o755)
    state = os.path.join(tmp, "ant_state")
    signed_in = dict(bare, PATH=fake + os.pathsep + "/usr/bin" + os.pathsep + "/bin", ANT_STATE=state)
    out = os.path.join(tmp, "ant.jsonl")
    p = harness("claude-haiku-5-5", "off", out, ids=["s03", "s04", "s05", "s06", "s07", "s08"], e=signed_in,
                key_file=os.path.join(tmp, "missing.env"))
    rs = rows(out)
    ok(p.returncode == 0 and len(rs) == 6 and not any(r.get("error") for r in rs)
       and {r["auth"] for r in rs} == {"ant sign-in"} and int(open(state).read()) >= 2,
       f"ant sign-in works and a token that runs out is replaced\n{p.stdout[-300:]}{p.stderr[-300:]}")
    ok("tok-" not in open(out, encoding="utf-8").read() + p.stdout + p.stderr, "the sign-in token is never written")

    # 8. the local path (ready, run here against the stand-in only)
    lout = os.path.join(tmp, "local", "pilot.off.r1.jsonl")
    p = harness("local-think", "off", lout, ids=["s01", "s02", "s03"], provider="openai", url=lbase)
    seen = list(LOCAL_SEEN)
    ok(p.returncode == 0 and len(rows(lout)) == 3 and not any(r.get("error") for r in rows(lout)),
       f"local thinking off: 3 clean rows\n{p.stdout[-300:]}{p.stderr[-300:]}")
    ok(all(s["effort"] == "none" and s["schema"] and s["max_tokens"] == probe.TOKENS_PER_TARGET * s["n"] for s in seen),
       f"local off: reasoning_effort none, JSON schema, 1x room ({seen})")
    ok(all(r.get("usd") is None and r["provider"] == "openai" for r in rows(lout)), "local rows cost nothing")
    del LOCAL_SEEN[:]
    lout = os.path.join(tmp, "local", "pilot.on.r1.jsonl")
    p = harness("local-think", "on", lout, ids=["s01", "s02", "s03"], provider="openai", url=lbase)
    rs = {r["id"]: r for r in rows(lout)}
    ok(p.returncode == 0 and all(s["effort"] == "high" and s["max_tokens"] == probe.TOKENS_PER_TARGET * s["n"] * 24
                                 for s in LOCAL_SEEN), f"local on: effort high, 24x room ({LOCAL_SEEN})")
    ok(rs["s01"].get("cut_off") and rs["s01"].get("error") == "max_tokens", "local on: a cut-off call is settled")
    ok(rs["s03"].get("answer_from_reasoning_tail") and rs["s03"].get("parsed") and not rs["s03"].get("error"),
       "local on: the answer left at the end of the reasoning is used")
    del LOCAL_SEEN[:]
    p = harness("local-think", "on", lout, ids=["s01", "s02", "s03"], provider="openai", url=lbase)
    ok(p.returncode == 0 and not LOCAL_SEEN, "local on: a settled call is not asked again")
    p = harness("local-think", "on", lout, ids=["s01", "s02", "s03"], provider="openai", url=lbase,
                extra=("--retry-cut-off",))
    ok([s["id"] for s in LOCAL_SEEN] == ["s01"], "--retry-cut-off asks the settled call again")
    del LOCAL_SEEN[:]
    p = harness("local-think", "off", os.path.join(tmp, "local", "plain.jsonl"), ids=["s04"], provider="openai",
                url=lbase, extra=("--no-schema", "--reasoning-effort", "low"))
    ok(p.returncode == 0 and LOCAL_SEEN and not LOCAL_SEEN[0]["schema"] and LOCAL_SEEN[0]["effort"] == "low"
       and rows(os.path.join(tmp, "local", "plain.jsonl"))[0].get("no_schema"),
       "--no-schema sends no JSON schema; --reasoning-effort overrides")
    p = harness("local-leak", "off", os.path.join(tmp, "local", "leak.jsonl"), ids=["s04", "s05"], provider="openai",
                url=lbase, extra=("--workers", "1"))
    ok(p.returncode == 3 and "STOPPED" in p.stdout, f"thinking guard: exit {p.returncode}")
    ok(rows(os.path.join(tmp, "local", "leak.jsonl"))[0].get("error") == "unexpected_reasoning",
       "guard failure cannot resume as success")

    # 9. the grader, end to end: both readers, review.csv, the closed-list comparison (the real closed-list runs)
    res = os.path.join(tmp, "results")
    gcmd = [sys.executable, os.path.join(HERE, "score_freetext.py"), "--probe-root", pdir, "--results", res,
            "--closed-root", os.path.join(HERE, "runs"), "--base-url", base, "--key-file", os.devnull, "--extract"]
    STATE["extract"] = 0
    p = subprocess.run(gcmd, capture_output=True, text=True, env=env)
    ok(p.returncode == 0, f"grader exit {p.returncode}\n{p.stdout[-800:]}{p.stderr[-800:]}")
    n = sum(1 for sid in IDS for t in PILOT[sid]["targets"] if not t.get("skip"))
    comp = {(r["label"], r["mode"]): r for r in read_csv(os.path.join(res, "freetext_vs_closed.csv"))}
    ok(len(comp) == 4, f"one comparison row per model and mode ({sorted(comp)})")
    summary = json.load(open(os.path.join(res, "summary.json"), encoding="utf-8"))
    for (label, mode), r in comp.items():
        tag = f"{label} {mode}"
        ok(int(r["n_targets"]) == n and int(r["n_answered"]) == n - 3, f"{tag}: {n} targets, s02's 3 without an answer")
        ok(int(r["matched_words"]) == n - 3 and int(r["matched_free_ok"]) == n - 5,
           f"{tag}: matched comparison excludes the malformed answer")
        ok(int(r["free_ok_rule"]) == n - 5 and int(r["free_ok_sonnet"]) == n - 6,
           f"{tag}: rule {r['free_ok_rule']} (want {n - 5}), sonnet {r['free_ok_sonnet']} (want {n - 6})")
        ok(int(r["sonnet_read"]) == n - 3 and int(r["agree_case_sign"]) == n - 4 and int(r["agree_role"]) == n - 3,
           f"{tag}: readers agree on all but the planted slip ({r['agree_case_sign']}/{r['sonnet_read']})")
        ok(int(r["n_review"]) == 3 and int(r["hedged"]) == 1, f"{tag}: 3 review rows, 1 second analysis")
        closed = sf.closed_targets(DATA["pilot"], os.path.join(HERE, "runs", label, f"pilot.{mode}.r1.jsonl"))
        want = sum(bool(closed[(sid, j)].get("irab_ok")) for sid in IDS for j, t in enumerate(PILOT[sid]["targets"])
                   if not t.get("skip"))
        ok(int(r["closed_ok"]) == want, f"{tag}: closed list {r['closed_ok']} right on the same targets (want {want})")
        chk = next(s for s in summary["runs"] if s["label"] == label and s["mode"] == mode)["closed_check"]
        ok(chk and chk["agrees"], f"{tag}: the closed-list recount matches score.py --json ({chk})")
        b, c = int(r["only_free_right"]), int(r["only_closed_right"])
        ok(int(r["free_ok_rule"]) - int(r["closed_ok"]) == b - c, f"{tag}: discordant pairs add up")
    review = read_csv(os.path.join(res, "review.csv"))
    got = {(r["label"], r["mode"], r["id"], int(r["idx"])) for r in review}
    want = {(lab, mode, sid, j) for lab, mode in comp for sid, j in EXPECT_REVIEW}
    ok(got == want, f"review.csv holds exactly the planted cases\n   extra {sorted(got - want)}\n   missing {sorted(want - got)}")
    slip = [r for r in review if r["id"] == "s09" and r["idx"] == "1"]
    ok(all("disagree on sign" in r["review"] and r["rule_sign"] == "fatha" and r["sonnet_sign"] == "kasra" for r in slip),
       "the «نيابة عن» slip is listed with both readings")
    ok(len(read_csv(os.path.join(res, "targets.csv"))) == 4 * n, "targets.csv: one row per target and run")
    cons = read_csv(os.path.join(res, "by_construction.csv"))
    ok(any(r["dimension"] == "tag" and r["key"] == "diptote" and r["label"] == "all" for r in cons),
       "by_construction.csv pools the constructions")
    spent = probe.spent_usd(pdir)
    ok(abs(summary["spend_usd"] - round(spent, 4)) < 1e-9 and STATE["extract"] > 0,
       f"summary spend {summary['spend_usd']} equals the logged usage ({spent:.4f}), extractor included")
    try:
        import matplotlib  # noqa: F401
        ok(os.path.getsize(os.path.join(res, "freetext_vs_closed.png")) > 10000, "chart written")
    except ImportError:
        print("(matplotlib not installed here: chart not checked)")

    # 10. a second grading pass reuses the logged readings; at the cap it does not extract at all
    STATE["extract"] = 0
    p = subprocess.run(gcmd, capture_output=True, text=True, env=env)
    ok(p.returncode == 0 and STATE["extract"] == 0, "readings already logged are not asked for again")
    os.remove(os.path.join(pdir, "_extractor", "claude-haiku-5-5", "pilot.off.r1.jsonl"))
    p = subprocess.run(gcmd + ["--budget-usd", "0.0001"], capture_output=True, text=True, env=env)
    ok(p.returncode == 0 and STATE["extract"] == 0 and "No extraction" in p.stdout,
       f"over the cap the grader reads nothing new\n{p.stdout[-300:]}")
    row = next(r for r in read_csv(os.path.join(res, "freetext_vs_closed.csv"))
               if r["label"] == "claude-haiku-5-5" and r["mode"] == "off")
    ok(int(row["sonnet_read"]) == 0 and int(row["free_ok_rule"]) == n - 5, "without Sonnet readings: rule reader alone")

    # 11. local runs: Sonnet reads only what the rule reader cannot fully read plus a fixed sample; Claude runs in full
    loc = os.path.join(pdir, "local-think", "pilot.off.r1.jsonl")
    os.makedirs(os.path.dirname(loc))
    shutil.copy(os.path.join(tmp, "local", "pilot.off.r1.jsonl"), loc)
    p = subprocess.run(gcmd + ["--local-sample", "0.5"], capture_output=True, text=True, env=env)
    ok(p.returncode == 0, f"grader with a local run: exit {p.returncode}\n{p.stdout[-400:]}{p.stderr[-400:]}")
    f = dict(label="local-think", split="pilot", mode="off")
    recs = [dict(id=sid, idx=j) for sid in ("s01", "s02", "s03") for j, t in enumerate(PILOT[sid]["targets"])
            if not t.get("skip")]
    want = {(r["id"], r["idx"]) for r in recs if sf.in_sample(f, r, 0.5)}
    xp = os.path.join(pdir, "_extractor", "local-think", "pilot.off.r1.jsonl")
    got = {(k["id"], k["idx"]) for r in rows(xp) for k in r["items"]}
    ok(got == want and 0 < len(want) < len(recs), f"local run: Sonnet read the 50% sample only ({len(got)} of {len(recs)})")
    row = next(r for r in read_csv(os.path.join(res, "freetext_vs_closed.csv")) if r["label"] == "local-think")
    ok(row["sonnet_coverage"] == "sample" and row["free_ok_sonnet"] == "" and int(row["sonnet_read"]) == len(want),
       "a sampled run reports agreement but no Sonnet-based share")
    ok(all(r["sonnet_coverage"] == "all" for r in read_csv(os.path.join(res, "freetext_vs_closed.csv"))
           if r["label"].startswith("claude")), "Claude runs are read in full")
    unread = sf.read_rule("مفعول به منصوب")
    ok(sf.wants_sonnet(f, dict(id="x", idx=0, text="مفعول به منصوب"), 0.0) and unread["sign"] is None,
       "a text the rule reader cannot fully read always goes to Sonnet")
    p = subprocess.run(gcmd + ["--local-sample", "1"], capture_output=True, text=True, env=env)
    row = next(r for r in read_csv(os.path.join(res, "freetext_vs_closed.csv")) if r["label"] == "local-think")
    ok(p.returncode == 0 and row["sonnet_coverage"] == "all" and int(row["sonnet_read"]) == len(recs),
       "--local-sample 1 reads the rest of a local run")

    if os.environ.get("FREETEXT_TEST_KEEP"):
        print("kept for inspection:", tmp)
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    srv.shutdown()
    lsrv.shutdown()
    print(f"Free-text probe: all {checks[0]} checks passed (stand-in APIs on ports {ports[0]} and {ports[1]}, no network)")


if __name__ == "__main__":
    main()
