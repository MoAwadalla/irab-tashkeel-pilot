"""Harness: three prompt conditions against any OpenAI-compatible chat endpoint
(llama.cpp server, LM Studio on :1234, or a hosted API). Stdlib only. Every raw output is logged.

  python3 run.py --model google/gemma-4-31b --quant 8bit --data quran.jsonl --out runs/gemma-4-31b/quran.off.r1.jsonl

Thinking: --thinking off (default) sends reasoning_effort "none", which LM Studio honours; the
chat_template_kwargs/enable_thinking switch is ignored by LM Studio. If a model still produces reasoning tokens
with thinking off, the run stops after the first call instead of quietly burning a day. --thinking on sends
--reasoning-effort (default "high") and multiplies the token limits by --max-tokens-mult.
Use one --out file per (model, split, thinking, run): score.py keys rows by (id, condition).

Claude API: --provider anthropic talks to the Messages API directly. Credentials, in this order: ANTHROPIC_API_KEY
in the shell, the git-ignored .env file, or the ant CLI's stored sign-in (`ant auth login`, no API key needed).
Nothing secret comes from the command line or is logged. That API accepts no temperature or seed, so Claude
runs are not deterministic. --thinking off sends the least thinking each model allows (see CLAUDE_OFF: Opus 5.5
and Fable 5.2 cannot switch it off, so they run at low effort); --thinking on is adaptive thinking at high effort.

Conditions
  tashkeel  fresh conversation: diacritize the sentence
  irab      fresh conversation: i'rab of the target words (never sees the tashkeel answer)
  explain   one conversation: i'rab first, then tashkeel (RQ5); logged as explain_tashkeel
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

try:
    import fcntl
except ImportError:  # not on Windows
    fcntl = None

SYSTEM = "أنت خبير في النحو والصرف العربي. أجب دائمًا بصيغة JSON فقط دون أي شرح."

ROLES = ["مبتدأ", "خبر", "فاعل", "نائب فاعل", "مفعول به", "مفعول مطلق", "مفعول لأجله", "ظرف", "حال", "تمييز",
         "مضاف إليه", "اسم مجرور", "اسم كان وأخواتها", "خبر كان وأخواتها", "اسم إن وأخواتها", "خبر إن وأخواتها",
         "نعت", "معطوف", "بدل", "عطف بيان", "توكيد", "منادى", "مستثنى", "فعل مضارع", "فعل ماض", "فعل أمر", "غير ذلك"]
CASES = {"مرفوع": "marfu", "منصوب": "mansub", "مجرور": "majrur", "مجزوم": "majzum", "مبني": "mabni"}
SIGNS = {"الضمة": "damma", "الفتحة": "fatha", "الكسرة": "kasra", "السكون": "sukun",
         "الألف": "alif", "الواو": "waw", "الياء": "ya",
         "ثبوت النون": "thubut_nun", "حذف النون": "hadhf_nun", "حذف حرف العلة": "hadhf_illa", "مقدرة": "muqaddara"}

TASHKEEL_PROMPT = (
    "شكِّل الجملة التالية تشكيلًا كاملًا (جميع الحروف)، واضبط أواخر الكلمات بعلامات الإعراب كما تُنطق في الوصل، "
    "ولا تسكِّن آخر الجملة للوقف. لا تغيِّر أي كلمة، ولا تُضِف ولا تحذف شيئًا.\n"
    'أجب بهذه الصيغة فقط: {"tashkeel": "..."}\n\n'
    "الجملة: %s"
)
IRAB_PROMPT = (
    "أعرِب الكلمات المحددة في الجملة التالية. لكل كلمة حدِّد:\n"
    "- role: موقعها الإعرابي، واحد من: " + "، ".join(ROLES) + ".\n"
    "- case: حالتها الإعرابية، واحدة من: " + "، ".join(CASES) + ".\n"
    "- sign: علامة إعرابها، واحدة من: " + "، ".join(SIGNS) + " (اختر «مقدرة» إذا كانت العلامة لا تظهر على آخر الكلمة).\n"
    'أجب بصيغة JSON فقط وبترتيب الكلمات نفسه: {"irab": [{"word": "...", "role": "...", "case": "...", "sign": "..."}]}\n\n'
    "الجملة: %s\n"
    "الكلمات المطلوب إعرابها: %s"
)
FOLLOWUP_TASHKEEL = (
    "الآن، بناءً على إعرابك، شكِّل الجملة نفسها تشكيلًا كاملًا (جميع الحروف)، واضبط أواخر الكلمات بعلامات الإعراب "
    "كما تُنطق في الوصل، ولا تسكِّن آخر الجملة للوقف. لا تغيِّر أي كلمة.\n"
    'أجب بهذه الصيغة فقط: {"tashkeel": "..."}'
)

PROMPT_VERSION = "v1"  # v1 = pilot prompts, with the tashkeel format placeholder changed to "..." (ALLaM copied it)
PROMPT_HASH = hashlib.sha256((SYSTEM + TASHKEEL_PROMPT + IRAB_PROMPT + FOLLOWUP_TASHKEEL).encode()).hexdigest()[:8]

TASHKEEL_SCHEMA = {"type": "object", "properties": {"tashkeel": {"type": "string", "maxLength": 400}},
                   "required": ["tashkeel"], "additionalProperties": False}


def irab_schema(n):
    item = {"type": "object",
            "properties": {"word": {"type": "string", "maxLength": 24}, "role": {"enum": ROLES},
                           "case": {"enum": list(CASES)}, "sign": {"enum": list(SIGNS)}},
            "required": ["word", "role", "case", "sign"], "additionalProperties": False}
    return {"type": "object",
            "properties": {"irab": {"type": "array", "items": item, "minItems": n, "maxItems": n}},
            "required": ["irab"], "additionalProperties": False}


# Closing think tags a server may leave in the answer text (mlx_lm.server does for Jais-3: <ifm|think_faster>)
THINK_CLOSE = re.compile(r"</(?:ifm\|)?think(?:_fast|_faster)?>")
THINK_OPEN = re.compile(r"^\s*<(?:ifm\|)?think(?:_fast|_faster)?>")


def split_think(raw, reasoning):
    """Move text before the last closing think tag into the reasoning field, so the thinking guard sees it."""
    last = None
    for last in THINK_CLOSE.finditer(raw):
        pass
    if last is None:
        return raw, reasoning, False
    before = THINK_OPEN.sub("", raw[:last.start()]).strip()
    if before:
        reasoning = (reasoning + "\n" + before) if reasoning else before
    return raw[last.end():], reasoning, True


_HARAKAT = re.compile(r"[\u064B-\u0652]")
_AR_LETTER = re.compile(r"[\u0621-\u064A]")
TASHKEEL_CONDS = ("tashkeel", "explain_tashkeel")


def plain_tashkeel(raw):
    """A vowelled sentence sent back as bare text instead of {"tashkeel": ...} (servers with no JSON-schema
    mode, e.g. Jais-3 32B on mlx_lm.server). One line of vowelled Arabic counts as the answer."""
    t = (raw or "").strip().strip('"\'«»“”').strip()
    if not t or "{" in t or "\n" in t or re.search(r"[A-Za-z]", t):
        return None
    if len(_HARAKAT.findall(t)) < 3 or len(_AR_LETTER.findall(t)) < 3:
        return None
    return {"tashkeel": t}


# ---- Claude (Anthropic Messages API) --------------------------------------------------------------------
ANTHROPIC_VERSION = "2026-10-21"
# What --thinking off can mean for each Claude model (platform.claude.com/docs/en/build-with-claude/thinking,
# read Dec 13, 2026). Opus 5.5 and Fable 5.2 cannot switch thinking off; Sonnet 5.5 rejects "disabled".
#   disabled       no thinking at all, at the model's default effort
#   between_tools  no up-front thinking; we send no tools, so no thinking. Model's default effort
#   adaptive       thinking stays on: the lowest effort is sent instead, and rows say thinking_mode=adaptive
CLAUDE_OFF = {"claude-haiku-5-5": "disabled", "claude-sonnet-5-5": "between_tools",
              "claude-opus-5-5": "adaptive", "claude-fable-5-2": "adaptive"}
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class ApiError(Exception):
    def __init__(self, status, body):
        super().__init__(f"HTTP {status}: {body[:400]}")
        self.status, self.body = status, body


def read_key(name, key_file):
    """API key from the environment, else from a NAME=value line in key_file. Never logged or printed."""
    v = os.environ.get(name, "").strip()
    if v:
        return v
    if key_file and os.path.exists(key_file):
        for line in open(key_file, encoding="utf-8"):
            k, _, val = line.strip().partition("=")
            k = k.strip()
            if k.startswith("export "):
                k = k[7:].strip()
            if k == name and val.strip():
                return val.strip().strip("\"'")
    return ""


_ANT = {"token": "", "at": 0.0, "error": ""}
_ANT_LOCK = threading.Lock()


def ant_token(stale=""):
    """Access token from the ant CLI's stored sign-in (`ant auth login`), sent as a Bearer token. The CLI
    refreshes it when it is expired or close to it. Cached for a few minutes; never logged or printed.
    stale: a token the API has just rejected. If another thread already fetched a newer one, that is returned;
    otherwise the CLI is asked again."""
    with _ANT_LOCK:
        if _ANT["token"] and _ANT["token"] != stale and time.time() - _ANT["at"] < 240:
            return _ANT["token"]
        exe = shutil.which("ant")
        if not exe:
            _ANT["error"] = "the ant CLI is not on PATH"
            return ""
        lock = open(os.path.join(tempfile.gettempdir(), "irab_ant_token.lock"), "w")
        try:
            if fcntl:
                fcntl.flock(lock, fcntl.LOCK_EX)  # one refresh at a time across the run.py processes
            p = subprocess.run([exe, "auth", "print-credentials", "--access-token"], capture_output=True, text=True,
                               timeout=120)
        except Exception as e:
            _ANT["error"] = repr(e)[:200]
            return ""
        finally:
            lock.close()
        tok = p.stdout.strip()
        if p.returncode != 0 or not tok or len(tok.split()) != 1:
            _ANT["error"] = (p.stderr.strip() or "ant printed no access token")[:300]
            return ""
        _ANT.update(token=tok, at=time.time(), error="")
        return tok


def claude_credentials(key_file):
    """(where they come from, credential) for the Claude API: an API key string, or ant_token for a sign-in.
    ('', None) when there are none."""
    if os.environ.get("ANTHROPIC_API_KEY", "").strip():
        return "the ANTHROPIC_API_KEY set in this shell", os.environ["ANTHROPIC_API_KEY"].strip()
    key = read_key("ANTHROPIC_API_KEY", key_file)
    if key:
        return "the .env file", key
    if ant_token():
        return "your ant CLI sign-in", ant_token
    return "", None


def claude_headers(cred, stale=""):
    """An API key goes in x-api-key; an OAuth access token from the ant sign-in goes in Authorization."""
    if callable(cred):
        return {"authorization": "Bearer " + cred(stale)}
    return {"x-api-key": cred}


_SSL = []


def ssl_context():
    """Normal certificate checks. python.org builds on macOS start with an empty store until "Install
    Certificates" is run, so the system bundle is loaded there. Verification is never switched off."""
    if not _SSL:
        ctx = ssl.create_default_context()
        if not ctx.cert_store_stats().get("x509_ca") and os.path.exists("/etc/ssl/cert.pem"):
            ctx.load_verify_locations("/etc/ssl/cert.pem")
        _SSL.append(ctx)
    return _SSL[0]


def post_json(url, body, headers, timeout=900, tries=7):
    """POST JSON. Rate limits, overload and server errors are retried with backoff; other HTTP errors raise."""
    data = json.dumps(body).encode()
    for attempt in range(tries):
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            kw = {"context": ssl_context()} if url.startswith("https") else {}
            with urllib.request.urlopen(req, timeout=timeout, **kw) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")
            if e.code not in RETRY_STATUS or attempt == tries - 1:
                raise ApiError(e.code, text)
            try:
                wait = float(e.headers.get("retry-after"))
            except (TypeError, ValueError):
                wait = 2 ** attempt * 2
            time.sleep(min(120, wait) + 0.3 * attempt)
        except OSError:  # dropped connection or timeout
            if attempt == tries - 1:
                raise
            time.sleep(min(60, 2 ** attempt * 2))


def claude_schema(s):
    """Our schema minus what the API's structured outputs reject: string-length and array-size limits."""
    if isinstance(s, list):
        return [claude_schema(x) for x in s]
    if not isinstance(s, dict):
        return s
    out = {k: claude_schema(v) for k, v in s.items() if k not in ("maxLength", "minLength", "maxItems", "minItems")}
    if "enum" in out and "type" not in out:
        out["type"] = "string"
    return out


def claude_setup(model, thinking, effort, off_mode=""):
    """(thinking field, effort or None for the model's default, thinking_mode) for one run."""
    if thinking == "on":
        return {"type": "adaptive", "display": "summarized"}, effort or "high", "adaptive"
    mode = off_mode or CLAUDE_OFF.get(model, "disabled")
    if mode == "adaptive":
        return {"type": "adaptive", "display": "summarized"}, effort or "low", "adaptive"
    return {"type": mode}, effort or None, mode


def chat_claude(base_url, model, messages, schema, max_tokens, api_key, structured, thinking, effort, extra):
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    body = {"model": model, "max_tokens": max_tokens, "thinking": thinking,
            "messages": [m for m in messages if m["role"] != "system"]}
    if system:
        body["system"] = system
    out_cfg = {}
    if effort:
        out_cfg["effort"] = effort
    if structured:
        out_cfg["format"] = {"type": "json_schema", "schema": claude_schema(schema)}
    if out_cfg:
        body["output_config"] = out_cfg
    body.update(extra)
    t0 = time.time()
    url, hdr = base_url.rstrip("/") + "/messages", {"content-type": "application/json",
                                                    "anthropic-version": ANTHROPIC_VERSION}
    cred = claude_headers(api_key)
    try:
        resp = post_json(url, body, dict(hdr, **cred))
    except ApiError as e:  # a sign-in token ran out mid-run: get a fresh one and ask again
        if e.status != 401 or not callable(api_key):
            raise
        resp = post_json(url, body, dict(hdr, **claude_headers(api_key, stale=cred["authorization"][7:])))
    blocks = resp.get("content") or []
    think = [b for b in blocks if b.get("type") in ("thinking", "redacted_thinking")]
    row = dict(raw="".join(b.get("text") or "" for b in blocks if b.get("type") == "text"),
               reasoning="\n".join(b.get("thinking") or "" for b in think).strip() or None,
               thinking_blocks=len(think), finish=resp.get("stop_reason"), usage=resp.get("usage"),
               seconds=round(time.time() - t0, 2))
    if resp.get("stop_details"):
        row["stop_details"] = resp["stop_details"]
    if think:
        row["content"] = blocks  # as received, signatures included: needed to continue the conversation
    return row


TIMEOUT = 900  # seconds allowed per local call; main() raises it for thinking-on runs


def chat(base_url, model, messages, schema, name, max_tokens, extra, api_key, structured=True):
    body = {"model": model, "messages": messages, "temperature": 0, "seed": 0, "max_tokens": max_tokens}
    if structured:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}
    body.update(extra)
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        resp = json.loads(r.read())
    msg = resp["choices"][0]["message"]
    details = (resp.get("usage") or {}).get("completion_tokens_details") or {}
    raw, reasoning, tag = split_think(msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning"))
    return dict(raw=raw, reasoning=reasoning, think_tag_in_content=tag or None,
                reasoning_tokens=details.get("reasoning_tokens"),
                finish=resp["choices"][0].get("finish_reason"), usage=resp.get("usage"),
                seconds=round(time.time() - t0, 2))


def parse(raw):
    """Last JSON object in the text that carries one of our keys (tolerates code fences or
    reasoning text printed before the answer)."""
    s = raw or ""
    end = s.rfind("}")
    while end != -1:
        start = s.rfind("{", 0, end)
        while start != -1:
            try:
                obj = json.loads(s[start:end + 1])
                if isinstance(obj, dict) and ("tashkeel" in obj or "irab" in obj):
                    return obj
            except Exception:
                pass
            start = s.rfind("{", 0, start)
        end = s.rfind("}", 0, end)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="openai", choices=["openai", "anthropic"],
                    help="openai = any OpenAI-compatible server (LM Studio, llama.cpp); anthropic = the Claude API")
    ap.add_argument("--base-url", default="", help="default http://localhost:1234/v1, or the Claude API for anthropic")
    ap.add_argument("--key-file", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"),
                    help="file with an ANTHROPIC_API_KEY=... line, read when the variable is not set")
    ap.add_argument("--claude-off", default="", choices=["", "disabled", "between_tools", "adaptive"],
                    help="override what --thinking off sends to a Claude model (default: the CLAUDE_OFF table)")
    ap.add_argument("--model", required=True, help="model key sent to the server (LM Studio: see /api/v1/models)")
    ap.add_argument("--label", default="", help="name logged for the model; defaults to --model")
    ap.add_argument("--quant", default="", help="quantization, logged (e.g. 8bit, Q8_0, 4bit)")
    ap.add_argument("--thinking", default="off", choices=["off", "on"], help="logged, and sets reasoning_effort")
    ap.add_argument("--reasoning-effort", default="", help="override the value sent (default: none when off, high when on)")
    ap.add_argument("--allow-reasoning", action="store_true",
                    help="with --thinking off, do not stop when reasoning tokens appear (models that cannot switch it off)")
    ap.add_argument("--max-tokens-mult", type=float, default=0, help="scale token limits (default 1 off, 8 on)")
    ap.add_argument("--retry-cut-off", action="store_true",
                    help="ask again the thinking-on calls that ran out of room in an earlier run (default: leave them)")
    ap.add_argument("--run", type=int, default=1, help="run number, logged (repeat runs go to separate --out files)")
    ap.add_argument("--workers", type=int, default=1, help="sentences in flight at once (match LM Studio's parallel slots)")
    ap.add_argument("--data", default="pilot.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default="tashkeel,irab,explain")
    ap.add_argument("--ids", default="", help="comma-separated sentence ids; default all")
    ap.add_argument("--explain-ids", default="", help="restrict the explain condition to these ids")
    ap.add_argument("--extra", default="{}", help="JSON merged into every request body")
    ap.add_argument("--no-schema", action="store_true", help="do not send response_format (plain-prompt JSON)")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "none"))
    a = ap.parse_args()

    items = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    if a.ids:
        keep = set(a.ids.split(","))
        items = [it for it in items if it["id"] in keep]
    explain_ids = set(a.explain_ids.split(",")) if a.explain_ids else None
    conds = a.conditions.split(",")
    extra = json.loads(a.extra)
    claude = a.provider == "anthropic"
    split = os.path.splitext(os.path.basename(a.data))[0]
    meta = dict(model=a.label or a.model, model_key=a.model, quant=a.quant, thinking=a.thinking, split=split,
                run=a.run, prompt_version=PROMPT_VERSION, prompt_hash=PROMPT_HASH)
    c_think = c_effort = c_mode = None
    room = 0
    if claude:
        a.base_url = a.base_url or "https://api.anthropic.com/v1"
        source, a.api_key = claude_credentials(a.key_file)
        if not source:
            sys.exit("No Claude credentials: sign in with `ant auth login`, or set ANTHROPIC_API_KEY, or put "
                     f"ANTHROPIC_API_KEY=... in {a.key_file}" + (f" (ant: {_ANT['error']})" if _ANT["error"] else ""))
        c_think, c_effort, c_mode = claude_setup(a.model, a.thinking, a.reasoning_effort, a.claude_off)
        room = 16000 if a.thinking == "on" else 6000 if c_mode == "adaptive" else 0  # thinking counts toward max_tokens
        meta.update(provider="anthropic", thinking_mode=c_mode, reasoning_effort=c_effort or "model default",
                    auth="ant sign-in" if callable(a.api_key) else "api key")
        print(f"[{meta['model']}] --thinking {a.thinking}: thinking {c_think['type']}, "
              f"effort {c_effort or 'model default'}", flush=True)
    else:
        a.base_url = a.base_url or "http://localhost:1234/v1"
        effort = a.reasoning_effort or ("none" if a.thinking == "off" else "high")
        extra.setdefault("reasoning_effort", effort)
        meta["reasoning_effort"] = extra.get("reasoning_effort")
        if a.no_schema:
            meta["no_schema"] = True
        if a.thinking == "on":
            global TIMEOUT
            TIMEOUT = 2400
    mult = a.max_tokens_mult or (1 if a.thinking == "off" else 8)
    allow_reasoning = a.allow_reasoning or (claude and c_mode == "adaptive")  # a model that cannot switch it off
    lock = threading.Lock()
    stop = threading.Event()
    done = {}  # (id, cond) -> logged row, so a rerun resumes instead of repeating
    settled = set()  # thinking-on calls that ran out of room: no answer, never scored, not asked again
    if os.path.exists(a.out):
        for l in open(a.out, encoding="utf-8"):
            r = json.loads(l)
            if not r.get("error"):
                done[(r["id"], r["cond"])] = r
            elif r.get("cut_off") and not a.retry_cut_off:
                settled.add((r["id"], r["cond"]))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out = open(a.out, "a", encoding="utf-8")

    def log(row):
        with lock:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()

    def ask(messages, schema, name, max_tokens):
        if not claude:
            return chat(a.base_url, a.model, messages, schema, name, int(max_tokens * mult), extra, a.api_key,
                        not a.no_schema)
        cap = max(4000, max_tokens * 10) + room
        r = chat_claude(a.base_url, a.model, messages, schema, cap, a.api_key, not a.no_schema, c_think, c_effort,
                        extra)
        if r["finish"] == "max_tokens":  # cut off: one more try with twice the room (the first try is billed too)
            first_usage = r["usage"]
            r = chat_claude(a.base_url, a.model, messages, schema, cap * 2, a.api_key, not a.no_schema, c_think,
                            c_effort, extra)
            r["usage_retries"] = [first_usage]
        return r

    def call(it, cond, messages, schema, name, max_tokens, fallback=None):
        if stop.is_set():
            return {"error": "stopped"}
        row = dict(id=it["id"], cond=cond, **meta)
        try:
            try:
                row.update(ask(messages, schema, name, max_tokens))
                if fallback is not None:
                    row["prior_thinking"] = "kept"
            except ApiError as e:  # the API refused the earlier turn's thinking blocks: resend that turn as text
                if fallback is None or e.status != 400:
                    raise
                row.update(ask(fallback, schema, name, max_tokens))
                row["prior_thinking"], row["prior_thinking_error"] = "dropped", str(e)[:300]
            if row.get("finish") == "max_tokens":
                row["error"] = "max_tokens"
            if not claude and a.thinking == "on" and row.get("finish") == "length":
                # ran out of room while reasoning. At temperature 0 a second try would end the same way, so the
                # call is settled as "no answer": never scored as wrong, and not asked again
                row["error"], row["cut_off"] = "max_tokens", True
            row["parsed"] = parse(row["raw"])
            # Some LM Studio builds (Qwen 3.5/3.6 MLX) open a think block in the template, so the schema-forced
            # answer is filed under reasoning_content with empty content. That is an answer, not reasoning.
            rsn = (row.get("reasoning") or "").strip()
            if not row["raw"].strip() and rsn.startswith("{") and rsn.endswith("}") and parse(rsn) is not None:
                row["raw"], row["parsed"], row["answer_in_reasoning"] = rsn, parse(rsn), True
            if row["parsed"] is None and cond in TASHKEEL_CONDS and plain_tashkeel(row["raw"]) is not None:
                row["parsed"], row["answer_plain_text"] = plain_tashkeel(row["raw"]), True
            if (not claude and a.thinking == "on" and not row.get("error") and row["parsed"] is None
                    and not (row.get("raw") or "").strip()):
                # Stopped without leaving an answer outside its reasoning. If the reasoning ends with the answer
                # (a JSON object with our keys), that is the answer; otherwise the call gave none, and like a
                # cut-off call it is settled: not scored, not asked again (temperature 0 would repeat it)
                tail = parse((row.get("reasoning") or "")[-3000:])
                if tail is not None:  # the answer becomes the turn's text, so an explain turn can continue from it
                    row["parsed"], row["answer_from_reasoning_tail"] = tail, True
                    row["raw"] = json.dumps(tail, ensure_ascii=False)
                else:
                    row["error"], row["cut_off"], row["no_answer"] = "no_answer", True, True
        except Exception as e:  # logged, never fatal
            row["error"] = repr(e)
        log(row)
        real_reasoning = ((row.get("reasoning") or "").strip() or row.get("thinking_blocks")) \
            and not row.get("answer_in_reasoning")
        if a.thinking == "off" and not allow_reasoning and real_reasoning:
            stop.set()
            print(f"STOPPED: {a.model} produced reasoning with --thinking off "
                  f"({row.get('reasoning_tokens')} tokens). Fix the setting or pass --allow-reasoning.", flush=True)
        with lock:
            if not row.get("error"):
                done[(it["id"], cond)] = row
            elif row.get("cut_off"):
                settled.add((it["id"], cond))
        return row

    def todo(it, cond):
        return (it["id"], cond) not in done and (it["id"], cond) not in settled

    t_start = time.time()
    progress = [0]

    def do_item(it):
        if stop.is_set():
            return
        targets = "  ".join(f"{j}) {t['word']}" for j, t in enumerate(it["targets"], 1))
        n = len(it["targets"])
        sys_msg = {"role": "system", "content": SYSTEM}
        irab_user = {"role": "user", "content": IRAB_PROMPT % (it["text"], targets)}
        if "tashkeel" in conds and todo(it, "tashkeel"):
            call(it, "tashkeel", [sys_msg, {"role": "user", "content": TASHKEEL_PROMPT % it["text"]}],
                 TASHKEEL_SCHEMA, "tashkeel", 400)
        if "irab" in conds and todo(it, "irab"):
            call(it, "irab", [sys_msg, irab_user], irab_schema(n), "irab", 120 * n)
        if "explain" in conds and (explain_ids is None or it["id"] in explain_ids) \
                and todo(it, "explain_tashkeel"):
            # turn 1 is the same prompt as the standalone i'rab call; at temperature 0 the answer is the
            # same, so reuse it when we have it instead of paying for it twice. (Claude has no temperature
            # setting: there, reusing the logged turn is what makes the two turns one real conversation.)
            first = done.get((it["id"], "irab"))
            if first is None and (it["id"], "irab") not in settled:
                first = call(it, "irab", [sys_msg, irab_user], irab_schema(n), "irab", 120 * n)
            if first is None or first.get("cut_off"):  # no first turn to continue from
                log(dict(id=it["id"], cond="explain_tashkeel", **meta, error="max_tokens", cut_off=True,
                         skipped="its i'rab turn ran out of room"))
                with lock:
                    settled.add((it["id"], "explain_tashkeel"))
            elif not first.get("error"):
                follow = {"role": "user", "content": FOLLOWUP_TASHKEEL}
                as_text = [sys_msg, irab_user, {"role": "assistant", "content": first["raw"]}, follow]
                if claude and first.get("content"):
                    # that turn came with thinking blocks: send it back exactly as received (text-only if refused)
                    call(it, "explain_tashkeel",
                         [sys_msg, irab_user, {"role": "assistant", "content": first["content"]}, follow],
                         TASHKEEL_SCHEMA, "tashkeel", 400, fallback=as_text)
                else:
                    call(it, "explain_tashkeel", as_text, TASHKEEL_SCHEMA, "tashkeel", 400)
        with lock:
            progress[0] += 1
            print(f"[{meta['model']} {split} {a.thinking} r{a.run}] {progress[0]}/{len(items)} {it['id']}  "
                  f"elapsed {time.time() - t_start:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        list(ex.map(do_item, items))
    out.close()
    if stop.is_set():
        sys.exit(3)


if __name__ == "__main__":
    main()
