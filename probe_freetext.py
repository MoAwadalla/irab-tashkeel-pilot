#!/usr/bin/env python3
"""Free-text i'rab probe: separates terminology from knowledge.

run.py's i'rab prompt makes the model pick the role, the case (حالة) and the sign (علامة) from fixed lists.
Here the model writes the traditional i'rab of each target word in its own words, the way it is taught
(«اسم مجرور بإلى وعلامة جره الفتحة نيابة عن الكسرة لأنه ممنوع من الصرف»). score_freetext.py reads the case
and sign out of that text and compares them with the closed-list answers on the same words. Same system
prompt, sentence and numbered target list as run.py's IRAB_PROMPT; no label lists.

  python3 probe_freetext.py --provider anthropic --model claude-haiku-5-5 --thinking off --data pilot.jsonl

Writes runs/probes/freetext/<label>/<split>.<off|on>.r1.jsonl, one row per sentence (cond "irab_free"), and
resumes: sentences logged without an error are not asked again. --provider has no default, so a run never
reaches LM Studio by accident.

Claude: credentials, requests and thinking settings come from run.py (imported, never changed). --thinking off
sends the least thinking each model allows (run.CLAUDE_OFF), --thinking on is adaptive thinking at high effort;
token room and the one retry of a cut-off answer are run.py's. Thinking-block signatures are not stored (a
one-turn call never sends them back); the summarized thinking text is.

Spend: every Claude row logs its token usage. Before each call, the dollars logged so far anywhere under
runs/probes/freetext/ (this probe's runs and the grader's extractor calls, priced as in PRICES) are compared
with --budget-usd (default 4). Once they reach it nothing more is sent, the rows so far are kept, and the exit
code is 4. Calls already in flight finish, so the overshoot is at most one call per worker.

Local models (--provider openai: LM Studio, mlx_lm.server), ready but not run yet: run.py's rules. Temperature
0, seed 0; reasoning_effort "none" off and "high" on (--reasoning-effort overrides); --no-schema for the plain
prompt; token room x24 when thinking is on; a thinking-on call that runs out of room or leaves no answer is
settled (logged with an error, never scored, not asked again unless --retry-cut-off); an answer left at the end
of the reasoning is used; with thinking off, a model that reasons anyway stops the run (exit 3) unless
--allow-reasoning.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run  # noqa: E402  imported, never edited

COND = "irab_free"
FREE_PROMPT = (
    "أعرِب الكلمات المحددة في الجملة التالية إعرابًا تامًّا كما يُكتب في كتب الإعراب: اذكر لكل كلمة موقعها "
    "الإعرابي، وحالتها الإعرابية، وعلامة إعرابها، بعبارة كاملة.\n"
    "اكتفِ بوجهٍ إعرابيٍّ واحد لكل كلمة، ولا تذكر أوجهًا أخرى (لا تكتب «ويجوز»).\n"
    'أجب بصيغة JSON فقط وبترتيب الكلمات نفسه: {"irab_free": [{"word": "...", "text": "..."}]}\n\n'
    "الجملة: %s\n"
    "الكلمات المطلوب إعرابها: %s"
)
PROMPT_VERSION = "free-v1"
PROMPT_HASH = hashlib.sha256((run.SYSTEM + FREE_PROMPT).encode()).hexdigest()[:8]
PROBE_DIR = os.path.join(HERE, "runs", "probes", "freetext")
# Dollars per million tokens (input, output). Haiku 5.5 and Sonnet 5.5 as set for this probe (they match
# models.json); any other Claude model takes its models.json price.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0)}
TOKENS_PER_TARGET = 250  # base token room per target word (the closed list uses 120)


def load_prices():
    prices = dict(PRICES)
    try:
        for m in json.load(open(os.path.join(HERE, "models.json"), encoding="utf-8")):
            if m.get("server") == "anthropic" and m.get("price") and m.get("key") not in prices:
                prices[m["key"]] = tuple(m["price"])
    except (OSError, ValueError):
        pass
    return prices


def usage_tokens(r):
    """(input, output) tokens of one logged row, retries of a cut-off call included (as run_queue.usd)."""
    tin = tout = 0
    for u in [r.get("usage")] + (r.get("usage_retries") or []):
        if isinstance(u, dict):
            tin += sum(u.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens",
                                               "cache_read_input_tokens"))
            tout += u.get("output_tokens") or 0
    return tin, tout


def row_usd(r, prices=None):
    """Dollars for one logged row. Only Claude rows cost anything; a Claude model with no known price is
    charged at the highest known price, so the cap errs on the safe side."""
    if r.get("provider") != "anthropic":
        return 0.0
    prices = prices or PRICES
    p = prices.get(r.get("model_key")) or max(prices.values(), key=lambda x: x[1])
    tin, tout = usage_tokens(r)
    return (tin * p[0] + tout * p[1]) / 1e6


def file_usd(path, prices=None):
    total = 0.0
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                total += row_usd(json.loads(line), prices)
            except ValueError:
                continue
    return total


def spent_usd(root=PROBE_DIR, prices=None):
    """Claude dollars logged anywhere under root: the probe's runs and the grader's extractor calls."""
    return sum(file_usd(p, prices) for p in glob.glob(os.path.join(root, "**", "*.jsonl"), recursive=True))


def free_schema(n):
    item = {"type": "object",
            "properties": {"word": {"type": "string", "maxLength": 24}, "text": {"type": "string", "maxLength": 600}},
            "required": ["word", "text"], "additionalProperties": False}
    return {"type": "object",
            "properties": {"irab_free": {"type": "array", "items": item, "minItems": n, "maxItems": n}},
            "required": ["irab_free"], "additionalProperties": False}


def targets_line(it):
    """The numbered target list, exactly as run.py builds it for IRAB_PROMPT (skipped targets are asked too)."""
    return "  ".join(f"{j}) {t['word']}" for j, t in enumerate(it["targets"], 1))


def messages_for(it):
    return [{"role": "system", "content": run.SYSTEM},
            {"role": "user", "content": FREE_PROMPT % (it["text"], targets_line(it))}]


def parse_free(raw):
    """Last JSON object in the text that carries "irab_free" (tolerates code fences and text before it)."""
    s = raw or ""
    end = s.rfind("}")
    while end != -1:
        start = s.rfind("{", 0, end)
        while start != -1:
            try:
                obj = json.loads(s[start:end + 1])
                if isinstance(obj, dict) and "irab_free" in obj:
                    return obj
            except ValueError:
                pass
            start = s.rfind("{", 0, start)
        end = s.rfind("}", 0, end)
    return None


def ask_claude(base_url, model, messages, schema, max_tokens, cred, structured, think, effort, extra, room):
    """One Claude call made the way run.py's ask() makes it: a cap of max(4000, 10 x base) plus room for
    thinking, and one retry with twice the cap when the answer is cut off (both tries billed and logged).
    The thinking blocks with their signatures are dropped; the summarized thinking text stays in "reasoning"."""
    cap = max(4000, max_tokens * 10) + room
    r = run.chat_claude(base_url, model, messages, schema, cap, cred, structured, think, effort, extra)
    if r["finish"] == "max_tokens":
        first = r["usage"]
        r = run.chat_claude(base_url, model, messages, schema, cap * 2, cred, structured, think, effort, extra)
        r["usage_retries"] = [first]
    r.pop("content", None)
    return r


def claude_base_url(given=""):
    return given or os.environ.get("ANTHROPIC_BASE_URL", "") or "https://api.anthropic.com/v1"


def no_credentials_message(key_file):
    return ("No Claude credentials: sign in with `ant auth login`, or set ANTHROPIC_API_KEY, or put "
            f"ANTHROPIC_API_KEY=... in {key_file}" + (f" (ant: {run._ANT['error']})" if run._ANT["error"] else ""))


def main():
    ap = argparse.ArgumentParser(description="Free-text i'rab probe (see the module docstring).")
    ap.add_argument("--provider", required=True, choices=["anthropic", "openai"],
                    help="anthropic = the Claude API; openai = an OpenAI-compatible local server (LM Studio, "
                         "mlx_lm.server). No default, so a run never reaches LM Studio by accident")
    ap.add_argument("--base-url", default="",
                    help="default: $ANTHROPIC_BASE_URL or the Claude API; http://localhost:1234/v1 for openai")
    ap.add_argument("--key-file", default=os.path.join(HERE, ".env"),
                    help="file with an ANTHROPIC_API_KEY=... line, read when the variable is not set")
    ap.add_argument("--claude-off", default="", choices=["", "disabled", "between_tools", "adaptive"],
                    help="override what --thinking off sends to a Claude model (default: run.CLAUDE_OFF)")
    ap.add_argument("--model", required=True, help="model key sent to the server")
    ap.add_argument("--label", default="", help="name logged for the model and used in the out path; default --model")
    ap.add_argument("--quant", default="", help="quantization, logged (default 'api' for Claude)")
    ap.add_argument("--thinking", default="off", choices=["off", "on"])
    ap.add_argument("--reasoning-effort", default="",
                    help="override the effort sent (local default: none off, high on; Claude: run.claude_setup)")
    ap.add_argument("--allow-reasoning", action="store_true",
                    help="with --thinking off, do not stop when reasoning appears (models that cannot switch it off)")
    ap.add_argument("--max-tokens-mult", type=float, default=0,
                    help="scale the local token room (default 1 off, 24 on)")
    ap.add_argument("--retry-cut-off", action="store_true",
                    help="ask again the thinking-on calls that ran out of room in an earlier run")
    ap.add_argument("--run", type=int, default=1, help="run number, logged and used in the out path")
    ap.add_argument("--workers", type=int, default=1, help="sentences in flight at once")
    ap.add_argument("--data", default="pilot.jsonl")
    ap.add_argument("--out", default="", help="default runs/probes/freetext/<label>/<split>.<off|on>.r<run>.jsonl")
    ap.add_argument("--ids", default="", help="comma-separated sentence ids; default all")
    ap.add_argument("--extra", default="{}", help="JSON merged into every request body")
    ap.add_argument("--no-schema", action="store_true", help="send no JSON schema (plain-prompt JSON)")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "none"), help="local servers only")
    ap.add_argument("--budget-usd", type=float, default=4.0,
                    help="hard cap on the Claude dollars logged under runs/probes/freetext/ (probe + grader)")
    ap.add_argument("--probe-dir", default=PROBE_DIR, help=argparse.SUPPRESS)  # the offline test points it elsewhere
    a = ap.parse_args()

    items = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    if a.ids:
        keep = [x.strip() for x in a.ids.split(",") if x.strip()]
        unknown = sorted(set(keep) - {it["id"] for it in items})
        if unknown:
            sys.exit(f"Unknown ids for {a.data}: {', '.join(unknown)}")
        items = [it for it in items if it["id"] in set(keep)]
    split = os.path.splitext(os.path.basename(a.data))[0]
    label = a.label or a.model
    out_path = a.out or os.path.join(a.probe_dir, label, f"{split}.{a.thinking}.r{a.run}.jsonl")
    claude = a.provider == "anthropic"
    extra = json.loads(a.extra)
    meta = dict(model=label, model_key=a.model, quant=a.quant or ("api" if claude else ""), thinking=a.thinking,
                split=split, run=a.run, prompt_version=PROMPT_VERSION, prompt_hash=PROMPT_HASH,
                ids_scope=",".join(it["id"] for it in items) if a.ids else "all")
    prices = load_prices()
    cred = c_think = c_effort = c_mode = None
    room = 0
    if claude:
        if a.model not in prices:
            sys.exit(f"No price known for {a.model}: add it to PRICES in probe_freetext.py so the spend cap can be kept")
        a.base_url = claude_base_url(a.base_url)
        source, cred = run.claude_credentials(a.key_file)
        if not source:
            sys.exit(no_credentials_message(a.key_file))
        c_think, c_effort, c_mode = run.claude_setup(a.model, a.thinking, a.reasoning_effort, a.claude_off)
        room = 16000 if a.thinking == "on" else 6000 if c_mode == "adaptive" else 0  # thinking counts toward the cap
        meta.update(provider="anthropic", thinking_mode=c_mode, reasoning_effort=c_effort or "model default",
                    auth="ant sign-in" if callable(cred) else "api key")
        print(f"[{label}] --thinking {a.thinking}: thinking {c_think['type']}, effort {c_effort or 'model default'}",
              flush=True)
    else:
        a.base_url = a.base_url or "http://localhost:1234/v1"
        extra.setdefault("reasoning_effort", a.reasoning_effort or ("none" if a.thinking == "off" else "high"))
        meta.update(provider="openai", reasoning_effort=extra.get("reasoning_effort"))
        if a.no_schema:
            meta["no_schema"] = True
        if a.thinking == "on":
            run.TIMEOUT = 2400  # run.chat reads this module global: long reasoning gets the same 40 minutes
    mult = a.max_tokens_mult or (1 if a.thinking == "off" else 24)
    allow_reasoning = a.allow_reasoning or (claude and c_mode == "adaptive")  # a model that cannot switch it off

    done, settled = set(), set()
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("cond") != COND:
                continue
            if not r.get("error"):
                done.add(r["id"])
            elif r.get("cut_off") and not a.retry_cut_off:
                settled.add(r["id"])
    probe_root = os.path.abspath(a.probe_dir)
    inside = os.path.abspath(out_path).startswith(probe_root + os.sep)
    spent = [0.0]
    if claude:
        spent[0] = spent_usd(probe_root, prices) + (0.0 if inside else file_usd(out_path, prices))
        if spent[0] >= a.budget_usd:
            print(f"Not started: Claude spend logged for this probe is ${spent[0]:.4f}, at or over the "
                  f"${a.budget_usd:g} cap (--budget-usd).", flush=True)
            sys.exit(4)
    todo = [it for it in items if it["id"] not in done and it["id"] not in settled]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    out = open(out_path, "a", encoding="utf-8")
    print(f"[{label} {split} {a.thinking} r{a.run}] {len(todo)} of {len(items)} sentences to ask -> {out_path}"
          + (f" | spend so far ${spent[0]:.4f} of ${a.budget_usd:g}" if claude else ""), flush=True)

    lock = threading.Lock()
    stop = threading.Event()  # thinking guard
    over = threading.Event()  # spend cap reached
    progress = [0]
    t_start = time.time()

    def ask(it):
        n = len(it["targets"])
        base = TOKENS_PER_TARGET * n
        if claude:
            return ask_claude(a.base_url, a.model, messages_for(it), free_schema(n), base, cred, not a.no_schema,
                              c_think, c_effort, extra, room)
        return run.chat(a.base_url, a.model, messages_for(it), free_schema(n), COND, int(base * mult), extra,
                        a.api_key, not a.no_schema)

    def do_item(it):
        if stop.is_set() or over.is_set():
            return
        if claude:
            with lock:
                if spent[0] >= a.budget_usd:
                    over.set()
                    return
        row = dict(id=it["id"], cond=COND, n_targets=len(it["targets"]), **meta)
        try:
            row.update(ask(it))
            if row.get("finish") == "max_tokens":
                row["error"] = "max_tokens"
            if not claude and a.thinking == "on" and row.get("finish") == "length":
                # ran out of room while reasoning: at temperature 0 a second try ends the same way, so the call is
                # settled as "no answer" (never scored, not asked again)
                row["error"], row["cut_off"] = "max_tokens", True
            row["parsed"] = parse_free(row["raw"])
            rsn = (row.get("reasoning") or "").strip()
            if not row["raw"].strip() and rsn.startswith("{") and rsn.endswith("}") and parse_free(rsn) is not None:
                row["raw"], row["parsed"], row["answer_in_reasoning"] = rsn, parse_free(rsn), True  # LM Studio quirk
            if (not claude and a.thinking == "on" and not row.get("error") and row["parsed"] is None
                    and not (row.get("raw") or "").strip()):
                tail = parse_free((row.get("reasoning") or "")[-6000:])
                if tail is not None:  # the answer left at the end of the reasoning
                    row["parsed"], row["answer_from_reasoning_tail"] = tail, True
                    row["raw"] = json.dumps(tail, ensure_ascii=False)
                else:
                    row["error"], row["cut_off"], row["no_answer"] = "no_answer", True, True
        except Exception as e:  # logged, never fatal
            row["error"] = repr(e)
        real_reasoning = ((row.get("reasoning") or "").strip() or row.get("thinking_blocks")) \
            and not row.get("answer_in_reasoning")
        if a.thinking == "off" and not allow_reasoning and real_reasoning:
            row["error"] = "unexpected_reasoning"
            stop.set()
            print(f"STOPPED: {a.model} produced reasoning with --thinking off. Fix the setting or pass "
                  f"--allow-reasoning.", flush=True)
        elif not row.get("error") and (row.get("finish") == "length" or row.get("parsed") is None):
            row["error"] = "max_tokens" if row.get("finish") == "length" else "no_irab"
        cost = row_usd(row, prices) if claude else 0.0
        if claude:
            row["usd"] = round(cost, 6)
        with lock:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            spent[0] += cost
            if not row.get("error"):
                done.add(it["id"])
            elif row.get("cut_off"):
                settled.add(it["id"])
            progress[0] += 1
            print(f"[{label} {split} {a.thinking} r{a.run}] {progress[0]}/{len(todo)} {it['id']}"
                  f"{'  ERROR ' + str(row['error'])[:120] if row.get('error') else ''}"
                  f"  elapsed {time.time() - t_start:.0f}s" + (f"  spend ${spent[0]:.4f}" if claude else ""),
                  flush=True)

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        list(ex.map(do_item, todo))
    out.close()
    print(f"[{label} {split} {a.thinking} r{a.run}] answered {len(done)} of {len(items)} sentences"
          + (f"; settled with no answer: {len(settled)}" if settled else "")
          + (f"; Claude spend logged for this probe: ${spent[0]:.4f} (cap ${a.budget_usd:g})" if claude else ""),
          flush=True)
    if stop.is_set():
        sys.exit(3)
    if over.is_set():
        print(f"Stopped at the ${a.budget_usd:g} spend cap (--budget-usd); the rows so far are kept.", flush=True)
        sys.exit(4)


if __name__ == "__main__":
    main()
