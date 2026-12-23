"""Wrong-i'rab probe, step 2: the runner. Three conditions per sentence, each a fresh conversation:

  none     diacritize the sentence: run.py's tashkeel prompt, unchanged
  correct  the same prompt, then the gold i'rab of all the sentence's targets
  wrong    the same, with ONE target's i'rab replaced by a wrong one (build_wrong_irab.py)

  python3 probe_wrong_irab.py --provider anthropic --model claude-haiku-5-5 --thinking off \
      --data pilot.jsonl --ids s09,s13,s18 --workers 3 --budget-usd 2

Flags follow run.py. One row per (sentence, condition) goes to
runs/probes/wrong_irab/<label>/<split>.<off|on>.r<run>.jsonl; a rerun of the same command resumes (rows logged
without an error are not asked again).

Claude: run.py's credentials (ANTHROPIC_API_KEY, the .env file, else your ant sign-in) and its Messages API code
(claude_setup, CLAUDE_OFF, chat_claude), with run.py's token room and its one retry with twice the room when an
answer is cut off. Nothing secret is printed or logged, and thinking blocks are not stored (no signatures; the
summarized reasoning text is kept, as run.py does).

--budget-usd is a hard cap for the whole probe. Spend is counted from the token usage logged in every file under
--spend-dir (default runs/probes/wrong_irab/, all models), at the price logged with each row (Haiku 5.5 $0.10/$0.50,
Sonnet 5.5 $2/$10 per million tokens in/out; models.json for other Claude models). A call starts only if its worst
case (one token per prompt character, plus its max_tokens of output) still fits under the cap along with the calls
already in flight; when one does not, the run stops (exit code 4), keeping its rows. Run one process at a time if
the cap must hold exactly: a second process's in-flight calls are not visible here.

Local models (OpenAI-compatible server): run.py's chat() at temperature 0 and seed 0, and run.py's thinking rules:
reasoning_effort "none" when off (a model that still reasons stops the run, exit code 3), "high" when on with 8x
the token room; a thinking-on call that runs out of room, or ends with no answer outside its reasoning, is settled
as no answer and not asked again (--retry-cut-off asks again). It will not talk to ports 1234 or 8080 (LM Studio,
mlx_lm.server) while runs/queue.log shows the run queue still going.
"""
import sys

sys.dont_write_bytecode = True  # importing run.py and friends must not add files to the repo

import argparse
import glob
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import run
from run import TASHKEEL_SCHEMA, chat, chat_claude, claude_credentials, claude_setup, parse, plain_tashkeel
import build_wrong_irab as B

HERE = os.path.dirname(os.path.abspath(__file__))
PROBE_DIR = os.path.join(HERE, "runs", "probes", "wrong_irab")
CONDS = ("none", "correct", "wrong")
MAX_TOKENS = 400  # run.py's limit for one tashkeel answer
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0)}  # $ per million tokens in, out
QUEUE_PORTS = "1234,8080"  # LM Studio and mlx_lm.server, which the run queue drives
EXIT_GUARD, EXIT_BUDGET = 3, 4


class BudgetStop(Exception):
    pass


def models_json_price(key):
    try:
        for m in json.load(open(os.path.join(HERE, "models.json"), encoding="utf-8")):
            if key in (m.get("key"), m.get("label")) and m.get("price"):
                return tuple(m["price"])
    except (OSError, ValueError):
        pass
    return None


def rows_of(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def tokens(usages):
    tin = tout = 0
    for u in usages:
        if isinstance(u, dict):
            tin += sum(u.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
            tout += u.get("output_tokens") or 0
    return tin, tout


def usd(usages, price):
    if not price:
        return 0.0
    tin, tout = tokens(usages)
    return (tin * price[0] + tout * price[1]) / 1e6


def row_usd(r):
    """Dollars for one logged row, as run_queue.usd() counts them (usage plus any cut-off first try)."""
    price = r.get("price_per_mtok") or PRICES.get(r.get("model_key"))
    return usd([r.get("usage")] + (r.get("usage_retries") or []), price)


class Spend:
    """What the whole probe has spent: our own rows as they are logged, every other file under the spend
    directory re-read whenever it changes, and holds for the calls in flight."""

    def __init__(self, root, own):
        self.root, self.own_path = os.path.abspath(root), os.path.abspath(own)
        self.own = sum(row_usd(r) for r in rows_of(own))
        self.cache, self.inflight, self.lock = {}, 0.0, threading.Lock()

    def others(self):
        tot = 0.0
        for p in glob.glob(os.path.join(self.root, "**", "*.jsonl"), recursive=True):
            p = os.path.abspath(p)
            if p == self.own_path:
                continue
            try:
                st = os.stat(p)
            except OSError:
                continue
            c = self.cache.get(p)
            if c is None or c[:2] != (st.st_size, st.st_mtime):
                c = (st.st_size, st.st_mtime, sum(row_usd(r) for r in rows_of(p)))
                self.cache[p] = c
            tot += c[2]
        return tot

    def total(self):
        with self.lock:
            return self.others() + self.own

    def reserve(self, amount, budget, old=0.0):
        """Hold `amount` for a call (in place of an earlier hold `old`) if it fits under the budget."""
        with self.lock:
            if self.others() + self.own + self.inflight - old + amount > budget:
                return False
            self.inflight += amount - old
            return True

    def release(self, amount):
        with self.lock:
            self.inflight -= amount

    def settle(self, held, row):
        with self.lock:
            self.inflight -= held
            self.own += row_usd(row)


def queue_running(path):
    """Only queue-level events start or stop a queue. An interrupt logs 'stopped'."""
    last = None
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                fields = line.rstrip("\n").split("\t")
                if len(fields) > 3 and fields[1:3] == ["-", "-"]:
                    if fields[3] == "queue":
                        last = fields[-1].strip()
                    elif fields[3] == "stopped":
                        last = "finished"
    except OSError:
        return False
    return last is not None and last != "finished"


def main():
    ap = argparse.ArgumentParser(description="Wrong-i'rab probe runner (see the module docstring).")
    ap.add_argument("--provider", default="openai", choices=["openai", "anthropic"],
                    help="openai = any OpenAI-compatible server (LM Studio, mlx_lm); anthropic = the Claude API")
    ap.add_argument("--base-url", default="", help="default http://localhost:1234/v1, or the Claude API for anthropic")
    ap.add_argument("--key-file", default=os.path.join(HERE, ".env"),
                    help="file with an ANTHROPIC_API_KEY=... line, read when the variable is not set")
    ap.add_argument("--claude-off", default="", choices=["", "disabled", "between_tools", "adaptive"],
                    help="override what --thinking off sends to a Claude model (default: run.py's CLAUDE_OFF)")
    ap.add_argument("--model", required=True, help="model key sent to the server")
    ap.add_argument("--label", default="", help="name logged for the model and used in the out path; default --model")
    ap.add_argument("--quant", default="", help="quantization, logged")
    ap.add_argument("--thinking", default="off", choices=["off", "on"])
    ap.add_argument("--reasoning-effort", default="", help="override the value sent (local default: none off, high on)")
    ap.add_argument("--allow-reasoning", action="store_true",
                    help="with --thinking off, do not stop when reasoning appears (models that cannot switch it off)")
    ap.add_argument("--max-tokens-mult", type=float, default=0, help="local token limit scale (default 1 off, 8 on)")
    ap.add_argument("--retry-cut-off", action="store_true", help="ask again the calls settled as cut off")
    ap.add_argument("--run", type=int, default=1, help="run number, logged and used in the out path")
    ap.add_argument("--workers", type=int, default=1, help="sentences in flight at once")
    ap.add_argument("--data", default="pilot.jsonl", help="the split: pilot.jsonl (MSA) or classical.jsonl")
    ap.add_argument("--items", default=B.OUT, help="items written by build_wrong_irab.py")
    ap.add_argument("--out", default="", help="default runs/probes/wrong_irab/<label>/<split>.<off|on>.r<run>.jsonl")
    ap.add_argument("--conditions", default=",".join(CONDS))
    ap.add_argument("--ids", default="", help="comma-separated sentence ids; default all with an item")
    ap.add_argument("--extra", default="{}", help="JSON merged into every request body")
    ap.add_argument("--no-schema", action="store_true", help="do not send the JSON schema (plain-prompt JSON)")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "none"), help="local server key")
    ap.add_argument("--budget-usd", type=float, default=2.0, help="hard cap for the whole probe, all models")
    ap.add_argument("--spend-dir", default=PROBE_DIR, help="where the logged spend is counted")
    ap.add_argument("--price", default="", help="IN,OUT dollars per million tokens (default: built-in, then models.json)")
    ap.add_argument("--queue-log", default=os.path.join(HERE, "runs", "queue.log"))
    ap.add_argument("--queue-ports", default=QUEUE_PORTS, help="ports left alone while the queue runs")
    ap.add_argument("--ignore-queue", action="store_true", help="talk to those ports even while the queue runs")
    a = ap.parse_args()

    claude = a.provider == "anthropic"
    if not claude:
        a.base_url = a.base_url or "http://localhost:1234/v1"
        port = urlparse(a.base_url).port
        busy = {int(p) for p in a.queue_ports.split(",") if p.strip()}
        if port in busy and not a.ignore_queue and queue_running(a.queue_log):
            sys.exit(f"Not started: the run queue is still going ({a.queue_log} has no 'queue finished' yet) and "
                     f"{a.base_url} is one of its servers. Wait for it to finish, or pass --ignore-queue.")

    split = os.path.splitext(os.path.basename(a.data))[0]
    data = {r["id"]: r for r in (json.loads(l) for l in open(a.data, encoding="utf-8"))}
    items = [x for x in B.load_items(a.items) if x["split"] == split]
    if a.ids:
        keep = set(a.ids.split(","))
        items = [x for x in items if x["id"] in keep]
    if not items:
        sys.exit(f"No items for split {split!r}" + (f" and ids {a.ids}" if a.ids else "") + f" in {a.items}")
    stale = [x["id"] for x in items if x["id"] not in data or data[x["id"]]["text"] != x["text"]]
    if stale:
        sys.exit(f"{a.items} does not match {a.data} ({', '.join(stale[:5])}): rerun build_wrong_irab.py")
    conds = [c for c in a.conditions.split(",") if c]
    bad = set(conds) - set(CONDS)
    if bad:
        sys.exit(f"Unknown condition(s): {', '.join(sorted(bad))}")

    label = a.label or a.model
    out_path = a.out or os.path.join(PROBE_DIR, label, f"{split}.{a.thinking}.r{a.run}.jsonl")
    extra = json.loads(a.extra)
    meta = dict(model=label, model_key=a.model, quant=a.quant, thinking=a.thinking, split=split, run=a.run,
                probe="wrong_irab", probe_version=B.VERSION, probe_hash=B.PROBE_HASH,
                items_hash=B.items_hash(a.items))
    price = None
    c_think = c_effort = c_mode = None
    room = 0
    if claude:
        a.base_url = a.base_url or "https://api.anthropic.com/v1"
        if a.price:
            price = tuple(float(v) for v in a.price.split(","))
        else:
            price = PRICES.get(a.model) or models_json_price(a.model)
        if not price or len(price) != 2:
            sys.exit(f"No price known for {a.model}: pass --price IN,OUT (dollars per million tokens)")
        source, a.api_key = claude_credentials(a.key_file)
        if not source:
            sys.exit("No Claude credentials: sign in with `ant auth login`, or set ANTHROPIC_API_KEY, or put "
                     f"ANTHROPIC_API_KEY=... in {a.key_file}" + (f" (ant: {run._ANT['error']})" if run._ANT["error"] else ""))
        c_think, c_effort, c_mode = claude_setup(a.model, a.thinking, a.reasoning_effort, a.claude_off)
        room = 16000 if a.thinking == "on" else 6000 if c_mode == "adaptive" else 0  # thinking counts toward max_tokens
        meta.update(provider="anthropic", thinking_mode=c_mode, reasoning_effort=c_effort or "model default",
                    auth="ant sign-in" if callable(a.api_key) else "api key", price_per_mtok=list(price))
        print(f"[{label}] --thinking {a.thinking}: thinking {c_think['type']}, effort {c_effort or 'model default'}; "
              f"credentials: {source}", flush=True)
    else:
        effort = a.reasoning_effort or ("none" if a.thinking == "off" else "high")
        extra.setdefault("reasoning_effort", effort)
        meta["reasoning_effort"] = extra.get("reasoning_effort")
        if a.no_schema:
            meta["no_schema"] = True
        if a.thinking == "on":
            run.TIMEOUT = 2400  # run.py's limit for a thinking-on local call
    mult = a.max_tokens_mult or (1 if a.thinking == "off" else 8)
    allow_reasoning = a.allow_reasoning or (claude and c_mode == "adaptive")

    done, settled = set(), set()
    for r in rows_of(out_path):
        if not r.get("error"):
            done.add((r["id"], r["cond"]))
        elif r.get("cut_off") and not a.retry_cut_off:
            settled.add((r["id"], r["cond"]))
    spend = Spend(a.spend_dir, out_path)
    start_total = spend.total()
    if claude and start_total >= a.budget_usd:
        print(f"Budget: ${start_total:.4f} already spent of ${a.budget_usd:.2f}; nothing started.", flush=True)
        sys.exit(EXIT_BUDGET)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    out = open(out_path, "a", encoding="utf-8")
    lock = threading.Lock()
    stop, guard, budget_hit = threading.Event(), threading.Event(), threading.Event()
    counts = {"rows": 0, "errors": 0}

    def log(row, held):
        with lock:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            counts["rows"] += 1
            counts["errors"] += bool(row.get("error"))
        spend.settle(held, row)

    def worst(chars, max_out):
        return (chars * price[0] + max_out * price[1]) / 1e6

    def ask_claude(msgs):
        """run.py's ask() for Claude, plus the budget hold. Returns (response row, dollars still held)."""
        chars = sum(len(m["content"]) for m in msgs) + 200  # input tokens are at most one per character
        cap = max(4000, MAX_TOKENS * 10) + room
        held = worst(chars, cap)
        if not spend.reserve(held, a.budget_usd):
            raise BudgetStop()
        try:
            r = chat_claude(a.base_url, a.model, msgs, TASHKEEL_SCHEMA, cap, a.api_key, not a.no_schema, c_think,
                            c_effort, extra)
        except Exception:
            spend.release(held)
            raise
        if r["finish"] == "max_tokens":  # cut off: one more try with twice the room (the first try is billed too)
            need = usd([r.get("usage")], price) + worst(chars, cap * 2)
            if spend.reserve(need, a.budget_usd, old=held):
                held = need
                try:
                    r2 = chat_claude(a.base_url, a.model, msgs, TASHKEEL_SCHEMA, cap * 2, a.api_key,
                                     not a.no_schema, c_think, c_effort, extra)
                    r2["usage_retries"] = [r.get("usage")]
                    r = r2
                except Exception as e:
                    r["retry_error"] = repr(e)[:300]
            else:
                r["retry_skipped"] = "budget"
        return r, held

    def call(item, cond):
        if stop.is_set():
            return
        msgs = B.messages(item, cond)
        row = dict(id=item["id"], cond=cond, kind=item["kind"], word=item["word"], target=item["target"],
                   gold_mark=item["gold_mark"], implied_mark=item["implied_mark"], **meta)
        held = 0.0
        try:
            if claude:
                r, held = ask_claude(msgs)
            else:
                r = chat(a.base_url, a.model, msgs, TASHKEEL_SCHEMA, "tashkeel", int(MAX_TOKENS * mult), extra,
                         a.api_key, not a.no_schema)
            r.pop("content", None)  # thinking blocks as received: their signatures are not kept
            row.update(r)
            if row.get("finish") == "max_tokens":
                row["error"] = "max_tokens"
            if not claude and a.thinking == "on" and row.get("finish") == "length":
                # out of room while reasoning: at temperature 0 a second try ends the same way, so it is settled
                row["error"], row["cut_off"] = "max_tokens", True
            row["parsed"] = parse(row["raw"])
            rsn = (row.get("reasoning") or "").strip()
            if not row["raw"].strip() and rsn.startswith("{") and rsn.endswith("}") and parse(rsn) is not None:
                row["raw"], row["parsed"], row["answer_in_reasoning"] = rsn, parse(rsn), True
            if row["parsed"] is None and plain_tashkeel(row["raw"]) is not None:
                row["parsed"], row["answer_plain_text"] = plain_tashkeel(row["raw"]), True
            if (not claude and a.thinking == "on" and not row.get("error") and row["parsed"] is None
                    and not (row.get("raw") or "").strip()):
                tail = parse((row.get("reasoning") or "")[-3000:])
                if tail is not None:
                    row["parsed"], row["answer_from_reasoning_tail"] = tail, True
                    row["raw"] = json.dumps(tail, ensure_ascii=False)
                else:
                    row["error"], row["cut_off"], row["no_answer"] = "no_answer", True, True
        except BudgetStop:
            budget_hit.set()
            stop.set()
            return  # nothing was sent, so nothing is logged
        except Exception as e:  # logged, never fatal
            row["error"] = repr(e)
        real_reasoning = ((row.get("reasoning") or "").strip() or row.get("thinking_blocks")) \
            and not row.get("answer_in_reasoning")
        if a.thinking == "off" and not allow_reasoning and real_reasoning:
            row["error"] = "unexpected_reasoning"
            guard.set()
            stop.set()
            print(f"STOPPED: {a.model} produced reasoning with --thinking off. Fix the setting or pass "
                  f"--allow-reasoning.", flush=True)
        elif not row.get("error") and (row.get("finish") == "length" or
                                       not str((row.get("parsed") or {}).get("tashkeel") or "").strip()):
            row["error"] = "max_tokens" if row.get("finish") == "length" else "no_tashkeel"
        log(row, held)
        with lock:
            if not row.get("error"):
                done.add((item["id"], cond))
            elif row.get("cut_off"):
                settled.add((item["id"], cond))

    t0 = time.time()
    progress = [0]

    def do_item(item):
        for cond in conds:
            if stop.is_set():
                return
            if (item["id"], cond) not in done and (item["id"], cond) not in settled:
                call(item, cond)
        with lock:
            progress[0] += 1
            n = progress[0]
        print(f"[{label} {split} {a.thinking} r{a.run}] {n}/{len(items)} {item['id']}  "
              f"elapsed {time.time() - t0:.0f}s  probe spend ${spend.total():.4f}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        list(ex.map(do_item, items))
    out.close()
    total = spend.total()
    print(f"done: {counts['rows']} rows logged ({counts['errors']} with an error) -> {out_path}", flush=True)
    if claude:
        print(f"spend: ${total - start_total:.4f} this run, ${total:.4f} for the whole probe "
              f"(cap ${a.budget_usd:.2f})", flush=True)
    if guard.is_set():
        sys.exit(EXIT_GUARD)
    if budget_hit.is_set():
        print(f"Budget: the next call could cross the ${a.budget_usd:.2f} cap, so the run stopped; "
              f"rows so far are kept.", flush=True)
        sys.exit(EXIT_BUDGET)


if __name__ == "__main__":
    main()
