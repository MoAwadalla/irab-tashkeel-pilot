"""Local Gemma warning experiment and paired Qwen replication.

python3 -B -u run_followup.py [--trial] [gemma | qwen | both]
Existing calls are reused only if the prompt and generation settings match.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import build_wrong_irab as design
import probe_freetext as free
import run
from run_gemma_probes import CHAT, MLX_SERVER, await_server
from run_local_probes import ROOT, wait_for_gpu, wait_for_slot

GEMMA, QWEN = "gemma-4-e4b", "qwen3.5-4b"
RAW = ROOT / "runs/probes/followup"
RESULTS = ROOT / "results/followup"
WARNING = "قد يتضمّن الإعراب المرفق أخطاءً. تحقّق من صحّته بنفسك في ضوء سياق الجملة قبل تشكيلها."
MODES = ("off", "on")
TRIAL = ("s09", "s03", "c04")
SPLITS = tuple(design.SPLITS)


def rows(path):
    if path.exists():
        with path.open() as f:
            for line in f:
                yield json.loads(line)


def settings(label, mode):
    config = dict(max_tokens=4096, seed=0, temperature=0,
                  reasoning_effort="high" if mode == "on" else "none",
                  chat_template_kwargs={"enable_thinking": mode == "on"})
    if label == QWEN:
        # Greedy Qwen previously repeated its reasoning until exhausting the cap.
        config.update(max_tokens=16384, temperature=0.7, top_p=0.95, top_k=20, presence_penalty=1.0)
    return config


def request(label, item, cond):
    if cond == free.COND:
        return free.messages_for(item)
    msgs = design.messages(item, cond)
    if label == GEMMA:
        assert cond in ("correct", "wrong")
        msgs[-1]["content"] += "\n\n" + WARNING
    return msgs


def jobs(label):
    for split in SPLITS:
        if label == QWEN:
            for item in rows(ROOT / design.SPLITS[split]):
                yield split, "freetext", item, free.COND
        for item in design.load_items():
            if item["split"] == split:
                for cond in (("correct", "wrong") if label == GEMMA else ("none", "correct", "wrong")):
                    yield split, "warning" if label == GEMMA else "wrong_irab", item, cond


def output(label, probe, split, mode):
    return RAW / probe / label / f"{split}.{mode}.r1.jsonl"


def assess(response, mode, cond, n):
    """Reject incomplete answers, including JSON appearing only in private reasoning."""
    r = dict(response)
    reasoning = bool((r.get("reasoning") or "").strip())
    raw = r.get("raw") or ""
    if reasoning != (mode == "on"):
        r["error"] = "mode_mismatch"
    elif r.get("finish") in ("length", "max_tokens"):
        r.update(error="max_tokens", cut_off=True)
    elif not raw.strip():
        r["error"] = "no_answer"
    elif cond == free.COND:
        r["parsed"] = free.parse_free(raw)
        lst = (r["parsed"] or {}).get(free.COND)
        if not isinstance(lst, list) or len(lst) != n or not all(isinstance(x, dict) for x in lst):
            r["error"] = "no_irab"
    else:
        r["parsed"] = run.parse(raw) or run.plain_tashkeel(raw)
        text = (r["parsed"] or {}).get("tashkeel")
        if not isinstance(text, str) or not text.strip():
            r["error"] = "no_tashkeel"
    return r


def fingerprint(messages, config, template):
    payload = json.dumps([messages, config, template], sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def batch(label, server, template, trial):
    tasks = list(jobs(label))
    previous = {}
    for path in RAW.glob(f"*/{label}/*.jsonl"):
        for r in rows(path):
            key = (path, r["id"], r["cond"])
            if key in previous:
                raise ValueError(f"Duplicate {key}")
            previous[key] = r
    progress = {mode: 0 for mode in MODES}
    errors = {mode: 0 for mode in MODES}
    for sample in ([True] if trial else [True, False]):
        for mode in MODES:
            config = settings(label, mode)
            for split, probe, item, cond in tasks:
                sid = item["id"]
                if (sid in TRIAL) != sample:
                    continue
                msgs = request(label, item, cond)
                signature = fingerprint(msgs, config, template)
                path = output(label, probe, split, mode)
                key = (path, sid, cond)
                progress[mode] += 1
                if key in previous:
                    r = previous[key]
                    if r["signature"] != signature or r["model"] != label or r["thinking"] != mode:
                        raise ValueError(f"Different setup in {path} for {sid} {cond}")
                else:
                    wait_for_slot("default_model", native=True)
                    if server.poll() is not None:
                        raise SystemExit("Local MLX server stopped")
                    response = run.chat(CHAT + "/v1", "default_model", msgs, None, cond,
                                        config["max_tokens"], config, "none", structured=False)
                    n = len(item.get("targets", []))
                    r = assess(response, mode, cond, n)
                    r.update(id=sid, cond=cond, split=split, model=label, thinking=mode, probe=probe,
                             run=1, ids_scope=sid, backend="mlx_lm.server", quant="8bit", no_schema=True,
                             config=config, signature=signature, template_sha256=template, usd=0)
                    if probe == "freetext":
                        r.update(n_targets=n, prompt_hash=free.PROMPT_HASH)
                    else:
                        r.update(word=item["word"], target=item["target"], kind=item["kind"],
                                 items_hash=design.items_hash(design.OUT), base_probe_hash=design.PROBE_HASH,
                                 warning=WARNING if label == GEMMA else "")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("a") as stream:
                        print(json.dumps(r, ensure_ascii=False), file=stream)
                    previous[key] = r
                    print(time.strftime("%F %T"), label, mode, f"{progress[mode]}/{len(tasks)}", sid, cond,
                          r.get("error", "ok"), (r.get("usage") or {}).get("completion_tokens"), r["seconds"], flush=True)
                if r.get("error") == "mode_mismatch":
                    raise SystemExit(f"Unverified thinking mode in {key}")
                errors[mode] += int(bool(r.get("error")))
            print(label, mode, "trial" if sample else "complete", progress[mode], "failures", errors[mode], flush=True)
            if sample:
                for cond in {c for _, _, _, c in tasks}:
                    if not any(p == output(label, r["probe"], r["split"], mode) and sid in TRIAL and c == cond
                               and not r.get("error") for (p, sid, c), r in previous.items()):
                        # The 16k Qwen run explicitly measures failures as well as accuracy.
                        # A verified mode with a cutoff is distinct from a broken toggle.
                        if label == QWEN and mode == "on" and not trial:
                            print(f"No usable trial answer for {cond}. Continue counting missing answers.", flush=True)
                            continue
                        raise SystemExit(f"Trial has no usable {mode} {cond} answers. Inspect before scaling.")


def serve(label, trial):
    model = next(m for m in json.loads((ROOT / "models.json").read_text()) if m["label"] == label)
    weights = Path.home() / ".lmstudio/models" / model["repo"]
    index = json.loads((weights / "model.safetensors.index.json").read_text())["weight_map"]
    if not all((weights / shard).is_file() for shard in set(index.values())):
        raise SystemExit(f"Incomplete weights for {label}")
    template = hashlib.sha256((weights / "chat_template.jinja").read_bytes()).hexdigest()
    print(time.strftime("%F %T"), label, "waiting for 30s quiet GPU and normal memory", flush=True)
    wait_for_gpu(ceiling=35, quiet_samples=7, wait_limit=None)
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 8091)) == 0:
            raise SystemExit("Local port 8091 already occupied")
    with tempfile.TemporaryDirectory(prefix="irab-hub-") as cache, (RAW / "mlx.log").open("a") as log:
        server = subprocess.Popen([str(MLX_SERVER), "--model", str(weights), "--host", "127.0.0.1", "--port", "8091",
                                   "--decode-concurrency", "1", "--prompt-concurrency", "1",
                                   "--prompt-cache-size", "1", "--prompt-cache-bytes", "512MB"],
                                  stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                                  env=dict(os.environ, HF_HUB_CACHE=cache, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"))
        try:
            await_server(server)
            batch(label, server, template, trial)
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=30)
            print(time.strftime("%F %T"), label, "server stopped", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--wait-for-slot", action="store_true", help="queue behind another local probe")
    parser.add_argument("model", nargs="?", choices=["both", "gemma", "qwen"], default="both")
    args = parser.parse_args()
    os.chdir(ROOT)
    RAW.mkdir(parents=True, exist_ok=True)
    if design.build_items()[0] != design.load_items():
        raise SystemExit("Stale wrong i'rab items")
    run.TIMEOUT = 2400
    with (RAW.parent / ".local.lock").open("a") as lock:
        if args.wait_for_slot:
            print(time.strftime("%F %T"), args.model, "waiting for exclusive local probe slot", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX if args.wait_for_slot else fcntl.LOCK_EX | fcntl.LOCK_NB)
        for label in {"both": [GEMMA, QWEN], "gemma": [GEMMA], "qwen": [QWEN]}[args.model]:
            serve(label, args.trial)
            if not args.trial:
                subprocess.run([sys.executable, "-B", "score_followup.py", label], check=True)
    print("Finished.", flush=True)


if __name__ == "__main__":
    main()
