"""Run both probes on a small local model on a shared Mac.

python3 run_local_probes.py --smoke
python3 run_local_probes.py             # resumes smoke rows, then scores offline
No downloads, model lifecycle operations, hosted API, or paid extractor.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

import build_wrong_irab as design
import probe_freetext as free
import probe_wrong_irab as wrong

ROOT = Path(__file__).resolve().parent
SERVER = "http://127.0.0.1:1234"
SMOKE = {"pilot": {"s09", "s13", "s18"}, "classical": {"c20"}}
PYTHON = [sys.executable, "-B"]


def wait_for_gpu(*, ceiling=70, quiet_samples=1, wait_limit=1800):
    start = time.monotonic()
    consecutive = 0
    while True:
        if wrong.queue_running(ROOT / "runs/queue.log"):
            raise SystemExit("Main model queue active. Resume later.")
        pressure = int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]))
        gpu = subprocess.check_output(["ioreg", "-r", "-c", "IOAccelerator", "-d", "1"], text=True)
        readings = re.findall(r'"Device Utilization %"\s*=\s*(\d+)', gpu)
        if not readings and ceiling < 70:
            raise SystemExit("GPU utilization is unavailable. Gemma paused to leave room for Kitchen.")
        busy = max(map(int, readings), default=0)
        if pressure == 1 and busy < ceiling:
            consecutive += 1
            if consecutive >= quiet_samples:
                return
        else:
            consecutive = 0
            print(f"Waiting: memory pressure {pressure}, GPU {busy}%", flush=True)
        if wait_limit and time.monotonic() - start > wait_limit:
            raise SystemExit("Mac busy. Stopped with progress saved.")
        time.sleep(5)


def wait_for_slot(key, native=False):
    # Make the checks between calls, including between the three wrong-i'rab conditions.
    time.sleep(1)
    wait_for_gpu(ceiling=50 if native else 70, wait_limit=None if native else 1800)
    if native:
        return
    with urllib.request.urlopen(SERVER + "/api/v1/models", timeout=10) as resp:
        models = json.load(resp)["models"]
    loaded = [x["id"] for m in models if m["key"] == key for x in m.get("loaded_instances", [])]
    if key not in loaded:
        raise SystemExit(f"{key} is no longer loaded. Stopping without loading weights.")


def tasks(split, smoke):
    for line in Path(split + ".jsonl").read_text().splitlines():
        item = json.loads(line)
        if not smoke or item["id"] in SMOKE[split]:
            yield "freetext", item["id"], free.COND
    for item in design.load_items():
        if item["split"] == split and (not smoke or item["id"] in SMOKE[split]):
            for cond in wrong.CONDS:
                yield "wrong_irab", item["id"], cond


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--label", default="qwen3.5-4b")
    ap.add_argument("--gemma-mlx", action="store_true", help="use the dedicated localhost Gemma MLX server")
    ap.add_argument("--thinking", choices=("off", "on"), default="off")
    args = ap.parse_args()
    os.chdir(ROOT)
    out = Path("runs/probes")
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".local.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    model = next(m for m in json.loads(Path("models.json").read_text()) if m["label"] == args.label)
    if model.get("server", "lmstudio") != "lmstudio" or model.get("gb", 100) > 10:
        sys.exit("Shared Mac run requires a small LM Studio model (up to 10 GB).")
    if design.build_items()[0] != design.load_items():
        sys.exit("Wrong-i'rab items are stale.")
    native = args.gemma_mlx
    if (native and args.label != "gemma-4-e4b") or (args.thinking == "on" and not native):
        sys.exit("This runner supports verified thinking on through the dedicated Gemma server.")
    key = "default_model" if native else model["key"]
    endpoint = "http://127.0.0.1:8091/v1" if native else SERVER + "/v1"
    common = ["--provider", "openai", "--base-url", endpoint, "--api-key", "none",
              "--model", key, "--label", args.label, "--quant", model["quant"],
              "--workers", "1", "--thinking", args.thinking, "--budget-usd", "0"]
    if native:
        extra = {"chat_template_kwargs": {"enable_thinking": args.thinking == "on"}, "max_tokens": 4096}
        common += ["--no-schema", "--extra", json.dumps(extra)]
    jobs = [(split, *job) for split in SMOKE for job in tasks(split, args.smoke)]
    start = time.monotonic()
    count = 0
    for n, (split, probe, sid, cond) in enumerate(jobs, 1):
        path = out / probe / args.label / f"{split}.{args.thinking}.r1.jsonl"
        def success():
            for r in wrong.rows_of(path):
                if r["id"] != sid or r["cond"] != cond:
                    continue
                if (r["model_key"] != key or r.get("thinking") != args.thinking or bool(r.get("no_schema")) != native
                        or (probe == "freetext" and r.get("prompt_hash") != free.PROMPT_HASH)
                        or (probe == "wrong_irab" and (r.get("probe_hash") != design.PROBE_HASH
                                                      or r.get("items_hash") != design.items_hash(design.OUT)))):
                    sys.exit(f"Incompatible earlier output in {path}")
                answer_failure = r.get("error") in {"no_irab", "no_tashkeel", "max_tokens", "no_answer"}
                if not r.get("error") or (native and answer_failure):
                    return True
            return False
        if success():
            continue
        cmd = PYTHON + [f"probe_{probe}.py", *common, "--data", split + ".jsonl", "--ids", sid]
        if probe == "wrong_irab":
            cmd.extend(["--conditions", cond])
        wait_for_slot(model["key"], native=native)
        res = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
        if res.returncode or not success():
            print(res.stdout, flush=True)
            sys.exit(f"Stopped at {sid} {cond}. See {path}. Rerun to resume.")
        count += 1
        elapsed = time.monotonic() - start
        print(f"{time.strftime('%H:%M:%S')} {n}/{len(jobs)} {sid} {cond} elapsed {elapsed:.0f}s", flush=True)
    if native and args.smoke:
        for probe in ("freetext", "wrong_irab"):
            paths = (out / probe / args.label).glob(f"*.{args.thinking}.r1.jsonl")
            if not any(r.get("parsed") and not r.get("error") for path in paths for r in wrong.rows_of(path)):
                sys.exit(f"Gemma trial produced no usable answer for {probe}, thinking {args.thinking}.")
    subprocess.run(PYTHON + ["score_freetext.py", "--no-chart", "--budget-usd", "0"], check=True)
    subprocess.run(PYTHON + ["score_wrong_irab.py", "--no-chart"], check=True)
    print(f"Finished {len(jobs)} scheduled rows, {count} new. Scored offline.", flush=True)


if __name__ == "__main__":
    main()
