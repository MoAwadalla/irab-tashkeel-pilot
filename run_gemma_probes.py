"""Wait for a quiet Mac, serve downloaded Gemma weights, and run both probes locally."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

import build_wrong_irab as design
from run_local_probes import ROOT, wait_for_gpu

LABEL = "gemma-4-e4b"
MLX_SERVER = Path.home() / ".venvs/mlx-lm/bin/mlx_lm.server"
CHAT = "http://127.0.0.1:8091"
RUNS = ROOT / "runs"


def await_download(job):
    endpoint = f"http://127.0.0.1:1234/api/v1/models/download/status/{job}"
    deadline = time.monotonic() + 2700
    while time.monotonic() < deadline:
        with urllib.request.urlopen(endpoint, timeout=15) as response:
            status = json.load(response)
        state = status.get("status")
        if state == "completed":
            return
        print(f"Gemma download {state}, {status.get('downloaded_bytes', 0) / 1e9:.2f} GB on disk", flush=True)
        time.sleep(20)
    sys.exit("Gemma download did not finish in 45 minutes.")


def await_server(server):
    for _ in range(120):
        if server.poll() is not None:
            break
        try:
            with urllib.request.urlopen(CHAT + "/v1/models", timeout=3) as response:
                if json.load(response).get("data"):
                    return
        except (OSError, ValueError):
            pass
        time.sleep(2)
    sys.exit("Gemma MLX server did not start. See runs/_gemma_mlx.log.")


def thinking_verified():
    # A reasoning trace and a valid answer are required in each probe's smoke sample.
    for probe in ("freetext", "wrong_irab"):
        paths = (RUNS / "probes" / probe / LABEL).glob("*.on.r1.jsonl")
        rows = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
        if not any(r.get("parsed") and not r.get("error") and r.get("reasoning", "").strip()
                   and not r.get("answer_in_reasoning") for r in rows if r.get("reasoning")):
            return False
    return True


def run_mode(mode, smoke=False):
    command = [sys.executable, "-B", str(ROOT / "run_local_probes.py"), "--label", LABEL,
               "--gemma-mlx", "--thinking", mode]
    if smoke:
        command.append("--smoke")
    print(f"Gemma thinking {mode}, {'trial' if smoke else 'full batch'}", flush=True)
    return subprocess.run(command, cwd=ROOT).returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-job")
    args = parser.parse_args()
    if args.download_job:
        await_download(args.download_job)
    model = next(m for m in json.loads((ROOT / "models.json").read_text()) if m["label"] == LABEL)
    weights = Path.home() / ".lmstudio/models" / model["repo"]
    index = json.loads((weights / "model.safetensors.index.json").read_text())["weight_map"]
    if not all((weights / shard).is_file() for shard in set(index.values())):
        sys.exit("Gemma weights are incomplete.")
    if not MLX_SERVER.is_file():
        sys.exit("The installed MLX server is unavailable.")
    if design.build_items()[0] != design.load_items():
        sys.exit("Wrong-i'rab items are stale.")
    print("Waiting for 30 seconds of low GPU utilization and normal memory pressure before loading Gemma.", flush=True)
    wait_for_gpu(ceiling=35, quiet_samples=7, wait_limit=None)
    # The models endpoint scans the Hub cache even when all weights are local.
    with tempfile.TemporaryDirectory(prefix="gemma-hub-") as cache, (RUNS / "_gemma_mlx.log").open("a") as server_log:
        server = subprocess.Popen([str(MLX_SERVER), "--model", str(weights), "--host", "127.0.0.1", "--port", "8091",
                                   "--decode-concurrency", "1", "--prompt-concurrency", "1",
                                   "--prompt-cache-size", "1", "--prompt-cache-bytes", "512MB"],
                                  stdout=server_log, stderr=subprocess.STDOUT, cwd=ROOT,
                                  env=dict(os.environ, HF_HUB_CACHE=cache, HF_HUB_OFFLINE="1"))
        try:
            await_server(server)
            if not run_mode("off", smoke=True):
                sys.exit("Gemma thinking-off trial failed.")
            on_ready = run_mode("on", smoke=True) and thinking_verified()
            if not on_ready:
                print("Thinking-on trial did not verify usable reasoning in both probes.", flush=True)
            if not run_mode("off"):
                sys.exit("Gemma thinking-off batch stopped before completion.")
            if not on_ready or not run_mode("on"):
                sys.exit("Gemma thinking-on batch requires follow-up. See trial rows and server log.")
            print("Both Gemma modes finished. See results/freetext and results/wrong_irab.", flush=True)
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=15)


if __name__ == "__main__":
    main()
