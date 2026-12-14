#!/bin/bash
# Serve one Jais-3 MLX model outside LM Studio, the way IFM's model card runs it.
#
# Why: Jais-3 ships its own architecture code (k2_horizon.py), and mlx-lm has no built-in k2_horizon yet
# (ml-explore/mlx-lm#1876), so it must be loaded with --trust-remote-code. LM Studio's MLX engine always
# loads with that switched off and only runs model code it bundles itself, so it can't load Jais-3.
#
#   ./jais_server.sh setup     one-time: make ~/.venvs/mlx-lm and install mlx-lm
#   ./jais_server.sh 7B        serve IFM/Jais-3-7B-MLX-8bit (0.9B, 3.7B, 7B, 32B, or any model folder)
#
# reasoning_effort is fixed when the server starts: "low" by default (an empty think block: thinking off), or
# whatever REASONING_EFFORT says (the queue starts a second server at "high" for the thinking-on runs).
# Requests use model "default_model".
# It listens on 127.0.0.1 only. With --trust-remote-code a request can name a model to load, so never
# expose this port beyond the Mac.
set -euo pipefail
VENV="${VENV:-$HOME/.venvs/mlx-lm}"
PORT="${PORT:-8080}"

if [ ! -x "$VENV/bin/mlx_lm.server" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install --quiet --upgrade pip
  "$VENV/bin/pip" install --quiet "mlx-lm>=0.32"
fi
[ "${1:-}" = "setup" ] && { "$VENV/bin/python" -c "import mlx_lm; print('mlx-lm', mlx_lm.__version__)"; exit 0; }

case "${1:?usage: ./jais_server.sh setup | 0.9B | 3.7B | 7B | 32B | /path/to/model}" in
  /*) MODEL="$1" ;;
  *)  MODEL="$HOME/.lmstudio/models/IFM/Jais-3-$1-MLX-8bit" ;;
esac
[ -d "$MODEL" ] || { echo "no model folder: $MODEL" >&2; exit 1; }

EFFORT="${REASONING_EFFORT:-low}"
exec "$VENV/bin/mlx_lm.server" --model "$MODEL" --trust-remote-code \
  --chat-template-args "{\"reasoning_effort\": \"$EFFORT\"}" --host 127.0.0.1 --port "$PORT"
