#!/bin/bash
# Smoke test for the Jais-3 MLX models through mlx_lm.server (see jais_server.sh): two MSA sentences per
# model, tashkeel and i'rab, thinking off. Results go to runs/_jais_<size>.jsonl, server logs to
# runs/_jais_server_<size>.log. Quit LM Studio's loaded models first so both don't share memory.
#
#   ./jais_check.sh                  all four sizes
#   SIZES="0.9B 7B" ./jais_check.sh  some of them
set -u
cd "$(dirname "$0")"
PORT="${PORT:-8080}"
./jais_server.sh setup || exit 1

for size in ${SIZES:-0.9B 3.7B 7B 32B}; do
  echo "== Jais-3-$size"
  PORT="$PORT" ./jais_server.sh "$size" > "runs/_jais_server_$size.log" 2>&1 &
  pid=$!
  up=0
  for _ in $(seq 1 300); do
    if curl -s -o /dev/null "http://127.0.0.1:$PORT/v1/models"; then up=1; break; fi
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  if [ "$up" = 1 ]; then
    python3 run.py --base-url "http://127.0.0.1:$PORT/v1" --model default_model --label "jais-3-$size" \
      --quant 8bit --thinking off --reasoning-effort low --no-schema \
      --data pilot.jsonl --ids s01,s35 --conditions tashkeel,irab --out "runs/_jais_$size.jsonl"
  else
    echo "server did not start; see runs/_jais_server_$size.log"
  fi
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
done
echo "done: runs/_jais_*.jsonl"
