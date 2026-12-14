# Run queue spec (step 8)

`run_queue.py` implements this spec (not `queue.py`: that name would shadow Python's own `queue` module). It works through `models.json` with no one watching, for about a day, and is
safe to kill and restart at any point.

## What one queue run does

For each model in `models.json` whose `"status"` is `"ok"`, in file order: (entries with `"server": "mlx_lm"` go through the section below instead)

1. **Load it** through LM Studio's REST API:
   `POST http://localhost:1234/api/v1/models/load` with
   `{"model": <key>, "context_length": 8192, "parallel": 4}`. The response has `instance_id`.
   (`lms load <key> --context-length 8192 --parallel 4` does the same from the shell.)
2. **Run each split** in `"splits"`, one `run.py` process at a time:
   ```
   python3 run.py --model <key> --label <label> --quant <quant> --thinking off \
     [--reasoning-effort <reasoning_effort>] [--allow-reasoning] \
     --data <split>.jsonl --out runs/<label>/<split>.off.r1.jsonl \
     --conditions tashkeel,irab,explain --workers 4
   ```
   Pass `--reasoning-effort` only when the model's entry sets one, and `--allow-reasoning` only when
   `"allow_reasoning": true`.
3. **Unload it**: `POST /api/v1/models/unload` with `{"instance_id": <instance_id>}`, even if step 2 failed.

## Entries with `"server": "mlx_lm"` (Jais-3)

LM Studio can't load the Jais-3 MLX builds (they need their own `k2_horizon.py`, and LM Studio never runs a
model's own code), so these entries skip LM Studio entirely:

1. **Start the server** in the background: `./jais_server.sh <size>`, with `<size>` from the entry (`0.9B`,
   `3.7B`, `7B`, `32B`, or a model folder). Wait until `http://127.0.0.1:8080/v1/models` answers (first load
   of the 32B takes about a minute). Make sure no LM Studio model is loaded at the same time.
2. **Run each split** with the same `run.py` command, plus
   `--base-url http://127.0.0.1:8080/v1 --model default_model --reasoning-effort low --no-schema`.
   (mlx_lm.server has no JSON-schema mode, so Jais answers in plain JSON; `run.py` finds it after the
   `</ifm|think_faster>` tag and moves any text before the tag into `reasoning`, so the guard still works.)
3. **Stop the server** (kill the process), even if step 2 failed.

## Entries with `"server": "anthropic"` (Claude API)

No model loading. `python3 run_queue.py --server anthropic` runs only these and never touches LM Studio.

1. **Preflight**: for each model and thinking mode, one sentence (three calls) goes into the real out file. A
   setting that fails is logged (`preflight`, `FAILED`) and skipped; the others carry on. If the API refuses a
   model's thinking-off setting, the queue falls back to adaptive thinking at low effort and logs that.
2. **Run each split** for each mode in the entry's `"thinking"` list, into `runs/<label>/<split>.<mode>.r1.jsonl`:
   `run.py --provider anthropic --model <key> --thinking <mode> ...` with the entry's `"workers"`.
3. **Spend**: token usage is logged per row. After each split the log shows dollars so far for that model
   (from the entry's `"price"`). The runs stop, keeping their rows, once the total across all Claude
   run files passes `--budget-usd` (default 30); a running split is checked every 15 seconds.

The four Claude models run side by side, since they share no hardware. Local entries can list
`"thinking": ["off", "on"]` too; the queue then runs both modes for them.

## Rules

- **Resume, don't redo.** `run.py` already skips rows that are logged without an error, so rerunning the same
  command is safe. A split is done when its out file has one error-free row per condition per sentence
  (`tashkeel`, `irab`, `explain_tashkeel` = 3 × sentences). Skip done splits without loading the model.
- **Keep going after a failure.** A load error, a crash or a non-zero exit from `run.py` is logged and the
  queue moves to the next model. Never stop the whole queue for one model.
- **Exit code 3 = thinking guard.** The model produced reasoning with thinking off. Log it, skip that model,
  and don't retry it; it needs a settings fix.
- **Retry errors once.** After a split finishes, if its file still has error rows, run the same command once
  more (it retries only the missing rows).
- **Log** one line per event to `runs/queue.log`: time, model, split, event (`load`, `start`, `done`,
  `error`, `guard`, `unload`), seconds, rows written, error rows.
- **Only touch the models you load.** Don't unload everything at start.
- **Test it on the fastest model first**: run it with only Gemma 4 E4B (`"status": "ok"`, everything else
  `"skip"`), check `runs/queue.log` and the out files, kill it mid-split, start it again, and confirm it
  resumes without duplicating rows.

## Splits for the first queue (Saturday night)

| Split | File | Items | Calls per model |
| --- | --- | --- | --- |
| Quran | `quran_v1.jsonl` | 200 verses, 600 targets | 600 |
| MSA | `pilot.jsonl` | 40 sentences, 121 targets | 120 |

That is 720 calls per model. From the smoke test, Gemma 31B takes about 9 seconds a call, so about
1.5 hours with 4 workers. Small and mixture-of-experts models take minutes. Expect the 12 models to finish in
about 10 to 14 hours.

## Checking progress from SF

`tail runs/queue.log`, or ask Claude: through the server it can see which model is loaded.
