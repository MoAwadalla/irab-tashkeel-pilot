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

## Unattended local run: download, run, delete (`--fetch`)

```
python3 run_queue.py --server local --fetch --not-before 03:00
```

Runs every local model marked `"ok"` without anyone watching. `python3 test_local_queue.py` checks all of this
offline against a stand-in LM Studio.

- **Start.** Nothing happens before `--not-before`. After that the queue waits until LM Studio's server log
  (`~/.lmstudio/server-logs`) has not been written for `--idle-minutes` (default 30), so a job that is still
  sending requests is left alone. Still in use `--max-wait-hours` later (default 12): it gives up and starts
  nothing. It never unloads a model something else loaded; if one is still loaded it starts next to it and skips
  any model that would bring the loaded total above `--max-loaded-gb` (default 50).
- **Download.** A model that is not on disk is fetched through LM Studio
  (`POST /api/v1/models/download` with the entry's `"repo"`, and `"gguf_quant"` for a GGUF repo), one at a time,
  and never when it would leave less than `--min-free-gb` (default 40) of disk free. A GGUF that arrives in
  another quantization is not run.
- **Delete.** Each download is written to `runs/_downloads.json`. A model is deleted when all its runs are
  done, when it cannot be loaded, or when the queue finishes, and only if it is in that file: a model that was
  on disk before is never deleted. `--keep-models` deletes nothing. Stopping the queue (Ctrl-C) deletes nothing.
- **Order.** First pass, by `"order"`: every model's thinking-off runs. A model with `"one_visit": true` does
  its thinking-on runs in the same visit and is deleted straight after (the two largest, so they are never on
  disk at the same time as the kept ones). The others stay on disk for the second pass: thinking on, by
  `"order_on"`, each deleted when done.
- **Thinking on** (`"thinking": ["off", "on"]`; `"thinking_splits"` limits the splits). The model is loaded
  with a 65536 context. One sentence is tried first with each of: reasoning effort `high`, `medium`, `on`,
  `xhigh` with the JSON schema, then `high`, `medium` with a plain prompt (in LM Studio a JSON schema stops most
  models from reasoning at all). A setting passes when the model really reasons, answers at least one of the
  three prompts, and the rest either answer or run out of room; every row logs it (`reasoning_effort`,
  `no_schema`). If none passes, the thinking-on runs are left out for that model and its label goes to
  `runs/_thinking_skipped.json` (`--retry-thinking` forgets it). Token limits are 8× the thinking-off ones, or
  `"on_mult"` × when the entry sets it. A call that hits the limit while reasoning (`"cut_off": true`), or stops
  with no answer (`"no_answer": true`), is logged with an error: never scored, and not asked again (at
  temperature 0 it would end the same way; `run.py --retry-cut-off` asks again). An answer left at the end of
  the reasoning is used (`"answer_from_reasoning_tail": true`). Jais-3 gets a second `jais_server.sh` started
  with `REASONING_EFFORT=high`.
- **Plain-prompt control** (`"off-plain"` in `"thinking"`). Thinking off, but without the JSON schema, on the
  thinking-on splits. For LM Studio models whose thinking-on run needs the plain prompt, this separates the
  effect of thinking from the effect of dropping the schema. Files: `runs/<label>/<split>.off-plain.r1.jsonl`.
- **Restart.** Running the same command again continues: finished splits are skipped, a half-finished
  download is picked up, and what the queue had downloaded is still known from `runs/_downloads.json`.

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
