# I'rab + tashkeel consistency eval: pilot kit

Does a model's written case ending agree with its own i'rab of the same word?

| File | What it is |
| --- | --- |
| `build_dataset.py` | 40 fresh MSA sentences with gold tashkeel and gold i'rab for 121 target words. Run it to regenerate `pilot.jsonl`; it refuses silently-inconsistent gold (every gold sign is checked against the gold tashkeel). |
| `run.py` | Harness. Three prompt conditions against any OpenAI-compatible endpoint. Stdlib only. Logs every raw output to JSONL and resumes if interrupted. |
| `score.py` | Scorer. Word alignment, case-letter mark extraction, sign-to-mark mapping, both consistency checks, 2x2 against gold, DER/WER. |
| `arabic.py` | Diacritic handling shared by the three scripts. |
| `test_scorer.py` | Self-test: gold-as-model must score 100%, nine planted errors must each land in the right bucket. |
| `runs/` | Raw outputs, per-target CSVs and metrics from the pilot. |

## Run it on the Mac mini (LM Studio)

Start the LM Studio server, load a model, then:

```bash
python3 build_dataset.py pilot.jsonl
python3 test_scorer.py
python3 run.py --model google/gemma-4-31b --label gemma-4-31b --quant 8bit --data pilot.jsonl --out runs/gemma-4-31b/pilot.off.r1.jsonl --workers 4
python3 score.py --data pilot.jsonl --runs runs/gemma-4-31b/pilot.off.r1.jsonl --list --csv runs/gemma-4-31b/pilot.targets.csv
```

`--model` is the model key sent to the server; `--label`, `--quant`, `--thinking` and `--run` are logged on
every row, with the split name and the prompt version and hash. Use one `--out` file per model, split,
thinking setting and run, e.g. `runs/gemma-4-31b/quran_v1.off.r1.jsonl`. For a hosted API, point `--base-url`
at it and set `OPENAI_API_KEY`.

Thinking is the setting to watch. In LM Studio, `--thinking off` (the default) sends `reasoning_effort:
"none"`, which LM Studio honours. LM Studio ignores `chat_template_kwargs.enable_thinking` (the llama.cpp switch
the pilot used), and some models think by default (Gemma 4 31B and 26B-A4B, Qwen 3.8 27B at `xhigh`). If a model
still reasons with thinking off, `run.py` stops after the first call (exit code 3) instead of wasting a day.
`--thinking on` sends `reasoning_effort: "high"` and raises the token limits 8×.

Two LM Studio quirks handled in `run.py`:

- Qwen 3.5 and 3.6 MLX builds open a think block in their template, so the schema-forced answer arrives in
  `reasoning_content` with empty `content`. When that field holds only the JSON answer, it is used as the
  answer and flagged `answer_in_reasoning`.
- Jais 3 MLX builds need `trust_remote_code`, which LM Studio refuses. Use IFM's GGUF builds.

`--workers 4` keeps four sentences in flight, matching LM Studio's Max Concurrent Predictions. On Gemma 31B
this gave only a 1.2× speed-up (142 s → 119 s for 16 calls), with identical outputs.

The run queue is specified in `QUEUE.md`; per-model keys and settings live in `models.json`.

## Conditions

- `tashkeel`: fresh conversation, diacritize the sentence.
- `irab`: fresh conversation, role + case/mood + sign for each target word. Never sees the tashkeel answer.
- `explain_tashkeel`: the i'rab answer is placed back in the conversation, then the model diacritizes.

## The two consistency checks

Both apply only to targets whose case shows as a short vowel or sukun.

- **Sign-level**: the written mark equals the sign the i'rab names. Catches "wrote مكةَ, said the sign is kasra".
- **Case-level**: the written mark equals what the stated case would put on this kind of word (diptotes and
  sound feminine plurals handled). Catches "wrote a fatha, called the word marfuʿ".

Neither needs gold answers, only the word's inflection class. Gold is needed for "which side was right".

## Known limits of the pilot data

- Gold is one annotator's (Claude's) work and has not been reviewed by a grammarian.
- DER/WER depend on that annotator's vowelling conventions; treat them as indicative.
- Targets with an attached pronoun need `suffix_len` so the scorer reads the right letter.
- A jussive before alif wasl is written with a linking kasra; flag it `before_wasl` or it scores as a contradiction.

## Prompt version

v1 is the pilot's prompts with one change: the tashkeel format example reads `{"tashkeel": "..."}`
instead of `{"tashkeel": "الجملة مشكولة"}`, which ALLaM 7B copied as its answer on 3 of 6 sentences.

## Template overrides (LM Studio)

Two models need their prompt template replaced in LM Studio's model settings before they can run:

| Model | Problem | Fix file |
| --- | --- | --- |
| Fanar 2 27B | Its template has a `{% raw %}` block that LM Studio's llama.cpp rejects, so the model won't load | `fixes/fanar-2-template.jinja`: same output; `reasoning_effort: "none"` adds the empty think block |
| Jais-3 (all four GGUF sizes) | LM Studio passes no reasoning setting to Jais, so the template defaults to high effort and reasons at length | `fixes/jais-3-template.jinja`: default effort `low` (an empty think block, as the model card describes it) |

For a thinking-on run of Jais, paste the original template back (or change `default('low')` to `default('high')`).

## Splits in this kit

| File | Items | Gold | Rebuild |
| --- | --- | --- | --- |
| `pilot.jsonl` | 40 fresh MSA sentences, 121 targets | Full vowelling + i'rab (Claude, unreviewed) | `python3 build_dataset.py pilot.jsonl` |
| `quran.jsonl` | 15 verses, 45 targets (pilot round 2) | MASAQ v5 expert i'rab | `python3 build_quran.py data/MASAQ.csv quran.jsonl 15 0 1` |
| `quran_v1.jsonl` | 200 verses, 600 targets (v1) | MASAQ v5 expert i'rab, one role corrected (64:15 أجر is مبتدأ مؤخر) | `python3 build_quran.py data/MASAQ.csv quran_v1.jsonl 200 2026 3` |
| `classical.jsonl` | 39 sentences, 152 targets: `batch` "pilot" (c01–c16, al-I'tibar and Ibn Jubayr, 58 targets) and "batch1" (c17–c39, six more books, 94 targets) | Targets only (Claude, NEEDS REVIEW in the review Sheet) | `python3 build_classical.py classical.jsonl` |

`data/MASAQ.csv` (18 MB, CC BY) is not committed; download it from
https://data.mendeley.com/datasets/9yvrzxktmr (version 5) if you need to rebuild the Quran split.

This kit was rebuilt on Nov 26, 2026 from the original source files; the round-1 and round-2 raw run logs were
not recovered, so `runs/` starts empty.
