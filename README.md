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
python3 run.py --base-url http://localhost:1234/v1 --model gemma-4-31b --out runs/gemma-4-31b.jsonl
python3 score.py --runs runs/gemma-4-31b.jsonl --list --csv runs/gemma-4-31b.targets.csv
```

`--model` is the label written to the log and the model name sent to the server. For a hosted API, point
`--base-url` at it and set `OPENAI_API_KEY`.

Reasoning is the setting to watch. It is on by default for most current models and changes both cost and
results, so set it explicitly through `--extra` and record it:

| Model family | Reasoning off (as in the pilot) |
| --- | --- |
| Qwen 3.5 / Gemma 4 on llama.cpp | `--extra '{"chat_template_kwargs":{"enable_thinking":false}}'` |
| Jais 3 (cannot be switched off) | `--extra '{"chat_template_kwargs":{"reasoning_effort":"low"}}'` |

When reasoning is on, raise the token limit too, e.g. `--extra '{"max_tokens":4000}'`. LM Studio exposes
reasoning through its own per-model settings; check the raw log to confirm what you actually got.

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

## Splits in this kit

| File | Items | Gold | Rebuild |
| --- | --- | --- | --- |
| `pilot.jsonl` | 40 fresh MSA sentences, 121 targets | Full vowelling + i'rab (Claude, unreviewed) | `python3 build_dataset.py pilot.jsonl` |
| `quran.jsonl` | 15 verses, 45 targets | MASAQ v5 expert i'rab | `python3 build_quran.py data/MASAQ.csv quran.jsonl 15 0` |
| `classical.jsonl` | 16 sentences (al-I'tibar, Ibn Jubayr's Rihla), 58 targets | Targets only (Claude, NEEDS REVIEW) | `python3 build_classical.py classical.jsonl` |

`data/MASAQ.csv` (18 MB, CC BY) is not committed; download it from
https://data.mendeley.com/datasets/9yvrzxktmr (version 5) if you need to rebuild the Quran split.

This kit was rebuilt on Nov 26, 2026 from the original source files; the round-1 and round-2 raw run logs were
not recovered, so `runs/` starts empty.
