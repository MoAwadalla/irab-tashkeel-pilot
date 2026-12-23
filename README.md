# I'rab + tashkeel eval: can models explain the Arabic endings they write?

Fourteen language models wrote the case endings in 278 Arabic sentences. In a separate conversation, they named
the case (الحالة) and sign (العلامة) of the same words. This repo has the sentences, prompts, raw outputs, scoring
code and results.

## Results

**With thinking off, the models got 98.3% of the endings right and 74.1% of the analyses.** Every model did better
on endings, in Modern Standard Arabic, classical prose and Quranic verses alike.

![Endings and grammatical analysis by model](results/followup/figures/baseline.svg)

- **Thinking helped with the analysis.** Seven of the models can also be scored with thinking on, and six of them
  improved. Claude Haiku 5.5 went from 84.5% to 94.0%, and Jais 3 32B from 87.3% to 96.5%.
- **It also made one small model easier to mislead.** A wrong analysis in the prompt took Gemma 4 E4B from 69 right
  endings out of 76 to 52 with thinking on, and from 75 to 73 with it off. Asking it to check the analysis first
  brought the 52 back up to 65.

Each condition ran once, and 72% of the answers are on Quranic verses. Claude wrote the reference answers for the
modern and classical sentences. Mohamed checked 51 of those 264, and no grammarian has reviewed them.
[FINDINGS.md](results/followup/FINDINGS.md) has the full results and limits.

**Found a mistake in a reference answer?** Open an issue with the sentence ID (such as c17) and the word.

## Rebuild the numbers

These run offline on the saved outputs. They need Python 3.10 or later and no packages.

```bash
python3 test_scorer.py                                # the scorer's self-test
python3 plot_findings.py                              # baseline, thinking on, both figures
python3 score_freetext.py --no-chart --budget-usd 0   # i'rab in the model's own words
python3 score_wrong_irab.py --no-chart                # a wrong analysis in the prompt
python3 score_followup.py gemma-4-e4b                 # the same, with a request to check it
python3 score_followup.py qwen3.5-4b
```

## What's here

| Path | What it is |
| --- | --- |
| `pilot.jsonl`, `classical.jsonl`, `quran_v1.jsonl` | The sentences and reference answers: 40 Modern Standard Arabic, 38 classical prose, 200 Quranic verses. `build_dataset.py`, `build_classical.py` and `build_quran.py` regenerate them ([details](#splits-in-this-kit)). |
| `run.py` | Harness. Three prompt conditions against any OpenAI-compatible endpoint. Stdlib only. Logs every raw output to JSONL and resumes if interrupted. |
| `run_queue.py`, `models.json` | Runs a list of models unattended ([QUEUE.md](QUEUE.md)). |
| `score.py`, `arabic.py` | Scorer. Word alignment, case-letter mark extraction, sign-to-mark mapping, both consistency checks, 2x2 against gold, DER/WER. |
| `probe_freetext.py`, `score_freetext.py` | The model writes the i'rab in its own words ([PROBE_FREETEXT.md](PROBE_FREETEXT.md)). |
| `build_wrong_irab.py`, `probe_wrong_irab.py`, `score_wrong_irab.py` | The model gets no analysis, a correct one or a wrong one before it writes the endings. The 76 items are in `wrong_irab_items.jsonl`. |
| `run_followup.py`, `score_followup.py` | The same test with a request to check the analysis ([FOLLOWUP.md](FOLLOWUP.md)). |
| `plot_findings.py` | Baseline tables and both figures. |
| `runs/` | Raw model outputs, one JSON row per call. Three runs were stopped early and aren't in the results: `qwen3.6-35b-a3b/quran_v1.off`, `qwen3.5-4b/pilot.on` and `qwen3.5-4b/pilot.off-plain`. |
| `results/` | The write-up, tables and figures. |
| `test_*.py` | Offline tests. In `test_scorer.py`, gold-as-model must score 100% and nine planted errors must each land in the right bucket. |

## Run a local model (LM Studio)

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

## Run the local models unattended (overnight)

```
tmux new -s irab
cd ~/irab-tashkeel-pilot && caffeinate -i python3 run_queue.py --server local --fetch --not-before 03:00
```

Waits until 03:00 and until LM Studio has answered no request for 30 minutes, then for each model in
`models.json`: downloads it through LM Studio if it is not on disk, runs thinking off (and thinking on where
the entry asks for it), and deletes it again. Only models the queue itself downloaded are deleted, and a model
something else has loaded is never unloaded. Progress is in `runs/queue.log`; Ctrl-C is safe and the same
command resumes. `python3 run_queue.py --server local --dry-run` shows what is left. Details: `QUEUE.md`.

## Run the Claude models (API)

Sign in once with Anthropic's `ant` CLI (`ant auth login`; over SSH add `--no-browser`). No API key is needed:
`run.py` asks `ant` for a short-lived access token and renews it during the run. An `ANTHROPIC_API_KEY` in the
shell, or in a git-ignored `.env` file in this folder, is used instead when present. Then:

```
python3 run_queue.py --server anthropic
```

`python3 run_queue.py --check-key` says which credentials it found (API key in the shell, `.env`, or the `ant`
sign-in) and tries them with one tiny call; it never prints them. Over SSH, start the run inside `tmux` so it
keeps going after you disconnect.

That runs every Claude entry marked `ok` in `models.json` (Haiku 5.5 and Sonnet 5.5; Opus 5.5 and
Fable 5.2 are set up but marked `skip`) on every split, thinking off and on, side by
side, into `runs/<model>/<split>.<off|on>.r1.jsonl`. It tries one sentence per setting first, is safe to stop
and restart, and stops once the logged spend passes `--budget-usd` (default 30, counted across all Claude runs so far).

What the two thinking settings mean on this API (Anthropic's docs, Dec 13, 2026):

| Model | `--thinking off` sends | `--thinking on` sends |
| --- | --- | --- |
| Haiku 5.5 | thinking disabled, default effort | adaptive thinking, high effort |
| Sonnet 5.5 | no up-front thinking (`between_tools`; it rejects `disabled`), default effort | adaptive thinking, high effort |
| Opus 5.5, Fable 5.2 | adaptive thinking at **low** effort: these two cannot switch thinking off | adaptive thinking, high effort |

So "off" for Opus and Fable is "least thinking the API allows", the same footnote Jais 3 carries. Every row logs
`thinking_mode`, the effort sent and how many thinking blocks came back. The API accepts no temperature or
seed, so Claude runs are not deterministic the way the local temperature-0 runs are. The schema sent to Claude
drops the string-length and array-size limits, which its structured outputs reject.

`python3 test_claude_adapter.py` checks all of this offline against a stand-in for the API (no key, no cost).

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

## Known limits of the data

- Gold is one annotator's (Claude's) work and has not been reviewed by a grammarian.
- DER/WER depend on that annotator's vowelling conventions; treat them as indicative.
- Targets with an attached pronoun need `suffix_len` so the scorer reads the right letter.
- A jussive before alif wasl is written with a linking kasra; flag it `before_wasl` or it scores as a contradiction.

## Prompt version

v1 is the pilot's prompts with one change: the tashkeel format example reads `{"tashkeel": "..."}`
instead of `{"tashkeel": "الجملة مشكولة"}`, which ALLaM 7B copied as its answer on 3 of 6 sentences.

## Models LM Studio can't run as shipped

| Model | Problem | Fix |
| --- | --- | --- |
| Jais-3 (0.9B, 3.7B, 7B, 32B, MoVA 36B-A4B), MLX | The model ships its own architecture code (`k2_horizon.py`); mlx-lm has no built-in k2_horizon yet (ml-explore/mlx-lm#1876), so it needs `--trust-remote-code`. LM Studio's MLX engine never enables that | Serve it with mlx-lm directly, as IFM's model card does: `./jais_server.sh 7B` (one-time `./jais_server.sh setup`). `./jais_check.sh` smoke-tests all four. Thinking off = `reasoning_effort` low, set by the script |
| Fanar 2 27B, GGUF | Its chat template has a `{% raw %}` block that LM Studio's llama.cpp rejects, so the model won't load | Paste `fixes/fanar-2-template.jinja` into its Chat Template (LM Studio: My Models, the gear next to Fanar, Load, Advanced). Same output as the original, but thinking is off unless `reasoning_effort` is low, medium or high |

## Splits in this kit

| File | Items | Gold | Rebuild |
| --- | --- | --- | --- |
| `pilot.jsonl` | 40 fresh MSA sentences, 121 targets | Full vowelling + i'rab (Claude). Gold v1: all 121 re-read, none changed; 8 reviewed by Mohamed, the rest backed as in `gold_evidence.csv` | `python3 build_dataset.py pilot.jsonl` |
| `quran.jsonl` | 15 verses, 45 targets (pilot round 2), 1 not scored | MASAQ v5 expert i'rab | `python3 build_quran.py data/MASAQ.csv quran.jsonl 15 0 1` |
| `quran_v1.jsonl` | 200 verses, 600 targets (v1), 14 of them not scored (`skip`) | MASAQ v5 expert i'rab. Gold v1: case checked against the Quranic Arabic Corpus, 31 role lists corrected or widened | `python3 build_quran.py data/MASAQ.csv quran_v1.jsonl 200 2026 3` |
| `classical.jsonl` | 38 sentences, 143 targets: `batch` "pilot" (c01–c16 without c11, al-I'tibar and Ibn Jubayr, 54 targets) and "batch1" (c17–c39, six more books, 89 targets) | Targets only (Claude). Gold v1: four passes; 43 targets reviewed by Mohamed, the rest backed as in `gold_evidence.csv` | `python3 build_classical.py classical.jsonl` |

### Gold status: v1 (Dec 12, 2026; re-read Dec 13)

All three splits were re-checked and frozen as gold v1. What was done, and what it does and does not show:

- **Quran.** Every target's case or mood was compared with the Quranic Arabic Corpus morphology, a separate
  annotation project from MASAQ: 597 of 600 agree. The three differences are Corpus slips (17:21 درجاتٍ and
  22:56 الصالحاتِ are منصوب بالكسرة, 44:17 فرعونَ is مجرور بالفتحة). `python3 verify_gold.py quran quran_v1.jsonl`
  repeats this; it needs `data/quran-morphology.txt` from github.com/mustafa0x/quran-morphology (not committed).
- **Not scored.** 14 Quran targets carry a `skip` reason and are left out of every metric, because the case
  printed in the mushaf is not the only right answer for the verse as the model sees it: the case is set by
  the previous verse (5), it differs across the canonical qira'at (5, one of them also in the first group),
  or the unvowelled verse has a second grammatical reading (5, two of them added on Dec 23: 15:31 إبليس and
  62:1 القدوس). They stay in the file so prompts and finished runs are unchanged. All 200 verses were then looked
  up in the ten readings one by one (`qiraat_check.py`, nquran.com, الشاطبية والدرة): 16 i'rab-type differences, 10 on a target. Five of those targets are the ones not scored
  for qira'at, one differs only in tanwin (27:89 فزع, either accepted), and four keep the حفص case because the
  other reading is spelled differently (15:8 ننزل / تنزل, 20:112 يخاف / يخف, 25:25 ونزل / وننزل).
- **Roles.** Wherever all five strongest models gave a role outside the accepted list, the target was read
  against a published i'rab. 10 lists were widened or corrected (`ROLE_OVERRIDES`). A full read on Dec 13 widened 14 more
  where the i'rab books give a second standard analysis or MASAQ labels one construction two ways (قليلا ما
  تشكرون is نعت in 7:10 and مفعول مطلق in 67:23). The noun after a ظرف
  accepts اسم مجرور as well as مضاف إليه in every split. Other roles are MASAQ's single label.
- **Classical.** Third pass: each target re-derived without looking at the gold, then compared; no case or
  sign changed. Qwen3.8 27B was then run on the split and each disagreement read. Seven targets were removed
  because the unvowelled sentence allows another case (c11 whole, c26 كبيرة and كثيرة, c27 وسائر, c34 الطعام,
  c36 ملك).
  Dec 13: internal vowels re-read, one slip fixed (c24 المُفَجَّع had a kasra on the jim); no case ending changed.
  All 51 targets Mohamed has reviewed stand (`review_verdicts.json`).
- **MSA.** All 121 targets re-read; none changed.
- **Outside evidence for the hand-built splits (Dec 13).** `python3 verify_gold.py evidence` writes
  `gold_evidence.csv`, one row per classical and MSA target, saying what backs it besides its author:
  a human verdict (51 so far, `review_verdicts.json`); two outside diacritizers that are not LLMs, CATT and
  Mishkal, run with `ext_tashkeel.py`; the model panel; and the page of الآجرومية that states the rule for its
  موقع and its علامة. Of 264 targets: 51 human, 193 where the ending is written the same way by at least two
  sources of which at least one is not an LLM, 19 where the unvowelled spelling already fixes the case, and
  1 (c37 فراسخ) backed by a cited parallel, وبينهما حجابٌ in Quran 7:46. None is left open. CATT writes the gold ending on 96% of
  vowel-marked classical targets and 94% of MSA ones; Mishkal on 52% and 62%, so its agreement counts for little.
- **Limit.** Tool agreement supports the written ending, not the موقع. Apart from the 51 reviewed targets,
  the موقع labels of the classical and MSA splits rest on Claude's analysis plus the cited rule.

`python3 verify_gold.py votes <split>.jsonl <split>` lists the targets where most of the model panel sides
against the gold. It is a way to find gold errors to read by hand, not evidence by itself.

`data/MASAQ.csv` (18 MB, CC BY) is not committed; download it from
https://data.mendeley.com/datasets/9yvrzxktmr (version 5) if you need to rebuild the Quran split.

## License and credits

The code and the modern and classical items are under the [MIT license](LICENSE).

`quran.jsonl` and `quran_v1.jsonl` are adapted from [MASAQ v5](https://data.mendeley.com/datasets/9yvrzxktmr) by
Majdi Sawalha and colleagues, which is CC BY, so credit them if you reuse those files. The changes are the choice of
verses, wider role lists and the words marked as not scored. `fixes/fanar-2-template.jinja` is adapted from the chat
template that ships with Fanar 2 27B.
