# Free-text i'rab probe

Does a model miss the i'rab because it doesn't know the rule, or because the closed list trips it up?

The main i'rab prompt (`IRAB_PROMPT` in `run.py`) makes the model pick the موقع, the حالة and the علامة from
fixed lists. A model can know the rule and still slip on the form: in «سافر أحمد إلى مكة» it writes مكةَ, then
picks الكسرة as the علامة. In this probe the model writes the i'rab out the way it is taught, for example
«اسم مجرور بإلى وعلامة جره الفتحة نيابة عن الكسرة لأنه ممنوع من الصرف». The حالة and علامة are read out of
that text and compared with the closed-list answers on the same words.

- **Free text much better than the closed list:** part of the gap is the form.
- **No change:** removing the list did not resolve the gap under this prompt. Inspect omissions and extraction
  errors before drawing conclusions about what the model knows.

```mermaid
flowchart LR
  S[same sentence and target words] --> C[closed list: run.py IRAB_PROMPT]
  S --> F[free text: probe_freetext.py]
  F --> R[rule reader]
  F --> X[Sonnet extractor, never sees the gold]
  R --> G[compare with gold in code]
  X --> G
  C --> P[score.py]
  G --> O[free-text i'rab right]
  P --> K[closed-list i'rab right]
```

## The prompt (`free-v1`, hash `a39cdf39`)

Same system prompt, sentence and numbered target list as `IRAB_PROMPT`. Only the instruction differs, and it
gives no label lists:

```
أعرِب الكلمات المحددة في الجملة التالية إعرابًا تامًّا كما يُكتب في كتب الإعراب: اذكر لكل كلمة موقعها الإعرابي، وحالتها الإعرابية، وعلامة إعرابها، بعبارة كاملة.
اكتفِ بوجهٍ إعرابيٍّ واحد لكل كلمة، ولا تذكر أوجهًا أخرى (لا تكتب «ويجوز»).
أجب بصيغة JSON فقط وبترتيب الكلمات نفسه: {"irab_free": [{"word": "...", "text": "..."}]}

الجملة: سافر أحمد إلى مكة مع إبراهيم
الكلمات المطلوب إعرابها: 1) أحمد  2) مكة  3) إبراهيم
```

System prompt (from `run.py`): «أنت خبير في النحو والصرف العربي. أجب دائمًا بصيغة JSON فقط دون أي شرح.»

## Files

| File | What it does |
| --- | --- |
| `probe_freetext.py` | Runner. Same command-line feel as `run.py`; imports its credentials, requests and thinking settings and changes nothing in it. Resumes. |
| `score_freetext.py` | Two readers, scoring, the closed-list comparison, `review.csv`, the chart. |
| `test_probe_freetext.py` | Offline test against stand-in APIs (no key, no network, no cost). |
| `runs/probes/freetext/<label>/<split>.<off\|on>.r1.jsonl` | Raw answers, one row per sentence. |
| `runs/probes/freetext/_extractor/...` | Raw Sonnet extractor calls. |
| `results/freetext/` | `freetext_vs_closed.csv`, `targets.csv`, `review.csv`, `by_construction.csv`, `summary.json`, `freetext_vs_closed.png`, `closed/*.json` |

## Run it

```bash
python3 test_probe_freetext.py      # offline check first: must print "all ... checks passed"

python3 probe_freetext.py --provider anthropic --model claude-haiku-5-5 --thinking off --data pilot.jsonl --ids s09,s13,s30
python3 score_freetext.py --extract  # rule reader + Sonnet extractor, then every output in results/freetext/
```

Then, for each model (`claude-haiku-5-5`, `claude-sonnet-5-5`), thinking mode (`off`, `on`) and split
(`pilot.jsonl`, `classical.jsonl`, later `quran_v1.jsonl`), drop `--ids`. A rerun skips sentences already
answered, so the smoke-test rows are reused. `--workers 4` keeps four sentences in flight.

**Spend cap.** Every Claude row logs its token usage. Before each call, the probe and the grader add up the
dollars logged anywhere under `runs/probes/freetext/` (answers and extractor calls together) and stop once
`--budget-usd` (default 4) is reached; rows so far are kept and the exit code is 4. Prices per million tokens
in / out: Haiku 5.5 $0.10 / $0.50, Sonnet 5.5 $2 / $10. Thinking-block signatures are not stored.

**Thinking.** As in `run.py`: off = the least thinking each model allows (Haiku: disabled; Sonnet:
`between_tools`), on = adaptive thinking at high effort.

**Local models (later).** `--provider openai` follows `run.py`'s rules: temperature 0, seed 0,
`reasoning_effort` none off and high on, `--no-schema` for the plain prompt, 24× token room with thinking on,
cut-off calls settled and not asked again (`--retry-cut-off` asks again). Use the same per-model flags the
queue uses in `models.json` (`--reasoning-effort`, `--allow-reasoning`, `--no-schema`, and for Jais
`--base-url http://127.0.0.1:8080/v1 --model default_model`). Nothing local was run for this probe yet.

## How the free text is graded

Two independent readers map each text onto the closed lists of `run.py`:

**Rule reader** (free, deterministic). It reads the first analysis of the word itself.

- A leading clause about an attached particle («الواو حرف عطف…») and trailing clauses about an attached
  pronoun («والواو ضمير متصل…») are set aside.
- The حالة is the first مرفوع / منصوب / مجرور (also مخفوض) / مجزوم / مبني, or the one in «وعلامة رفعه / نصبه
  / جره / جزمه». «مجرور لفظًا مرفوع محلًا» gives مجرور. A text that contradicts itself («مجرور وعلامة نصبه») is
  unclear.
- The علامة is the one named after «وعلامة رفعه…» (or «مرفوع بالضمة…»). In «X نيابة عن Y» (also عوضًا عن،
  بدلًا من) it is X. «المقدرة» or «منع من ظهورها» make it مقدرة. ثبوت النون، حذف النون، حذف حرف العلة (or
  «حذف الألف/الياء/الواو») and الألف / الواو / الياء are read as such. A مبني word gets حالة مبني and no علامة.
- A second analysis («ويجوز…», «أو …») is not graded; the first analysis is, and the target goes to review.

**Sonnet extractor** (`--extract`). Claude Sonnet 5.5, thinking off, structured output. It sees only the
analysis text: never the sentence, the word or the gold. It returns {role, case, sign} from the closed lists,
or «غير واضح».

It reads every Claude answer. For local models (decided Dec 17, to stay within the $4 cap) it reads the
answers the rule reader cannot fully read (an unclear field, a contradiction or a second analysis) plus a fixed
20% sample of the rest (`--local-sample 0.2`). Those runs report the readers' agreement on the sample, but no
Sonnet-based share. If a model's sample shows many disagreements, `--local-sample 1` reads the rest of it.

**Scoring.**

- **Headline:** i'rab right = حالة and علامة both right (`score.py`'s `irab_ok`), as a share of **all**
  targets asked. A target with no answer counts as not right.
- **Coverage checks:** `matched_words` requires that both responses identify the same requested word.
  `readable_pairs` additionally requires an identifiable case and sign on each side. Compare the corresponding
  free and closed counts on those same subsets. Report coverage alongside scores, since the model may
  omit the sign on difficult words. The reader can also miss a valid phrasing.
- **Same targets, both ways:** the closed-list run of the same model, split and thinking mode is scored
  with `score.py`, imported, on the same targets. `score.py --json` is run too, and its count must match.
- **Also reported:** role right; agreement between the two readers; the pairs where only one way is right,
  with an exact McNemar test; 95% Wilson intervals.
- **Breakdowns:** per construction (`tag`) and per inflection class (`morph`).
- **`review.csv`:** every disagreement between the readers, every «غير واضح» or unclear field and every
  second analysis, to check by hand.

## Results

The first local run uses Qwen 3.5 4B on MSA and classical prose with rule-based scoring only.
Use `python3 -B run_local_probes.py` on the shared Mac to resume both local probes without paid calls.

## Caveats

- **Not only the labels changed.** The free-text prompt also asks for full sentences and one analysis per
  word, and writing the i'rab out gives the model room to reason in words before naming the علامة. Part of
  any gain may be that, not the closed list as such.
- **Two readers, not ground truth.** They are independent but can share a blind spot; `review.csv` is the
  check.
- **One run per setting.** Claude takes no temperature, so a rerun can differ.
- **Small splits.** About ±7 points of interval at MSA and classical sizes.
