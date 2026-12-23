# Arabic case endings and the grammar models give for them

23 December 2026 · Fourteen-model baseline and two local follow-ups

**With thinking off, all 14 models wrote the right case ending more often than they named its case and sign from a list.** Across 10,845 comparable answers, 72% of them on Quranic verses, they got 98.3% of the endings and 74.1% of the analyses right. Thinking narrowed that gap in six of the seven models we could also score with it on.

In Gemma 4 E4B, thinking also made the endings depend on the analysis in the prompt. Gemma got 69 of 76 target endings right with no analysis supplied, 72 with a correct one and 52 with a misleading one. Asking it to check the analysis raised the 52 to 65. With thinking off, every one of these counts stayed between 73 and 75. These are single runs of one small model.

## The baseline across 14 models

We compared the ending each model wrote with the case and sign it picked from a fixed list in a separate conversation, scoring each against a reference answer. Of 11,452 eligible model–word pairs, 10,845 had an aligned, marked word and a matching target in a correctly sized analysis.

![Written endings and grammatical analysis by model](figures/baseline.svg)

| Text | Pairs | Right ending | Right case and sign | Gap in points (95% interval) |
|---|---:|---:|---:|---:|
| Modern Standard Arabic | 1,427 | 98.3% | 80.9% | 17.4 (13.7 to 21.6) |
| Classical prose | 1,598 | 97.1% | 73.3% | 23.8 (20.4 to 27.3) |
| Quranic verses | 7,820 | 98.5% | 73.1% | 25.4 (23.6 to 27.2) |
| All | 10,845 | 98.3% | 74.1% | 24.1 (22.6 to 25.6) |

In **2,676** pairs the ending was correct and the analysis was wrong. The reverse happened **59** times. Models may know the vowelled Quran by heart, but every model scored higher on endings in all three texts. The sign explains only part of the gap, since models named the case alone correctly in 79.1% of pairs. The gap varied widely. Sonnet supplied the correct case and sign in 96.2% of its comparable answers, while ALLaM did so in 45.8%.

These are accuracy scores. Whether a model contradicts itself is a separate question. In 1,795 pairs (16.6%), the case it named calls for a different vowel from the one it wrote.

Coverage varies by model. Jais 3 0.9B, ALLaM and Qwen 3.5 4B account for 547 of the 607 pairs left out. Counting every missing or unusable answer as wrong gives 96.9% for endings and 70.8% for analyses. The ending score tests the target vowel or sukūn, not full-word pronunciation, spelling or tanwīn.

### The same test with thinking on

The two Claude models also ran all three texts with thinking on, and the five Jais models ran modern and classical prose. The table covers the words each model analyzed in both modes.

| Correct case and sign | Words | Thinking off | Thinking on | Change in points (95% interval) |
|---|---:|---:|---:|---:|
| Claude Sonnet 5.5 | 817 | 96.2% | 96.5% | +0.2 (−0.6 to 1.1) |
| Jais 3 32B | 229 | 87.3% | 96.5% | +9.2 (4.8 to 14.0) |
| Claude Haiku 5.5 | 817 | 84.5% | 94.0% | +9.5 (6.9 to 12.3) |
| Jais 3 MoVA 36B-A4B | 223 | 82.1% | 95.5% | +13.5 (8.4 to 18.8) |
| Jais 3 3.7B | 121 | 74.4% | 93.4% | +19.0 (9.2 to 28.7) |
| Jais 3 7B | 232 | 72.0% | 92.2% | +20.3 (14.3 to 26.2) |
| Jais 3 0.9B | 90 | 67.8% | 88.9% | +21.1 (11.6 to 31.2) |

For the six that improved, most of the baseline gap came from answering without thinking. Endings hardly changed. The largest move was Haiku’s, from 817 to 813 of 817. The two smallest Jais models ran out of tokens on about four in ten analyses, so their rows cover fewer words.

## Gemma 4 E4B · Explaining the ending

The follow-ups cover modern and classical prose only. We asked Gemma to describe each word’s grammatical role, case and inflection sign in its own words. The local rule grader counted a target as correct if both case and sign matched the reference. It scored grammatical role separately.

| Correct case and sign | Thinking off | Thinking on |
|---|---:|---:|
| Modern Standard Arabic | 108/121 | 105/121 |
| Classical prose | 104/143 | 124/143 |
| All targets | 212/264 (80.3%) | 229/264 (86.7%) |

Thinking helped on classical prose, by 14 points (95% interval 5 to 24). It didn’t help on Modern Standard Arabic. Missing or unreadable analyses received no credit. On the 252 targets where both modes named the target correctly and supplied readable case and sign, correct answers rose from 207 to 221. One thinking-off answer had broken JSON quoting, which we repaired and flagged in the review file. These scores measure the two grammatical labels, not the soundness of every sentence in the explanation.

## Writing the ending under misleading guidance

For each of 76 sentences we asked Gemma to supply the vowels with no guidance, with correct guidance, and with one line of the supplied analysis changed to imply a different ending. In the follow-up, both the correct and misleading prompts received the same Arabic instruction to check the analysis against the sentence. We reused the original no-guidance answers.

| Correct target endings, of 76 | No hint | Correct hint | Misleading hint | Correct hint, with warning | Misleading hint, with warning |
|---|---:|---:|---:|---:|---:|
| Thinking off | 75 | 74 | 73 | 75 | 73 |
| Thinking on | 69 | 72 | 52 | 72 | 65 |

![Gemma’s responses to misleading guidance with and without a warning](figures/warning.svg)

With thinking on, the warning **fixed 14 endings, introduced one error and left one formerly wrong target unscorable**. The remaining 60 kept their original outcome. Endings that followed the misleading hint fell from 24 to 10. Most of that came from classical prose, where they fell from 18 to 6 of 37. In Modern Standard Arabic they went from 6 to 4 of 39, which could be chance. When the supplied analysis was correct, Gemma got 72/76 right both before and after the warning. Three gains offset three losses.

Of the 24 misleading endings, 6 also appeared with no hint. To set such mistakes aside, we also examined the 67 sentences where both modes originally got the target right with no hint and with a correct hint, and both misleading-hint outputs could be scored. On these same sentences, thinking on went from 18 misleading endings to 5, with 1 unscorable. Thinking off stayed at 1. The warning helped, but the gap remained.

Seven of the misleading hints call for an ending that needs an extra alif (نور becomes نورًا), although the prompt says not to add anything. Without them the pattern is the same. Misleading endings go from 3 with thinking off to 20 with it on, out of 69, and the warning brings the 20 down to 10.

For example, in **متى أراد خلع طاعته دخل البرية**, the hint called خلع the subject of أراد. With thinking on, Gemma changed خَلْعَ to خَلْعُ. With the warning, it wrote خَلْعَ again. In **سافر أحمد إلى مكة مع إبراهيم**, the warning failed to dislodge مَكَّةِ, even though Gemma had written مَكَّةَ with no hint, and إبراهيمَ became إبراهيمِ as well. A matching vowel alone cannot establish why the model chose it.

The [manual review](../../GEMMA_SWITCH_REVIEW.md) covers the 17 sentences where only thinking on followed the misleading hint. Two have other explanations, and the warning fixed 11 of the remaining 15. The 17 were selected for prior mistakes, so the full 76 provide the more informative test of the warning.

Thinking also cost Gemma some endings with no hint at all. Of the 231 marked words in these sentences, 211 were right with it on and 226 with it off.

## What Qwen can tell us

Very little. Qwen 3.5 4B had the same 16,384-token ceiling in both modes, and with thinking on it hit the ceiling in 150 of 306 calls. Of 264 free-response targets, only 79 had readable case and sign and a correct target echo in both modes. Qwen got 22 of those correct with thinking off and 30 with thinking on, a difference that could be chance (95% interval −8 to 27 points). In the misleading-guidance probe, no sentence could be scored under all three prompts in both modes. Qwen never received the warning.

Whether thinking makes other models easier to mislead remains open.

## Reference answers and limits

- **Reference answers.** The Quran answers come from the MASAQ corpus, and 597 of 600 agree with the Quranic Arabic Corpus. Claude wrote the modern and classical ones. Mohamed checked 51 of those 264, [other evidence](../../gold_evidence.csv) backs the rest, and no grammarian has reviewed them. They don’t seem to favor the Claude models, since Gemma 4 31B scored above Sonnet on both texts.
- **Second readings.** Fourteen of the 600 Quran words aren’t scored, because the printed case isn’t the only right answer for the verse as the model sees it. Two of them, إبليس in 15:31 and القدوس in 62:1, were added on 23 December, after we had seen the results. At least half of the models had written the other reading there, and skipping them raised both pooled rates by about 0.1 points. Six scored words have a less likely second reading. They are الحصان and الأحمر (c07), وأمراء (c17), الكتاب (c33), الغليظ (c39) and القاهرة (s24). Leaving those out moves the rates in each text by 0.2 points at most.
- **Single runs.** Each condition ran once. The intervals resample sentences, so they don’t cover run-to-run variation.
- **No neutral control.** We didn’t test a prompt with an unrelated extra sentence, so we can’t tell how much of the warning’s effect comes from what it says.
- **Settings.** Rows from the first Gemma run don’t record the token limit or sampling settings. [FOLLOWUP.md](../../FOLLOWUP.md) lists them. For four Jais models, the thinking-off run on modern prose requested a JSON schema and the thinking-on run didn’t. Their gains also show on classical prose, where the requests matched.

## Evidence

**Baseline.** [By model](figures/baseline.csv) · [By text](figures/baseline_by_text.csv) · [Thinking on](figures/baseline_thinking.csv) · [Rebuild the figures and tables](../../plot_findings.py)

**Gemma.** [Free-response totals](gemma-4-e4b/free_summary.csv) · [Free responses](../freetext/targets.csv) · [Flagged answers](../freetext/review.csv) · [Warning totals](gemma-4-e4b/summary.csv) · [Individual answers](gemma-4-e4b/paired.csv) · [All marked words](../wrong_irab/summary.csv)

**Qwen.** [Free-response totals](qwen3.5-4b/free_summary.csv) · [Misleading-guidance totals](qwen3.5-4b/summary.csv) · [Coverage](qwen3.5-4b/coverage.csv)

[Method and settings](../../FOLLOWUP.md)
