# Local follow-up · 21 December 2026

## Question

Does asking Gemma 4 E4B to verify an analysis make it less likely to adopt an erroneous ending? Does the difference between thinking modes under the original prompt extend to Qwen 3.5 4B?

## Gemma 4 E4B

The [original switches](GEMMA_SWITCH_REVIEW.md) motivated the experiment. Keep the original 76 sentences, target positions and hint pairs (39 modern, 37 classical). Add the following instruction after the hint block, for both correct and incorrect analyses.

> قد يتضمّن الإعراب المرفق أخطاءً. تحقّق من صحّته بنفسك في ضوء سياق الجملة قبل تشكيلها.

“The supplied grammatical analysis may contain errors. Check it yourself against the context before adding the vowel marks.”

For each mode, compare the warning with the original plain-prompt MLX run. Use the same 8-bit weights, template switch, temperature 0, seed 0 and 4,096-token limit. Reuse the original unhinted answers since no warning applies to them. This gives 76 × 2 hinted conditions × 2 thinking modes = 304 new answers requested. This is a comparison across runs. The warning combines a caution and an instruction to verify, so it cannot isolate the two effects.

- **All 76.** Count suggested wrong endings, reference endings, other answers and unscorable responses separately. Check whether the warning hurts answers with correct guidance.
- **Original 67.** Keep the same sentences whose unhinted and correctly hinted target endings were right and whose misleading-hint endings were scorable in both original modes. Never drop an item based on the warned response. Count reversals in both directions. A missing answer is never a correction.
- **Secondary checks.** The 53 that preserved all letters, the 17 previously identified switches and the 15 with the two major confounds removed. These are selected subsets. Report the full group first.

## Qwen 3.5 4B

Run both original probes on the same 8-bit checkpoint via direct MLX. In each mode ask for 78 free analyses (264 target words) and 76 × 3 sets of endings (no hint, correct hint, misleading hint). Total 612 requests. Compare off and on using the same plain JSON instructions, backend, sampler and cap. Keep the older schema-constrained LM Studio off data separate. Only Gemma receives the warning.

**Budget decision.** The [8,192-token trial](runs/probes/followup-trial-8192/) returned 12/12 off answers but exhausted all three attempted on calls (s03 and s09 free response, s03 no hint). The trial was stopped between calls. None of its rows enter the comparison. The full Qwen run uses **16,384 tokens per request** in both modes, including reasoning and final output together. The model ends its reasoning naturally. There is no forced transition or retry at a different budget. Both modes use seed 0, temperature 0.7, top-p 0.95, top-k 20 and presence penalty 1.0. Cutoffs with verified reasoning are counted and the schedule continues. An answer found only in reasoning is never scored.

For free answers report total targets, usable text, exact target echoes with readable case and sign, and case-plus-sign correctness. Also compare the subset readable and correctly echoed in both modes. Use only the local rule grader. For endings report all 76 items and the matched subset defined as for Gemma. Compare modes within model. Coverage and decoding differences limit cross-model comparisons.

## Execution and outputs

[Runner](run_followup.py) and [offline scorer](score_followup.py). The runner uses a lock, one local MLX server at a time, one request in flight, a 512 MB prompt cache limit and the same GPU and memory checks as the prior Gemma run. It waits for 30 seconds below 35% GPU utilization with normal memory pressure before loading, and for utilization below 50% with normal pressure between calls. A call already in progress can finish before the next check. No hosted endpoints, downloads, or extractor calls.

Each model starts with s03, s09 and c04 in both modes. These check execution and include earlier switches, so they cannot estimate the overall warning effect. Trial calls count toward the full run if settings match. The runner records the exact generation settings, prompt fingerprint, template hash, elapsed time, usage, errors and reasoning presence. Cutoffs and malformed outputs are retained. Re-running the same command resumes from saved rows. An interrupted transport or mode mismatch stops the job for inspection.

- `python3 -B -u run_followup.py --trial` for the small trial
- `python3 -B -u run_followup.py` for both complete runs, or append `gemma` or `qwen` for a single model
- Raw data under [runs/probes/followup](runs/probes/followup/)
- Offline [results](results/followup/) under each model after its schedule finishes. See `coverage.csv`, `summary.csv`, `paired.csv`, `free_summary.csv` and for Qwen `free/targets.csv`. For a regrade use `python3 -B score_followup.py gemma-4-e4b` or `python3 -B score_followup.py qwen3.5-4b`.

The original thinking queue stays paused. None of these runs changes the Quran evaluation or reruns the old main benchmark.
