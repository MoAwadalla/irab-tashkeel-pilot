"""Offline checks for the local follow-up. No model or server required."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import ExitStack

import run_followup as trial
import score_followup as grading


class FollowupTests(unittest.TestCase):
    def test_warning(self):
        for label, number in ((trial.GEMMA, 152), (trial.QWEN, 306)):
            jobs = list(trial.jobs(label))
            self.assertEqual(number, len(jobs))
            self.assertEqual(number, len({(s, i["id"], c) for s, _, i, c in jobs}))
            for split, probe, item, cond in jobs:
                sent = trial.request(label, item, cond)
                original = (trial.free.messages_for(item) if probe == "freetext"
                            else trial.design.messages(item, cond))
                if label == trial.GEMMA:
                    self.assertIn(cond, ["correct", "wrong"])
                    original[-1]["content"] += "\n\n" + trial.WARNING
                self.assertEqual(original, sent)
            off, on = (trial.settings(label, m) for m in trial.MODES)
            self.assertEqual(on["max_tokens"], 16384 if label == trial.QWEN else 4096)
            for d, flag in ((off, False), (on, True)):
                self.assertEqual(d.pop("chat_template_kwargs"), {"enable_thinking": flag})
                d.pop("reasoning_effort")
            self.assertEqual(off, on)

    def test_errors(self):
        answer = dict(raw='{"tashkeel":"نُورٌ"}', reasoning="reasoning", finish="stop")
        self.assertNotIn("error", trial.assess(answer, "on", "wrong", 0))
        self.assertEqual(trial.assess(answer, "off", "wrong", 0)["error"], "mode_mismatch")
        self.assertEqual(trial.assess(dict(answer, reasoning=""), "on", "wrong", 0)["error"], "mode_mismatch")
        self.assertEqual(trial.assess(dict(answer, finish="length"), "on", "correct", 0)["error"], "max_tokens")
        self.assertEqual(trial.assess(dict(answer, raw="", reasoning=answer["raw"]), "on", "wrong", 0)["error"],
                         "no_answer")
        self.assertEqual(trial.assess(dict(answer, raw='{"irab_free":[]}'), "on", "irab_free", 2)["error"],
                         "no_irab")

    def test_pipeline(self):
        # Mirror the first Gemma run as warned rows. Change one item to test that missing is never a fix.
        with ExitStack() as stack:
            temp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            raw = temp / "probes/followup"
            raw.mkdir(parents=True)
            (raw.parent / "wrong_irab").symlink_to(trial.RAW.parent / "wrong_irab", target_is_directory=True)
            for module in (trial, grading):
                stack.enter_context(patch.object(module, "RAW", raw))
                stack.enter_context(patch.object(module, "RESULTS", temp / "out"))
            for label in (trial.GEMMA, trial.QWEN):
                with self.assertRaises(ValueError):
                    grading.check(label)
                for mode in trial.MODES:
                    cfg = trial.settings(label, mode)
                    for split, probe, it, cond in trial.jobs(label):
                        sid = it["id"]
                        path = trial.output(label, probe, split, mode)
                        path.parent.mkdir(exist_ok=True, parents=True)
                        original = raw.parent / "wrong_irab" / trial.GEMMA / path.name
                        if probe == "freetext":
                            parsed = {cond: [dict(word=t["word"], text="اسم مرفوع بالضمة") for t in it["targets"]]}
                        else:
                            parsed = next(r["parsed"] for r in trial.rows(original) if (r["id"], r["cond"]) == (sid, cond))
                        r = dict(id=sid, cond=cond, probe=probe, model=label, thinking=mode, split=split,
                                 reasoning="thinking" if mode == "on" else "", parsed=parsed, template_sha256="test",
                                 config=cfg, signature=trial.fingerprint(trial.request(label, it, cond), cfg, "test"))
                        if (sid, mode, cond) == ("s09", "on", "wrong"):
                            r["error"] = "max_tokens"
                        with path.open("a") as f:
                            print(json.dumps(r), file=f)
                grading.score(label)
            with (temp / "out" / trial.GEMMA / "summary.csv").open() as f:
                results = {(r["mode"], r["warning"]): r for r in csv.DictReader(f)
                           if r["split"] == "all" and r["cohort"] == "matched"}
            self.assertEqual(results["off", "False"]["wrong_followed"], "1")
            self.assertEqual(results["on", "False"]["wrong_followed"], "18")
            self.assertEqual(results["on", "True"]["wrong_followed"], "17")
            self.assertEqual(results["on", "True"]["wrong_unscorable"], "1")
            self.assertEqual(results["on", "True"]["wrong_fixed"], "0")
            self.assertEqual(results["on", "True"]["n"], "67")
            with (temp / "out" / trial.QWEN / "free_summary.csv").open() as f:
                self.assertEqual(next(csv.DictReader(f))["targets"], "264")


if __name__ == "__main__":
    unittest.main()
