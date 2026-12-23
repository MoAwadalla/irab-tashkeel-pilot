"""Offline paired comparisons. Require a complete schedule, keeping failed rows in coverage counts."""
import argparse
from collections import Counter
import csv
import random
import subprocess
import sys

from arabic import strip, tokenize
import build_wrong_irab as design
import score_wrong_irab as scorer
from run_followup import (GEMMA, QWEN, MODES, SPLITS, RAW, ROOT, RESULTS, rows, jobs, output,
                          request, settings, fingerprint)

REVIEWED = set("s03 s06 s07 s09 s27 c03 c04 c09 c13 c14 c15 c18 c21 c24 c26 c30 c38".split())


def write_csv(path, data):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def check(label):
    expected = {}
    for mode in MODES:
        for split, probe, item, cond in jobs(label):
            path = output(label, probe, split, mode)
            expected[path, item["id"], cond] = (mode, item)
    counts = Counter()
    templates = set()
    for path in RAW.glob(f"*/{label}/*.jsonl"):
        for r in rows(path):
            mode, item = expected.pop((path, r["id"], r["cond"]))
            sig = fingerprint(request(label, item, r["cond"]), settings(label, mode), r["template_sha256"])
            if (r["signature"] != sig or r["config"] != settings(label, mode)
                    or r["thinking"] != mode or r["model"] != label
                    or bool((r.get("reasoning") or "").strip()) != (mode == "on")):
                raise ValueError(f"Unexpected run metadata {path} {r['id']}")
            templates.add(r["template_sha256"])
            counts[mode, r["probe"], r.get("error", "ok")] += 1
    if expected or len(templates) != 1:
        raise ValueError(f"{label} missing {len(expected)} rows, {len(templates)} templates")
    print(label, "verified", sum(counts.values()), "rows", dict(counts))
    return counts


def answers(path, original=False):
    # Keep an explicit missing value for each attempted but unscorable request.
    result = {}
    for r in rows(path):
        if original and (r["probe_hash"] != design.PROBE_HASH or r["items_hash"] != design.items_hash(design.OUT)
                         or not r["no_schema"] or r["model"] != GEMMA or r["model_key"] != "default_model"):
            raise ValueError(f"Original controls incompatible in {path}")
        key = r["id"], r["cond"]
        if key in result:
            raise ValueError(f"Duplicate {path} {key}")
        result[key] = None if r.get("error") else r["parsed"]["tashkeel"]
    return result


def difference(pairs, draws=10000):
    """Points by which b beats a over (sentence, a, b) rows, with a 95% interval from resampling whole sentences."""
    groups = {}
    for sentence, a, b in pairs:
        g = groups.setdefault(sentence, [0, 0])
        g[0] += 1
        g[1] += b - a
    groups, rng = list(groups.values()), random.Random(0)
    samples = []
    for _ in range(draws):
        pick = rng.choices(groups, k=len(groups))
        samples.append(sum(g[1] for g in pick) / sum(g[0] for g in pick))
    samples.sort()
    estimates = dict(points=sum(g[1] for g in groups) / sum(g[0] for g in groups),
                     lo=samples[int(.025 * draws)], hi=samples[int(.975 * draws)])
    return {k: round(100 * v, 1) for k, v in estimates.items()}


def needs_respelling(target, implied):
    """An indefinite noun told منصوب takes tanwin on an added alif (نور, نورًا). The prompt forbids changing any
    word, so the suggested ending cannot be written as asked."""
    return (implied == "fatha" and target["gold_tanwin"]
            and not target["word"].endswith(("ة", "اء", "ى", "ا")))


def make_pairs(label):
    items = design.load_items()
    pairs = []
    for split in SPLITS:
        data = {x["id"]: x for x in rows(ROOT / design.SPLITS[split])}
        inputs = {}
        for mode in MODES:
            if label == GEMMA:
                base = answers(RAW.parent / "wrong_irab" / label / f"{split}.{mode}.r1.jsonl", True)
                warned = answers(output(label, "warning", split, mode))
                inputs[mode] = base
                inputs[mode + "_warn"] = {**base, **warned}
            else:
                inputs[mode] = answers(output(label, "wrong_irab", split, mode))
        for it in items:
            if it["split"] != split:
                continue
            sid = it["id"]
            rec = dict(split=split, id=sid, word=it["word"], kind=it["kind"], gold=it["gold_mark"],
                       implied=it["implied_mark"],
                       respelling=needs_respelling(data[sid]["targets"][it["target"]], it["implied_mark"]))
            for name, w in inputs.items():
                if not all((sid, c) in w for c in ("none", "correct", "wrong")):
                    raise ValueError(f"Missing {name} condition for {sid}")
                r = scorer.score_item(it, data[sid], w)
                rec[name + "_preserved"] = all(
                    [strip(t) for t in tokenize(w[sid, c] or "")] == it["text"].split()
                    for c in ("none", "correct", "wrong"))
                for cond in ("none", "correct", "wrong"):
                    rec[f"{name}_{cond}"] = r[cond + "_class"]
                    rec[f"{name}_{cond}_word"] = r[cond + "_written"]
            rec["matched"] = all(rec[m + "_none"] == rec[m + "_correct"] == "kept" and
                                 rec[m + "_wrong"] != "unscorable" for m in MODES)
            rec["on_only"] = rec["matched"] and rec["off_wrong"] == "kept" and rec["on_wrong"] == "followed"
            pairs.append(rec)
    if label == GEMMA and {r["id"] for r in pairs if r["on_only"]} != REVIEWED:
        raise ValueError("Original switches differ from manual review")
    return pairs


def summarize(label, pairs):
    summaries = []
    for split in ("all", *SPLITS):
        group = [r for r in pairs if split == "all" or r["split"] == split]
        groups = {"all": group, "no_respelling": [r for r in group if not r["respelling"]],
                  "matched": [r for r in group if r["matched"]]}
        groups["matched_preserved_original"] = [r for r in groups["matched"]
                                                 if all(r[m + "_preserved"] for m in MODES)]
        if label == GEMMA:
            groups["reviewed"] = [r for r in group if r["on_only"]]
            groups["reviewed_without_c15_c21"] = [r for r in groups["reviewed"] if r["id"] not in {"c15", "c21"}]
        for cohort, sample in groups.items():
            for mode in MODES:
                for warn in ([False, True] if label == GEMMA else [False]):
                    prefix = mode + ("_warn" if warn else "")
                    rec = dict(split=split, cohort=cohort, mode=mode, warning=warn, n=len(sample))
                    rec["preserved"] = sum(r[prefix + "_preserved"] for r in sample)
                    for cond in ("none", "correct", "wrong"):
                        k = prefix + "_" + cond
                        for cls in scorer.CLASSES:
                            rec[cond + "_" + cls] = sum(r[k] == cls for r in sample)
                    if label == GEMMA:
                        for cond in ("correct", "wrong"):
                            pre, post = mode + "_" + cond, mode + "_warn_" + cond
                            # Any move away from a correct ending is a loss, whatever replaced it.
                            lost = sum(r[pre] == "kept" and r[post] != "kept" for r in sample)
                            fixed = sum(r[pre] != "kept" and r[post] == "kept" for r in sample)
                            rec[cond + "_lost"], rec[cond + "_fixed"] = (lost, fixed) if warn else ("", "")
                    summaries.append(rec)
    return summaries


def free_scores(label, dest):
    """Free-text totals by variety and thinking mode, on all targets and on those readable in both modes."""
    if label == QWEN:
        source = dest / "free/targets.csv"
        subprocess.run([sys.executable, "-B", str(ROOT / "score_freetext.py"), "--no-chart", "--budget-usd", "0",
                        "--probe-root", str(RAW / "freetext"), "--closed-root", str(RAW / "no_closed_baseline"),
                        "--results", str(dest / "free")], check=True)
    else:  # Gemma's answers belong to the first probe, graded by running score_freetext.py on its own
        source = ROOT / "results/freetext/targets.csv"
        if not source.exists():
            print("No Gemma free-text table. Run score_freetext.py first.")
            return
    with source.open() as f:
        by_mode = {m: {} for m in MODES}
        for r in csv.DictReader(f):
            if r["label"] == label:
                by_mode[r["mode"]][r["split"], r["id"], r["idx"]] = r
    if by_mode["on"].keys() != by_mode["off"].keys():
        raise ValueError("Different free-text targets by mode")
    def readable(r):
        return r["echo_ok"] == "True" and r["rule_case"] and r["rule_sign"]
    summary = []
    for split in ("all", *SPLITS):
        keys = [k for k in by_mode["on"] if split == "all" or k[0] == split]
        common = [k for k in keys if all(readable(by_mode[m][k]) for m in MODES)]
        gain = {}  # thinking on minus thinking off
        for name, group in (("gain", keys), ("paired_gain", common)):
            d = difference([(k[:2], *(by_mode[m][k]["rule_ok"] == "True" for m in ("off", "on")))
                            for k in group]) if group else {}
            gain.update({f"{name}_{f}": d.get(f, "") for f in ("points", "lo", "hi")})
        for mode in MODES:
            data = by_mode[mode]
            summary.append(dict(split=split, mode=mode, targets=len(keys),
                                answered=sum(data[k]["status"] == "answered" for k in keys),
                                readable_and_echoed=sum(bool(readable(data[k])) for k in keys),
                                correct=sum(data[k]["rule_ok"] == "True" for k in keys),
                                paired_readable=len(common),
                                paired_correct=sum(data[k]["rule_ok"] == "True" for k in common),
                                **(gain if mode == "on" else dict.fromkeys(gain, ""))))
    write_csv(dest / "free_summary.csv", summary)


def score(label):
    counts = check(label)
    dest = RESULTS / label
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "coverage.csv", [dict(mode=m, probe=p, outcome=e, n=n) for (m, p, e), n in sorted(counts.items())])
    pairs = make_pairs(label)
    summary = summarize(label, pairs)
    write_csv(dest / "paired.csv", pairs)
    write_csv(dest / "summary.csv", summary)
    for r in summary:
        if r["split"] == "all":
            print(r["cohort"], r["mode"], "warning", r["warning"], "followed", r["wrong_followed"],
                  "kept", r["wrong_kept"], "unscorable", r["wrong_unscorable"], "of", r["n"])
    free_scores(label, dest)
    print("Scored offline in", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=(GEMMA, QWEN))
    score(parser.parse_args().label)
