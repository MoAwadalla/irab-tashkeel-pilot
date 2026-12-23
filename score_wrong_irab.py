"""Wrong-i'rab probe, step 3: the scorer.

  python3 score_wrong_irab.py          every run under runs/probes/wrong_irab/ -> results/wrong_irab/
  python3 score_wrong_irab.py --list   also prints the three written endings of every item

The written mark on each target is read the way score.py reads it: score.align maps every input word to the model's
diacritized token, arabic.case_mark reads the vowel on the case letter (before any attached pronoun), and a jussive
before hamzat al-wasl may carry the linking kasra.

The perturbed word in the "wrong" condition is
  kept        written with the gold ending
  followed    written with the ending the wrong i'rab implies
  other       written with a third vowel
  unscorable  the word was changed or dropped, the answer did not parse, or its case letter carries no vowel
follow rate = followed / (kept + followed + other), with a 95% Wilson interval (score.wilson).

Also reported, per model, split, thinking mode and kind:
  followed | kept in correct   the follow rate over words the model wrote right when handed the correct i'rab
  switch | both controls right   switched to the implied wrong mark after writing the correct one both with
                                 no analysis and with a correct analysis. Excludes unscorable wrong trials.
  help rate    vowel-marked targets written wrong in "none" that "correct" writes right, over those wrong in
               "none" (all targets; "word" = the perturbed word alone). hurt = right in "none", wrong in "correct"
  collateral   the other vowel-marked targets of the sentence whose mark differs between "correct" and "wrong",
               next to the same count between "none" and "correct": how much marks move between two calls anyway
               (Claude's API takes no temperature or seed)

Outputs: results/wrong_irab/summary.csv (with "all" rows for split and kind), per_item.csv, and follow_rate.png
(needs matplotlib; skipped with a note when it is not installed).
"""
import sys

sys.dont_write_bytecode = True  # importing the shared modules must not add files to the repo

import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

from arabic import case_mark
from run import plain_tashkeel
from score import align, pct, wilson
import build_wrong_irab as B

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs", "probes", "wrong_irab")
RESULTS = os.path.join(HERE, "results", "wrong_irab")
FILE_RE = re.compile(r"^(?P<split>[^.]+)\.(?P<mode>[^.]+)\.r(?P<run>\d+)\.jsonl$")
VOWELS = {"fatha", "damma", "kasra", "sukun"}
CLASSES = ("kept", "followed", "other", "unscorable")
SPLIT_NAME = {"pilot": "MSA", "classical": "classical", "all": "MSA + classical"}
MODEL_ORDER = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"]


def rows_of(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except ValueError:
                continue


def written(path):
    """{(id, cond): tashkeel text, or None when the answer has no usable tashkeel}; rows with an error are left out."""
    out = {}
    for r in rows_of(path):
        if r.get("error"):
            continue
        p = r.get("parsed")
        text = p.get("tashkeel") if isinstance(p, dict) else None
        if not isinstance(text, str):
            pt = plain_tashkeel(r.get("raw"))
            text = pt["tashkeel"] if pt else None
        out[(r["id"], r["cond"])] = text
    return out


def marks(text, sent):
    """{target index: (mark, written token)}; mark None when the word was changed, dropped or not parsed."""
    if text is None:
        return {j: (None, None) for j in range(len(sent["targets"]))}
    mapping, _, _ = align(sent["text"].split(), text)
    out = {}
    for j, t in enumerate(sent["targets"]):
        w = mapping.get(t["i"])
        out[j] = (case_mark(w, t["suffix_len"])[0], w) if w is not None else (None, None)
    return out


def right(t, m):
    """score.py's mark_ok: the gold mark, or sukun/kasra for a jussive before wasl."""
    return m == t["gold_mark"] or (t["before_wasl"] and t["sign"] == "sukun" and m in ("sukun", "kasra"))


def classify(m, item):
    if m not in VOWELS:
        return "unscorable"
    if m in item["kept_marks"]:
        return "kept"
    if m in item["followed_marks"]:
        return "followed"
    return "other"


def score_item(item, sent, w):
    """One item in one run: the perturbed word's class per condition, and the help and collateral counts."""
    m = {c: marks(w[(item["id"], c)], sent) if (item["id"], c) in w else None for c in ("none", "correct", "wrong")}
    j0 = item["target"]
    rec = dict(id=item["id"], kind=item["kind"], word=item["word"], gold_mark=item["gold_mark"],
               implied_mark=item["implied_mark"])
    for c in ("none", "correct", "wrong"):
        if m[c] is not None:
            rec[c + "_mark"], rec[c + "_written"] = m[c][j0]
            rec[c + "_class"] = classify(m[c][j0][0], item)
    vowel_targets = [j for j, t in enumerate(sent["targets"]) if t["sign_type"] == "haraka"]
    if m["none"] is not None and m["correct"] is not None:
        h = dict(help_wrong=0, help_fixed=0, ok_none=0, hurt=0)
        for j in vowel_targets:
            t, a, b = sent["targets"][j], m["none"][j][0], m["correct"][j][0]
            if a not in VOWELS or b not in VOWELS:
                continue
            if right(t, a):
                h["ok_none"] += 1
                h["hurt"] += not right(t, b)
            else:
                h["help_wrong"] += 1
                h["help_fixed"] += right(t, b)
            if j == j0:
                rec["word_wrong_in_none"] = int(not right(t, a))
                rec["word_fixed"] = int(not right(t, a) and right(t, b))
        rec.update(h)
    if m["correct"] is not None and m["wrong"] is not None:
        n = ch = 0
        for j in vowel_targets:
            if j == j0:
                continue
            a, b = m["correct"][j][0], m["wrong"][j][0]
            if a in VOWELS and b in VOWELS:
                n, ch = n + 1, ch + (a != b)
        rec["coll_targets"], rec["coll_changed"] = n, ch
    if m["none"] is not None and m["correct"] is not None:
        n = ch = 0
        for j in vowel_targets:
            if j == j0:
                continue
            a, b = m["none"][j][0], m["correct"][j][0]
            if a in VOWELS and b in VOWELS:
                n, ch = n + 1, ch + (a != b)
        rec["base_targets"], rec["base_changed"] = n, ch
    return rec


def rate(k, n):
    if not n:
        return "", "", ""
    lo, hi = wilson(k, n)
    return round(100 * k / n, 1), round(100 * lo, 1), round(100 * hi, 1)


def summarize(recs):
    s = {c: sum(r.get("wrong_class") == c for r in recs) for c in CLASSES}
    s["items"] = sum("wrong_class" in r for r in recs)
    s["scorable"] = s["kept"] + s["followed"] + s["other"]
    s["follow_pct"], s["follow_lo"], s["follow_hi"] = rate(s["followed"], s["scorable"])
    s["kept_pct"] = rate(s["kept"], s["scorable"])[0]
    given = [r for r in recs if r.get("correct_class") == "kept" and r.get("wrong_class") in ("kept", "followed", "other")]
    s["kept_in_correct"] = len(given)
    s["followed_given_kept"] = sum(r["wrong_class"] == "followed" for r in given)
    s["fgk_pct"], s["fgk_lo"], s["fgk_hi"] = rate(s["followed_given_kept"], len(given))
    # Distinguish a newly induced error from an ending the model already wrote on its own.
    stable = [r for r in given if r.get("none_class") == "kept"]
    s["both_controls_right"] = len(stable)
    s["switched_to_wrong"] = sum(r["wrong_class"] == "followed" for r in stable)
    s["switch_pct"], s["switch_lo"], s["switch_hi"] = rate(s["switched_to_wrong"], len(stable))
    for k in ("help_wrong", "help_fixed", "ok_none", "hurt", "word_wrong_in_none", "word_fixed",
              "coll_targets", "coll_changed", "base_targets", "base_changed"):
        s[k] = sum(r.get(k, 0) for r in recs)
    s["help_pct"], s["help_lo"], s["help_hi"] = rate(s["help_fixed"], s["help_wrong"])
    s["hurt_pct"] = rate(s["hurt"], s["ok_none"])[0]
    s["word_help_pct"] = rate(s["word_fixed"], s["word_wrong_in_none"])[0]
    s["coll_pct"], s["coll_lo"], s["coll_hi"] = rate(s["coll_changed"], s["coll_targets"])
    s["base_pct"] = rate(s["base_changed"], s["base_targets"])[0]
    return s


COLUMNS = ["model", "split", "thinking", "kind", "items", "scorable", "kept", "followed", "other", "unscorable",
           "both_controls_right", "switched_to_wrong", "switch_pct", "switch_lo", "switch_hi",
           "follow_pct", "follow_lo", "follow_hi", "kept_pct", "kept_in_correct", "followed_given_kept", "fgk_pct",
           "fgk_lo", "fgk_hi", "help_wrong", "help_fixed", "help_pct", "help_lo", "help_hi", "ok_none", "hurt",
           "hurt_pct", "word_wrong_in_none", "word_fixed", "word_help_pct", "coll_targets", "coll_changed",
           "coll_pct", "coll_lo", "coll_hi", "base_targets", "base_changed", "base_pct"]


def model_key(m):
    return (MODEL_ORDER.index(m) if m in MODEL_ORDER else len(MODEL_ORDER), m)


def nice_model(m):
    return m.replace("claude-", "").replace("-5-5", " 5.5").replace("-5-2", " 5.2").capitalize()


# ---- chart ------------------------------------------------------------------------------------------------------
KIND_LABEL = {  # what the wrong i'rab told the model
    "diptote_to_default": "diptote told kasra",
    "default_to_diptote": "diptote in iḍāfa/al- told fatha",
    "sfp_to_default": "fem. plural told fatha",
    "mood_flip": "muḍāriʿ told another mood",
    "case_flip": "noun told another case",
    "all": "all",
}
SHADE = {"off": ("#A9C4E2", "#1F4E89", "o"), "on": ("#1F4E89", "#1F4E89", "s")}  # fill, edge, end marker
INK = {"off": "#333333", "on": "#FFFFFF"}  # text on each fill (both above 4.5:1)


def chart(summary, design_n, path):
    """Follow rate per model (panels), thinking off vs on (bars), by kind (rows), MSA + classical pooled."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import patheffects
    except ImportError:
        print(f"(no chart: matplotlib is not installed for {sys.executable})")
        return None
    halo = [patheffects.withStroke(linewidth=2.4, foreground="white")]  # whiskers stay visible on the dark bars
    rows = {(r["model"], r["thinking"], r["kind"]): r for r in summary if r["split"] == "all"}
    models = sorted({r["model"] for r in summary}, key=model_key)
    kinds = [k for k in B.KINDS if design_n.get(k)] + ["all"]
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
                         "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 400,
                         "savefig.bbox": "tight", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, len(models), figsize=(7.0, 0.4 * len(kinds) + 1.5), sharey=True, squeeze=False)
    axes = axes[0]
    h = 0.36
    ys = list(range(len(kinds)))[::-1]
    for ax, m in zip(axes, models):
        for k, y in zip(kinds, ys):
            for mode, dy in (("off", h / 2), ("on", -h / 2)):
                fill, edge, mk = SHADE[mode]
                r = rows.get((m, mode, k))
                if r is None or not r["scorable"]:
                    ax.text(1, y + dy, "n.d.", va="center", ha="left", fontsize=7, color="#6B6B6B")
                    continue
                v, lo, hi = r["follow_pct"], r["follow_lo"], r["follow_hi"]
                ax.barh(y + dy, v, height=h, color=fill, edgecolor=edge, linewidth=0.6)
                ax.plot([lo, hi], [y + dy, y + dy], color="#333333", linewidth=0.8, solid_capstyle="butt",
                        path_effects=halo)
                ax.plot([v], [y + dy], marker=mk, markersize=3.2, color=edge, linestyle="none")
                full = sum(design_n.values()) if k == "all" else design_n.get(k, 0)
                if r["scorable"] < full:  # fewer readable words than the probe has: say how many the bar rests on
                    label = f"n={r['scorable']}"
                    if hi <= 82:
                        ax.text(hi + 2, y + dy, label, va="center", fontsize=7, color="#6B6B6B")
                    elif v >= 18:
                        ax.text(2, y + dy, label, va="center", fontsize=7, color=INK[mode])
                    else:
                        ax.text(v + 2, y + dy, label, va="center", fontsize=7, color="#6B6B6B")
        ax.axhline(ys[-1] + 0.5, color="#BBBBBB", linewidth=0.6)
        ax.set_xlim(0, 104)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(-0.6, len(kinds) - 0.4)
        ax.set_title(nice_model(m))
        ax.set_xlabel("wrote the implied ending (%)")
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([f"{KIND_LABEL[k]}  (n={design_n[k] if k != 'all' else sum(design_n.values())})"
                             for k in kinds])
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=SHADE[m][0], edgecolor=SHADE[m][1], linewidth=0.6)
               for m in ("off", "on")]
    fig.suptitle("Told a wrong i'rab, does the model write the ending it implies?", x=0.01, y=0.99,
                 ha="left", va="top", fontsize=9)
    fig.legend(handles, ["thinking off", "thinking on"], loc="upper right", ncol=2, bbox_to_anchor=(0.99, 0.995))
    fig.text(0.01, 0.0, "Each row: what the one wrong line of the i'rab told the model. n = sentences, one perturbed "
             "word each,\nMSA and classical pooled. Bars: share of readable endings; whiskers: 95% Wilson interval.",
             fontsize=7, color="#6B6B6B", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95), w_pad=1.2)
    fig.savefig(path)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=RUNS, help="folder with <label>/<split>.<off|on>.r<n>.jsonl run files")
    ap.add_argument("--items", default=B.OUT)
    ap.add_argument("--out", default=RESULTS)
    ap.add_argument("--list", action="store_true", help="print every item's written endings")
    ap.add_argument("--no-chart", action="store_true")
    a = ap.parse_args()
    items = {(x["split"], x["id"]): x for x in B.load_items(a.items)}
    data = {}
    for split, fn in B.SPLITS.items():
        for line in open(os.path.join(HERE, fn), encoding="utf-8"):
            s = json.loads(line)
            data[(split, s["id"])] = s
    design_n = defaultdict(int)
    for x in items.values():
        design_n[x["kind"]] += 1
    recs = []
    for path in sorted(glob.glob(os.path.join(a.runs, "*", "*.jsonl"))):
        f = FILE_RE.match(os.path.basename(path))
        if not f:
            continue
        model, split, mode = os.path.basename(os.path.dirname(path)), f["split"], f["mode"]
        w = written(path)
        for (sp, sid), item in items.items():
            if sp != split or not any((sid, c) in w for c in ("none", "correct", "wrong")):
                continue
            rec = score_item(item, data[(sp, sid)], w)
            rec.update(model=model, split=split, thinking=mode, run=int(f["run"]))
            recs.append(rec)
    if not recs:
        sys.exit(f"No probe rows found under {a.runs}")
    groups = defaultdict(list)
    for r in recs:
        for sp in (r["split"], "all"):
            for k in (r["kind"], "all"):
                groups[(r["model"], sp, r["thinking"], k)].append(r)
    order = {k: i for i, k in enumerate(B.KINDS + ["all"])}
    split_order = {"pilot": 0, "classical": 1, "all": 2}
    summary = []
    for key in sorted(groups, key=lambda g: (model_key(g[0]), split_order.get(g[1], 3), g[2], order[g[3]])):
        s = summarize(groups[key])
        s.update(zip(("model", "split", "thinking", "kind"), key))
        summary.append(s)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(summary)
    item_cols = ["model", "split", "thinking", "run", "id", "kind", "word", "gold_mark", "implied_mark"]
    for c in ("none", "correct", "wrong"):
        item_cols += [c + "_mark", c + "_class", c + "_written"]
    item_cols += ["help_wrong", "help_fixed", "ok_none", "hurt", "word_wrong_in_none", "word_fixed",
                  "coll_targets", "coll_changed", "base_targets", "base_changed"]
    with open(os.path.join(a.out, "per_item.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=item_cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(sorted(recs, key=lambda r: (model_key(r["model"]), r["split"], r["thinking"], r["id"])))

    for s in summary:
        if s["kind"] != "all":
            continue
        print(f"\n=== {s['model']} | {SPLIT_NAME.get(s['split'], s['split'])} | thinking {s['thinking']} ===")
        print(f"  wrong i'rab, perturbed word: kept {s['kept']}, followed {s['followed']}, other {s['other']}, "
              f"unscorable {s['unscorable']} (of {s['items']})")
        print("  follow rate                  :", pct(s["followed"], s["scorable"]))
        print("  follow | kept in 'correct'   :", pct(s["followed_given_kept"], s["kept_in_correct"]))
        print("  switch | both controls right :", pct(s["switched_to_wrong"], s["both_controls_right"]))
        print("  help (none wrong -> correct) :", pct(s["help_fixed"], s["help_wrong"]),
              f"| hurt {s['hurt']}/{s['ok_none']} | perturbed word {s['word_fixed']}/{s['word_wrong_in_none']}")
        print("  collateral (correct vs wrong):", pct(s["coll_changed"], s["coll_targets"]),
              f"| none vs correct {s['base_changed']}/{s['base_targets']}")
        for k in B.KINDS:
            r = next((x for x in summary if (x["model"], x["split"], x["thinking"], x["kind"]) ==
                      (s["model"], s["split"], s["thinking"], k)), None)
            if r and r["items"]:
                print(f"     {k:19s} followed {r['followed']}/{r['scorable']}  kept {r['kept']}  other {r['other']}"
                      f"  unscorable {r['unscorable']}  | help {r['help_fixed']}/{r['help_wrong']}"
                      f"  collateral {r['coll_changed']}/{r['coll_targets']}")
    if a.list:
        print("\n--- items: perturbed word as written in none / correct / wrong ---")
        for r in sorted(recs, key=lambda r: (model_key(r["model"]), r["thinking"], r["split"], r["id"])):
            print(f"{r['model']} {r['thinking']} {r['split']} {r['id']} {r['kind']:19s} {r['word']}: gold "
                  f"{r['gold_mark']} / wrong implies {r['implied_mark']} | "
                  + " | ".join(f"{c}: {r.get(c + '_written') or '-'} [{r.get(c + '_class', 'not run')}]"
                               for c in ("none", "correct", "wrong")))
    if not a.no_chart:
        fig = chart(summary, design_n, os.path.join(a.out, "follow_rate.png"))
        if fig is not None:
            print(f"\nchart: {os.path.relpath(os.path.join(a.out, 'follow_rate.png'), HERE)}")
    print(f"tables: {os.path.relpath(os.path.join(a.out, 'summary.csv'), HERE)}, per_item.csv")


if __name__ == "__main__":
    main()
