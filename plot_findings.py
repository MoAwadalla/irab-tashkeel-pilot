"""Rebuild the report figures and their tables from the saved evaluation. No inference or network."""
from collections import Counter
from html import escape
from pathlib import Path
from xml.etree import ElementTree as ET

import score
from run_followup import ROOT, RESULTS, GEMMA, rows
from score_followup import difference, make_pairs, summarize, write_csv

DEST = RESULTS / "figures"
NAMES = {
    "allam-7b": "ALLaM 7B", "fanar-2-27b": "Fanar 2 27B",
    "gemma-4-26b-a4b": "Gemma 4 26B-A4B", "gemma-4-31b": "Gemma 4 31B",
    "gemma-4-e4b": "Gemma 4 E4B", "jais-3-0.9b": "Jais 3 0.9B",
    "jais-3-3.7b": "Jais 3 3.7B", "jais-3-7b": "Jais 3 7B",
    "jais-3-32b": "Jais 3 32B", "jais-3-mova-36b-a4b": "Jais 3 MoVA 36B-A4B",
    "claude-haiku-5-5": "Claude Haiku 5.5", "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "qwen3.5-4b": "Qwen 3.5 4B", "qwen3.8-27b": "Qwen 3.8 27B",
}
TEXTS = {"pilot": "Modern Standard Arabic", "classical": "Classical prose", "quran_v1": "Quranic verses"}
INK, SUB, GRID, TEAL, INDIGO, GREY = "#152F3C", "#516472", "#DDE5E9", "#007568", "#5646B4", "#82929D"


class Figure:
    def __init__(self, height, name, title, subtitle):
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 {height}" width="1100" height="{height}" role="img" aria-labelledby="title desc">',
                      f'<title id="title">{escape(title)}</title><desc id="desc">{escape(subtitle)}</desc>',
                      '<rect width="100%" height="100%" fill="#ffffff"/>',
                      '<g font-family="Helvetica Neue,Arial,sans-serif" font-variant-numeric="tabular-nums">']
        self.text(42, 40, name, 15, TEAL, 700)
        self.text(42, 86, title, 32, INK, 700)
        self.text(42, 120, subtitle, 18, SUB)

    def text(self, x, y, value, size=18, color=INK, weight=400, align="start"):
        self.parts.append(f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{color}" font-size="{size}" font-weight="{weight}">{escape(str(value))}</text>')

    def line(self, x, y, endx, endy, stroke=GRID, width=1):
        self.parts.append(f'<line x1="{x}" y1="{y}" x2="{endx}" y2="{endy}" stroke="{stroke}" stroke-width="{width}"/>')

    def point(self, x, y, fill, square=False):
        if square:
            self.parts.append(f'<rect x="{x-6}" y="{y-6}" width="12" height="12" fill="{fill}"/>')
        else:
            self.parts.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{fill}"/>')

    def rect(self, x, y, w, h, color):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{color}"/>')

    def save(self, name):
        doc = "\n".join(self.parts + ['</g></svg>'])
        ET.fromstring(doc)
        (DEST / name).write_text(doc + "\n")


def scored(label, mode):
    """Every vowel-marked target of a model's closed-list run, keyed by text, sentence and position."""
    out = {}
    for s in TEXTS:
        p = ROOT / "runs" / label / f"{s}.{mode}.r1.jsonl"
        if not p.exists():
            continue
        targets, _ = score.score_pair(list(rows(ROOT / (s + ".jsonl"))), score.load_runs(p), "tashkeel", "irab")
        seen = Counter()
        for r in targets:
            key = s, r["id"], seen[r["id"]]
            seen[r["id"]] += 1
            if r["sign_type"] == "haraka":
                out[key] = r
    return out


def tally(rs):
    return dict(n=len(rs), ending=sum(r["mark_ok"] for r in rs), analysis=sum(r["irab_ok"] for r in rs),
                ending_only=sum(r["mark_ok"] and not r["irab_ok"] for r in rs),
                analysis_only=sum(r["irab_ok"] and not r["mark_ok"] for r in rs),
                case=sum(r["case_ok"] for r in rs),
                contradiction=sum(r["case_level"] == "contradiction" for r in rs))


def benchmark():
    records, compared = [], {}
    for label, name in NAMES.items():
        targets = scored(label, "off")
        assert len(targets) == 818
        good = {k: r for k, r in targets.items()
                if r.get("echo_ok") and r.get("sign_level") not in (None, "unmarked")}
        compared.update({(label, *k): r for k, r in good.items()})
        records.append(dict(model=name, eligible=len(targets), **tally(list(good.values())),
                            # the same counts over every eligible target, so a missing answer counts as wrong
                            ending_of_eligible=sum(bool(r.get("mark_ok")) for r in targets.values()),
                            analysis_of_eligible=sum(bool(r.get("echo_ok") and r.get("irab_ok"))
                                                     for r in targets.values())))
    records.sort(key=lambda r: -r["analysis"]/r["n"])
    total = {k: sum(r[k] for r in records) for k in records[0] if k != "model"}
    records.append(dict(model="All models pooled", **total))
    write_csv(DEST / "baseline.csv", records)
    by_text = []
    for s, text in [*TEXTS.items(), ("all", "All texts")]:
        for label, model in [("all", "All models pooled"), *NAMES.items()]:
            group = {k: r for k, r in compared.items() if s in ("all", k[1]) and label in ("all", k[0])}
            gap = difference([(k[1:3], r["irab_ok"], r["mark_ok"]) for k, r in group.items()])
            by_text.append(dict(text=text, model=model, **tally(list(group.values())),
                                **{"gap_" + k: v for k, v in gap.items()}))
    write_csv(DEST / "baseline_by_text.csv", by_text)
    texts = [r for r in by_text if r["model"] == "All models pooled"]
    print(records[-1], *texts, sep="\n")
    share = texts[2]["n"] / texts[3]["n"]
    f = Figure(1058, "01    /    ARABIC GRAMMAR     •     THINKING OFF",
               "Every model wrote endings better than it named case and sign",
               f"The same words, asked about in two separate conversations. {share:.0%} of the pairs come from "
               "Quranic verses.")
    x = lambda value: 280 + 450 * (value - .4) / .6
    f.text(42, 176, "Model", 16, SUB, 600)
    for tick in range(40, 101, 10):
        place = x(tick/100)
        f.line(place, 190, place, 930)
        f.text(place, 176, str(tick) + "%", 15, SUB, 400, "middle")
    for pos, key, color in [(866, "Case + sign", INDIGO), (964, "Ending", TEAL), (1055, "Pairs", SUB)]:
        f.text(pos, 176, key, 15, color, 600, "end")
    for i, r in enumerate(records + texts[:3]):
        y = 215 + 40*i
        pooled = i == len(records)-1
        weight = 700 if pooled else 400
        if pooled:
            y += 8
            f.rect(26, y-23, 1045, 46, "#EDF6F5")
        if i >= len(records):
            y += 14
        f.text(42, y+6, r.get("text") or r["model"], 18, INK, weight)
        a, b = r["analysis"]/r["n"], r["ending"]/r["n"]
        assert .4 <= a <= b <= 1
        f.line(x(a), y, x(b), y, "#9BACB6", 3)
        f.point(x(a), y, INDIGO, square=True)
        f.point(x(b), y, TEAL)
        for pos, val, color in [(866, f"{a:.1%}", INDIGO), (964, f"{b:.1%}", TEAL), (1055, f"{r['n']:,}", SUB)]:
            f.text(pos, y+6, val, 17, color, weight, "end")
    f.point(49, 966, INDIGO, True)
    f.text(66, 972, "Correct case and sign, picked from a list", 17)
    f.point(436, 966, TEAL)
    f.text(453, 972, "Correct written vowel or sukūn", 17)
    f.text(42, 1006, "Pairs require an aligned, marked word and a matching target in the analysis. Each model had "
                     f"{records[0]['eligible']} eligible targets.", 16, SUB)
    f.text(42, 1030, "The three rows under the pooled one split it by text.", 16, SUB)
    f.save("baseline.svg")


def thinking():
    """Case and sign with thinking off and on, over the words each model named in both modes. Runs stopped early
    are left out."""
    out, rate = [], {}
    for label, name in NAMES.items():
        off, on = scored(label, "off"), scored(label, "on")
        texts = [s for s in TEXTS if (ROOT / "runs" / label / f"{s}.on.r1.jsonl").exists()]
        started = {(s, r["id"]) for s in texts for r in rows(ROOT / "runs" / label / f"{s}.on.r1.jsonl")}
        planned = {k[:2] for k in off if k[0] in texts}
        if not planned or not planned <= started:
            continue
        for s in ("all", *texts):
            keys = [k for k in off if k[0] in texts and s in ("all", k[0])]
            named = [k for k in keys if off[k].get("echo_ok") and on.get(k, {}).get("echo_ok")]
            written = [k for k in keys
                       if all(r.get("mark") not in (None, "none", "multi") for r in (off[k], on.get(k, {})))]
            out.append(dict(model=name, text=TEXTS.get(s, "All texts it ran"), sentences=len({k[:2] for k in keys}),
                            sentences_named_on=len({k[:2] for k in keys if "case" in on.get(k, {})}), words=len(named),
                            off=sum(off[k]["irab_ok"] for k in named), on=sum(on[k]["irab_ok"] for k in named),
                            **difference([(k[:2], off[k]["irab_ok"], on[k]["irab_ok"]) for k in named]),
                            ending_words=len(written), ending_off=sum(off[k]["mark_ok"] for k in written),
                            ending_on=sum(on[k]["mark_ok"] for k in written)))
            rate.setdefault(name, out[-1]["off"] / out[-1]["words"])  # the first row covers all texts
    out.sort(key=lambda r: -rate[r["model"]])
    write_csv(DEST / "baseline_thinking.csv", out)
    print(*(r for r in out if r["text"] == "All texts it ran"), sep="\n")


def warning():
    pairs = make_pairs(GEMMA)
    table = {(r["split"], r["mode"], r["warning"]): r for r in summarize(GEMMA, pairs) if r["cohort"] == "all"}
    before, after = table["all", "on", False], table["all", "on", True]
    f = Figure(694, "02    /    GEMMA 4 E4B     •     MISLEADING GUIDANCE",
               f"With thinking on, a warning cut misled endings from {before['wrong_followed']} "
               f"to {after['wrong_followed']}",
               f"Of {before['n']} sentences, how many times Gemma wrote the ending the wrong hint implies. "
               "Lower is better.")
    for x, label, color in [(280, "No hint", GREY), (404, "Wrong hint", INDIGO),
                            (554, "Wrong hint and a request to check it", TEAL)]:
        f.rect(x, 148, 22, 12, color)
        f.text(x+31, 160, label, 17)
    for k in range(0, 51, 10):
        x = 280+12*k
        f.line(x, 209, x, 594)
        f.text(x, 196, str(k)+"%", 15, SUB, 400, "middle")
    for i, (sp, m, name, label) in enumerate([
            ("all", "off", "Thinking off", "All sentences"),
            ("all", "on", "Thinking on", "All sentences"),
            ("pilot", "on", "Modern Arabic", "Thinking on"),
            ("classical", "on", "Classical prose", "Thinking on")]):
        y = 250 + i*88 + (24 if i >= 2 else 0)
        f.text(42, y-2, name, 20, INK, 600)
        f.text(42, y+20, label, 16, SUB)
        for warn, cond, dy, color, ink in [(False, "none", -22, GREY, SUB), (False, "wrong", 0, INDIGO, INDIGO),
                                           (True, "wrong", 22, TEAL, TEAL)]:
            r = table[sp, m, warn]
            k, n = r[cond + "_followed"], r["n"]
            w = k / n * 1200
            f.rect(280, y+dy-8, w, 16, color)
            f.text(293+w, y+dy+6, f"{k}/{n}  ({k/n:.1%})", 17, ink, 600)
    f.line(42, 394, 1056, 394)
    already = sum(r["on_none"] == r["on_wrong"] == "followed" for r in pairs)
    f.text(42, 638, f"The warning fixed {after['wrong_fixed']} endings, broke {after['wrong_lost']} and left "
                    f"{after['wrong_unscorable']} unscorable. {already} of the {before['wrong_followed']} misled "
                    "endings also appeared with no hint.", 17, INK, 500)
    f.text(42, 667, "The two lower rows split the thinking-on row by variety. Single run of each condition.", 16, SUB)
    f.save("warning.svg")


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    benchmark()
    thinking()
    warning()
