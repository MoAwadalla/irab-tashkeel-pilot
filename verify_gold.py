"""Cross-checks on the gold, independent of the files' own builders.

  python3 verify_gold.py quran  quran_v1.jsonl            # case/mood vs the Quranic Arabic Corpus morphology
  python3 verify_gold.py votes  pilot.jsonl pilot         # targets where the strongest models side against the gold
  python3 verify_gold.py evidence                         # gold_evidence.csv: what backs each classical and MSA target

quran: every target's case (or verb mood) is looked up in data/quran-morphology.txt (Quranic Arabic Corpus v0.4
morphology, github.com/mustafa0x/quran-morphology), a different annotation project from MASAQ.
votes: a disagreement detector, not evidence. A target where most of the panel contradicts the gold is either a
shared model error or a gold error, so each one gets read by hand.
"""
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PANEL = ["gemma-4-26b-a4b", "jais-3-32b", "gemma-4-e4b", "qwen3.8-27b", "jais-3-7b"]
QAC_CASE = {"NOM": "marfu", "ACC": "mansub", "GEN": "majrur"}


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def qac(path=os.path.join(HERE, "data", "quran-morphology.txt")):
    words = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) < 4:
            continue
        s, v, w, _ = p[0].split(":")
        words[(int(s), int(v), int(w))].append((p[1], p[2], p[3].split("|")))
    return words


def qac_case(segs):
    """Case of the word's stem: a noun's NOM/ACC/GEN, or an imperfect verb's mood."""
    for form, pos, feats in segs:
        if "PREF" in feats or "SUFF" in feats:
            continue
        for f in feats:
            if f in QAC_CASE:
                return QAC_CASE[f]
        if "IMPF" in feats:
            return "majzum" if "MOOD:JUS" in feats else "mansub" if "MOOD:SUBJ" in feats else "marfu"
    return None


def cmd_quran(data):
    words = qac()
    n = agree = 0
    for it in load(data):
        s, v = map(int, it["id"][1:].split(":"))
        for t in it["targets"]:
            n += 1
            segs = words.get((s, v, t["i"] + 1))
            c = qac_case(segs) if segs else None
            if c == t["case"]:
                agree += 1
            else:
                print("DIFF", it["id"], t["word"], "gold", t["case"], t["roles"], "| QAC", c,
                      [(f, "|".join(x)) for f, _, x in (segs or [])])
    print(f"{data}: {agree}/{n} targets agree with the Quranic Arabic Corpus on case/mood")


def cmd_votes(data, split):
    """Flag a target when most of the panel writes another mark (A), states another case (B), or every panel
    model gives a role outside the accepted list and three or more agree on the same one (C)."""
    from score import load_runs, score_pair
    items = load(data)
    rows_by = defaultdict(list)
    used = []
    for m in PANEL:
        path = os.path.join(HERE, "runs", m, f"{split}.off.r1.jsonl")
        if not os.path.exists(path):
            continue
        used.append(m)
        rows, _ = score_pair(items, load_runs(path), "tashkeel", "irab")
        for r in rows:
            rows_by[(r["id"], r["word"])].append(r)
    need = lambda k: max(1, round(k * len(used) / 5))
    flagged = Counter()
    for it in items:
        for t in it["targets"]:
            rs = rows_by.get((it["id"], t["word"]), [])
            marks = [r.get("mark") for r in rs if "mark_ok" in r]
            bad_mark = [r.get("mark") for r in rs if r.get("mark_ok") is False]
            cases = [r.get("case") for r in rs if "case_ok" in r]
            bad_case = [r.get("case") for r in rs if r.get("case_ok") is False]
            roles = [r.get("role") for r in rs if "role_ok" in r]
            bad_role = [r.get("role") for r in rs if r.get("role_ok") is False]
            why = []
            if len(bad_mark) >= need(3):
                why.append("A-mark " + str(Counter(marks).most_common()))
            if len(bad_case) >= need(4):
                why.append("B-case " + str(Counter(cases).most_common()))
            top = Counter(bad_role).most_common(1)
            if roles and len(bad_role) == len(roles) and top and top[0][1] >= need(3):
                why.append("C-role " + str(Counter(roles).most_common()))
            if why:
                for w in why:
                    flagged[w[0]] += 1
                print(f"{it['id']} {t['word']} | gold {'/'.join(t['roles'])} {t['case']} {t['sign']} | " + " ; ".join(why))
                print("     ", it["gold"])
    print(f"{data}: panel {used}; flags by kind {dict(flagged)} of {sum(len(i['targets']) for i in items)} targets")


TOOLS = ["catt_ed", "catt_eo", "mishkal"]
AJ = "https://shamela.ws/book/11371/"   # الآجرومية (ابن آجروم), Shamela page ids
_M = (19, "باب منصوبات الأسماء، ص16")
ROLE_REF = {
    "فاعل": (9, "باب الفاعل، ص11"), "نائب فاعل": (10, "باب المفعول الذي لم يسم فاعله، ص12"),
    "مبتدأ": (11, "باب المبتدأ والخبر، ص12"), "خبر": (11, "باب المبتدأ والخبر، ص12"),
    "اسم كان وأخواتها": (13, "كان وأخواتها، ص13"), "خبر كان وأخواتها": (13, "كان وأخواتها، ص13"),
    "اسم إن وأخواتها": (14, "إن وأخواتها، ص14"), "خبر إن وأخواتها": (14, "إن وأخواتها، ص14"),
    "نعت": (15, "باب النعت، ص14"), "معطوف": (16, "باب العطف، ص15"), "توكيد": (17, "باب التوكيد، ص15"),
    "بدل": (18, "باب البدل، ص16"), "عطف بيان": (18, "باب البدل، ص16"), "مفعول به": (20, "باب المفعول به، ص17"),
    "مفعول مطلق": _M, "ظرف": _M, "حال": _M, "تمييز": _M, "مستثنى": _M, "منادى": _M, "مفعول لأجله": _M,
    "اسم مجرور": (30, "باب المخفوضات، ص22"), "مضاف إليه": (30, "باب المخفوضات، ص22"),
    "فعل مضارع": (7, "باب الأفعال، ص10"),
}
SIGN_REF = {"marfu": (3, "علامات الرفع، ص6"), "mansub": (4, "علامات النصب، ص7"), "majrur": (4, "علامات الخفض، ص7"),
            "majzum": (5, "علامات الجزم، ص8")}
SHEET_N = {"c26": [1, 4], "c27": [1, 2, 4], "c34": [1, 2, 4], "c36": [1, 2, 4]}   # targets were removed: the rest keep their Sheet numbers
PARALLEL = {"c37-4": "مبتدأ مؤخر after a ظرف, as حجابٌ in وبينهما حجابٌ (Quran 7:46), whose published i'rab says so"}
FIVE = ("أبو", "أبا", "أبي", "أخو", "أخا", "أخي", "ذو", "ذا", "ذي")


def spelling_fixes_case(t):
    """True when the unvowelled word already shows the case: واو or ألف of رفع, ثبوت النون, the five nouns,
    a dropped حرف علة, or a written تنوين النصب. A ياء on a dual or sound plural does not (نصب or جر), nor does حذف النون."""
    w = t["word"].lstrip("وف")
    if t["sign"] in ("waw", "thubut_nun", "alif", "hadhf_illa"):   # ينسَ: the dropped ى is the sign itself
        return True
    if t["sign"] == "ya" and w.startswith(FIVE):
        return True
    return bool(t.get("skeleton_visible"))


def cmd_evidence(out="gold_evidence.csv"):
    """One row per classical and MSA target: who or what backs the gold besides its author.
    human   = a verdict in review_verdicts.json
    tools   = the case ending is written the same way by at least two of: CATT, Mishkal, the model panel,
              and at least one of those is not an LLM
    spelling = the unvowelled word already fixes the case
    parallel = a cited verse with the same construction and a published i'rab
    open    = none of the above: left for a human"""
    import csv
    from score import load_runs, score_pair
    verdicts = {}
    if os.path.exists(os.path.join(HERE, "review_verdicts.json")):
        verdicts = json.load(open(os.path.join(HERE, "review_verdicts.json"), encoding="utf-8"))["verdicts"]
    rows = []
    for split in ("classical", "pilot"):
        items = load(os.path.join(HERE, f"{split}.jsonl"))
        ev = defaultdict(dict)
        for tool in TOOLS:
            path = os.path.join(HERE, "runs", "_ext", f"{tool}.{split}.jsonl")
            if os.path.exists(path):
                for x in score_pair(items, load_runs(path), "tashkeel", "irab")[0]:
                    ev[(x["id"], x["word"])][tool] = (x.get("mark_ok"), x.get("written_word"))
        panel = [m for m in PANEL if os.path.exists(os.path.join(HERE, "runs", m, f"{split}.off.r1.jsonl"))]
        for m in panel:
            for x in score_pair(items, load_runs(os.path.join(HERE, "runs", m, f"{split}.off.r1.jsonl")), "tashkeel", "irab")[0]:
                ev[(x["id"], x["word"])].setdefault("llm", []).append((x.get("mark_ok"), x.get("case_ok")))
        for it in items:
            for n, t in enumerate(it["targets"], 1):
                tid = f"{it['id']}-{SHEET_N[it['id']][n - 1] if it['id'] in SHEET_N else n}"
                e = ev[(it["id"], t["word"])]
                catt = bool(e.get("catt_ed", (0,))[0]) or bool(e.get("catt_eo", (0,))[0])
                mish = bool(e.get("mishkal", (0,))[0])
                llm = e.get("llm", [])
                lm, lc = sum(bool(a) for a, _ in llm), sum(bool(b) for _, b in llm)
                llm_ok = bool(llm) and lm >= (0.8 * len(llm))
                if tid in verdicts:
                    kind = "human"
                elif t["sign_type"] == "haraka" and (catt + mish) >= 1 and (catt + mish + llm_ok) >= 2:
                    kind = "tools"
                elif t["sign_type"] != "haraka" and spelling_fixes_case(t):
                    kind = "spelling"
                elif tid in PARALLEL:
                    kind = "parallel"
                else:
                    kind = "open"
                rr, sr = ROLE_REF[t["roles"][0]], SIGN_REF[t["case"]]
                rows.append(dict(split="msa" if split == "pilot" else split, target=tid, word=t["word"], roles=" / ".join(t["roles"]),
                                 case=t["case"], sign=t["sign"], backed_by=kind, human=verdicts.get(tid, ""),
                                 catt="yes" if catt else ("no" if t["sign_type"] == "haraka" else "n/a"),
                                 catt_wrote=e.get("catt_ed", (None, ""))[1] or "",
                                 mishkal="yes" if mish else ("no" if t["sign_type"] == "haraka" else "n/a"),
                                 llm_ending=f"{lm}/{len(llm)}" if t["sign_type"] == "haraka" else "n/a", llm_case=f"{lc}/{len(llm)}",
                                 rule=f"الآجرومية، {rr[1]}", rule_url=f"{AJ}{rr[0]}",
                                 sign_rule=f"الآجرومية، {sr[1]}" + ("؛ المعربات، ص9" if t["sign"] not in ("damma", "sukun") and not (t["case"] == "mansub" and t["sign"] == "fatha") and not (t["case"] == "majrur" and t["sign"] == "kasra") else ""),
                                 sign_url=f"{AJ}{sr[0]}", note=PARALLEL.get(tid, ""), sentence=it["gold"]))
    with open(os.path.join(HERE, out), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for sp in ("classical", "msa"):
        c = Counter(r["backed_by"] for r in rows if r["split"] == sp)
        print(sp, dict(c))
    for r in rows:
        if r["backed_by"] == "open":
            print("  open:", r["target"], r["word"], "|", r["roles"], r["case"], r["sign"], "| catt", r["catt"], "mishkal", r["mishkal"],
                  "llm ending", r["llm_ending"], "case", r["llm_case"], "| catt wrote", r["catt_wrote"])
    print("wrote", out, len(rows), "rows")


if __name__ == "__main__":
    {"quran": cmd_quran, "votes": cmd_votes, "evidence": cmd_evidence}[sys.argv[1]](*sys.argv[2:])
