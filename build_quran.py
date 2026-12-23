"""Quran contrast split, built from MASAQ (expert traditional i'rab for every word, CC BY).

  python3 build_quran.py data/MASAQ.csv quran.jsonl [n_verses] [seed] [max_per_sura]

  pilot (round 2):  python3 build_quran.py data/MASAQ.csv quran.jsonl 15 0 1
  v1:               python3 build_quran.py data/MASAQ.csv quran_v1.jsonl 200 2026 3

Selection is random (seeded), not hand-picked: verses of 7-14 words, at most max_per_sura per sura, with at least
three eligible targets. A target is eligible when it is declinable, its case shows as a short vowel or
sukun, it carries no attached pronoun, it is not the verse-final word, and MASAQ's stated marker agrees
with the mark actually printed on the word (a built-in check on our reading of the data).
"""
import csv
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arabic import clean, strip, case_mark  # noqa: E402

CASE = {"NOMINATIVE": "marfu", "ACCUSATIVE": "mansub", "GENITIVE": "majrur", "JUSSIVE": "majzum"}
MARK = {"DHAMMA": "damma", "FATHA": "fatha", "KASRA": "kasra", "SUKUN": "sukun", "FATHA_DIPTOTE": "fatha"}
ROLE = {
    "PREP_OBJ": ["اسم مجرور"], "AGNT": ["فاعل"], "GEN_CONS": ["مضاف إليه"], "OBJ": ["مفعول به"],
    "IV": ["فعل مضارع"], "IV_PASS": ["فعل مضارع"], "IV_COP": ["فعل مضارع"],
    "SUBJ": ["مبتدأ"], "SUBJ_DELA": ["مبتدأ"], "PRED": ["خبر"], "CONJ_N": ["معطوف"], "ADJ": ["نعت"],
    "SUBJ_COP_PART": ["اسم إن وأخواتها"], "PART_COP_PRED": ["خبر إن وأخواتها"],
    "SUBJ_COP_V": ["اسم كان وأخواتها"], "V_COP_PRED": ["خبر كان وأخواتها"],
    "ADV_TIME": ["ظرف"], "ADV_PLCE": ["ظرف"], "PASS_SUBJ": ["نائب فاعل"], "CIRCUM": ["حال"],
    # APPOS: a published i'rab gives نعت where MASAQ has بدل (20:88 جسدا); both are standard analyses
    "APPOS": ["بدل", "نعت", "عطف بيان"], "VOC": ["منادى"], "COGN": ["مفعول مطلق"], "ACC_SPECIF": ["تمييز"],
    "PURP": ["مفعول لأجله"], "EXCP": ["مستثنى"], "INTENCIF": ["توكيد"],
}
# Same case in every reading, but the readers differ on the tanwin (من فزعٍ يومئذ / من فزعِ يومئذ): either is accepted.
TANWIN_ANY = {("27:89", "فزع")}
# MASAQ role labels checked against a published i'rab (Nov 27, 2026) and corrected: (verse, bare word) -> roles
ROLE_OVERRIDES = {
    ("64:15", "أجر"): ["مبتدأ"],  # وَاللَّهُ عِنْدَهُ أَجْرٌ: مبتدأ مؤخر, عنده متعلق بالخبر المقدم; MASAQ says PRED
    # Third pass (Dec 12, 2026): every target where all five panel models gave a role outside the list was read
    # against a published i'rab. These are the ones where the models' role is a standard analysis too.
    ("64:8", "والنور"): ["معطوف", "اسم مجرور"],   # معطوف على لفظ الجلالة; MASAQ labels the conjunct PREP_OBJ
    ("12:105", "آية"): ["اسم مجرور", "تمييز"],     # من آية: جار ومجرور، تمييز كأين
    ("13:12", "خوفا"): ["حال", "مفعول لأجله"],
    ("32:17", "جزاء"): ["مفعول مطلق", "مفعول لأجله"],
    ("51:25", "سلام"): ["مبتدأ", "خبر"],           # سلامٌ عليكم, or أمري سلامٌ
    ("38:66", "رب"): ["بدل", "نعت", "عطف بيان", "خبر"],   # or خبر لمبتدأ محذوف
    ("41:3", "كتاب"): ["بدل", "نعت", "عطف بيان", "خبر"],
    ("72:26", "عالم"): ["خبر", "بدل", "نعت"],
    ("16:21", "غير"): ["نعت", "خبر"],
    ("76:2", "أمشاج"): ["نعت", "بدل"],
    # Fourth pass (Dec 13, 2026): all 600 targets read by eye. Roles where the i'rab books give a second standard
    # analysis, or where MASAQ labels the same construction two ways (قليلا ما تشكرون is ADJ in 7:10, COGN in 67:23).
    ("7:10", "قليلا"): ["نعت", "مفعول مطلق"],
    ("67:23", "قليلا"): ["مفعول مطلق", "نعت"],
    ("7:55", "تضرعا"): ["حال", "مفعول لأجله"],       # مصدر في موضع الحال, or مفعول له
    ("32:16", "خوفا"): ["مفعول لأجله", "حال"],        # MASAQ has حال for the same pair in 13:12
    ("21:35", "فتنة"): ["مفعول لأجله", "مفعول مطلق", "حال"],
    ("8:69", "حلالا"): ["حال", "مفعول به"],
    ("23:29", "منزلا"): ["مفعول مطلق", "مفعول به", "ظرف"],   # مصدر ميمي, or اسم مكان
    ("31:26", "الغني"): ["خبر إن وأخواتها", "خبر"],   # هو is ضمير فصل, or مبتدأ with الغني its خبر
    ("40:62", "الله"): ["خبر", "بدل", "عطف بيان"],    # ذلكم اللهُ ربكم
    ("46:14", "جزاء"): ["مفعول مطلق", "مفعول لأجله"],  # same phrase as 32:17
    ("51:25", "سلاما"): ["مفعول مطلق", "مفعول به"],
    ("59:22", "عالم"): ["خبر", "بدل", "نعت"],         # as 72:26
    ("5:21", "الأرض"): ["مفعول به", "ظرف"],           # after دخل, as in the hand-built splits
    ("12:99", "مصر"): ["مفعول به", "ظرف"],
}
# Targets that stay in the file, so prompts and finished runs are unchanged, but are not scored: the case
# printed in the mushaf (Hafs) is not the only correct answer for the verse as the model sees it.
_PREV = "case is set by the previous verse, which the model is not shown"
_QIRAAT = "case differs across the canonical qira'at"
SKIP = {
    ("18:41", "يصبح"): _PREV + " (معطوف على أن يؤتين ... ويرسل)",
    ("28:6", "ونمكن"): _PREV + " (معطوف على أن نمن)",
    ("28:6", "ونري"): _PREV + " (معطوف على أن نمن)",
    ("40:3", "وقابل"): _PREV + " (نعت chain after من الله العزيز العليم)",
    ("78:37", "رب"): _QIRAAT + " (جر / رفع), and it follows من ربك in the previous verse",
    ("78:37", "الرحمن"): _QIRAAT + " (جر / رفع)",
    ("73:9", "رب"): _QIRAAT + " (رفع / خفض)",
    ("82:19", "يوم"): _QIRAAT + " (نصب / رفع)",
    ("45:4", "آيات"): _QIRAAT + " (رفع / نصب; found in the Dec 13 pass)",
    ("4:166", "الله"): "the unvowelled verse also reads لكنَّ اللهَ",
    # as ابن مالك parses إلا أبو قتادة لم يحرم (شواهد التوضيح, p. 94)
    ("15:31", "إبليس"): "the unvowelled verse also reads إبليسُ as مبتدأ, with إلا meaning لكن",
    ("16:4", "الإنسان"): "the unvowelled verse also reads خُلِقَ الإنسانُ",
    ("33:62", "سنة"): "the unvowelled verse also reads سنةُ اللهِ as مبتدأ",
    ("62:1", "القدوس"): "the unvowelled verse also reads القدوسُ (رفع على المدح)",  # الكشاف 4/529
}

EXPECT = {  # mark each case shows on each inflection class
    "regular": {"marfu": "damma", "mansub": "fatha", "majrur": "kasra"},
    "diptote": {"marfu": "damma", "mansub": "fatha", "majrur": "fatha"},
    "sfp": {"marfu": "damma", "mansub": "kasra", "majrur": "kasra"},
    "verb": {"marfu": "damma", "mansub": "fatha", "majzum": "sukun"},
}


def load(path):
    verses = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(path, encoding="utf-8-sig", newline="")):
        verses[(int(r["Sura_No"]), int(r["Verse_No"]))][int(r["Word_No"])].append(r)
    return verses


def candidates(verses):
    stats = defaultdict(int)
    out = {}
    for key, words in verses.items():
        order = sorted(words)
        if not 7 <= len(order) <= 14:
            continue
        gold = [clean(words[w][0]["Word"]) for w in order]
        bare = [strip(g) for g in gold]
        if any(not b for b in bare):
            continue
        targets = []
        for pos, w in enumerate(order):
            segs = words[w]
            stems = [s for s in segs if s["Morph_Type"] == "Stem"]
            if len(stems) != 1 or pos == len(order) - 1 or bare.count(bare[pos]) != 1:
                continue
            st = stems[0]
            after = segs[segs.index(st) + 1:]
            if any(s["Invariable_Declinable"] == "JONT_PRON" or "PRON" in s["Morph_Tag"] for s in after):
                continue
            if st["Invariable_Declinable"] != "DECLN" or st["Case_Mood"] not in CASE \
                    or st["Case_Mood_Marker"] not in MARK or st["Syntactic_Role"] not in ROLE:
                continue
            stats["eligible_before_mark_check"] += 1
            case, sign = CASE[st["Case_Mood"]], MARK[st["Case_Mood_Marker"]]
            is_verb = st["Morph_Tag"].startswith("IV")
            morph = ("verb" if is_verb else "diptote" if st["Case_Mood_Marker"] == "FATHA_DIPTOTE"
                     else "sfp" if any(s["Morph_Tag"] == "NSUFF_FEM_PL" for s in after) else "regular")
            if EXPECT[morph].get(case) != sign:
                stats["marker_unexpected_for_class"] += 1
                continue
            printed, tan = case_mark(gold[pos])
            wasl = sign == "sukun" and printed == "kasra"
            if printed != sign and not wasl:
                stats["marker_disagrees_with_printed_mark"] += 1
                continue
            stats["eligible"] += 1
            roles = ROLE[st["Syntactic_Role"]]
            if st["Syntactic_Role"] == "GEN_CONS" and pos and any(
                    x["Morph_Type"] == "Stem" and x["Syntactic_Role"] in ("ADV_TIME", "ADV_PLCE")
                    for x in words[order[pos - 1]]):
                roles = ["مضاف إليه", "اسم مجرور"]  # after a ظرف (مع، بين، عند ...), as in the hand-built splits
            targets.append(dict(i=pos, word=bare[pos], roles=roles, case=case, sign=sign,
                                sign_type="haraka", tag="quran:" + st["Syntactic_Role"], morph=morph, final=False,
                                suffix_len=0, skeleton_visible=False, before_wasl=wasl,
                                gold_mark=printed, gold_tanwin=tan, masaq_morph=st["Morph_Tag"]))
        if len(targets) >= 3:
            out[key] = dict(gold=gold, bare=bare, targets=targets)
    return out, dict(stats)


def pick_targets(ts, rng):
    """Up to three per verse, spreading across cases and favouring the non-default classes."""
    ts = sorted(ts, key=lambda t: (t["morph"] == "regular", rng.random()))
    chosen, seen = [], set()
    for t in ts:
        if t["case"] not in seen or t["morph"] != "regular":
            chosen.append(t)
            seen.add(t["case"])
    for t in ts:
        if t not in chosen:
            chosen.append(t)
    return sorted(chosen[:3], key=lambda t: t["i"])


def main():
    path, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 15
    rng = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    per_sura = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    cands, stats = candidates(load(path))
    keys = sorted(cands)
    rng.shuffle(keys)
    picked, suras = [], defaultdict(int)
    for k in keys:
        if suras[k[0]] < per_sura:
            picked.append(k)
            suras[k[0]] += 1
        if len(picked) == n:
            break
    with open(out, "w", encoding="utf-8") as f:
        for s, v in sorted(picked):
            c = cands[(s, v)]
            for t in c["targets"]:
                t["roles"] = ROLE_OVERRIDES.get((f"{s}:{v}", t["word"]), t["roles"])
            for t in c["targets"]:
                if (f"{s}:{v}", t["word"]) in SKIP:
                    t["skip"] = SKIP[(f"{s}:{v}", t["word"])]
                if (f"{s}:{v}", t["word"]) in TANWIN_ANY:
                    t["tanwin_any"] = True
            item = dict(id=f"q{s}:{v}", text=" ".join(c["bare"]), gold=" ".join(c["gold"]),
                        targets=pick_targets(c["targets"], rng), source="MASAQ v5")
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(item["id"], "|", item["gold"])
            for t in item["targets"]:
                print("      ", t["word"], t["roles"][0], t["case"], t["sign"], t["morph"], t["masaq_morph"],
                      "[wasl]" if t["before_wasl"] else "")
    print("candidate verses:", len(cands), "| selection stats:", stats)


if __name__ == "__main__":
    main()
