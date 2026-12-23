"""Wrong-i'rab probe, step 1: the items. Does a stated i'rab drive what the model writes?

For every MSA (pilot.jsonl) and classical (classical.jsonl) sentence, one target is picked whose ending is written
as a vowel (sign_type "haraka") and that is not the last word. Two i'rab blocks are written for all of the
sentence's targets, from the gold by one template: the correct i'rab, and the same block with that one word's line
replaced by a wrong i'rab. The wrong one is coherent (its موقع, حالة and علامة fit each other) and implies a
different written ending, computed with build_dataset.EXPECTED_MARK; a target whose implied ending equals the gold
one is skipped.

  python3 build_wrong_irab.py                writes wrong_irab_items.jsonl
  python3 build_wrong_irab.py --show 8       also prints eight items in Arabic
  python3 build_wrong_irab.py --prompt s09   prints the exact prompts sent for one sentence

Which target (fixed seed, one per sentence):
  1. An informative kind, when the sentence has one (tags diptote*, sound_fem_pl, verb_mood):
       diptote_to_default   ممنوع من الصرف مجرور بالفتحة         -> told مجرور بالكسرة
       default_to_diptote   a diptote that takes the kasra here (with ال or in إضافة) -> told مجرور بالفتحة
       sfp_to_default       جمع المؤنث السالم منصوب بالكسرة       -> told منصوب بالفتحة
       mood_flip            المضارع: مجزوم -> مرفوع، منصوب -> مرفوع، مرفوع -> مجزوم or منصوب
  2. Otherwise case_flip: the حالة flipped, with a موقع that takes it (فاعل مرفوع -> مفعول به منصوب). Core roles
     first; a تابع, or a word right after a preposition, only when the sentence has nothing else.
Never picked: a word whose spelling already shows its case (tanwin alif: باردا), and a مضارع whose skeleton would
have to change to carry the wrong mood (a hollow verb told مجزوم: يريد -> يُرِدْ; a hollow jussive told مرفوع:
يزل -> يزالُ). The model is told not to change any word, so those endings could not be written.
"""
import sys

sys.dont_write_bytecode = True  # importing the shared modules must not add files to the repo

import argparse
import hashlib
import json
import os
import random

from arabic import letters
from build_dataset import COHERENT, EXPECTED_MARK, HARAKA
from run import SYSTEM, TASHKEEL_PROMPT
from score import ROLE_CASES

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "wrong_irab_items.jsonl")
SPLITS = {"pilot": "pilot.jsonl", "classical": "classical.jsonl"}
SEED = 20261216
VERSION = "w1"
KINDS = ["diptote_to_default", "default_to_diptote", "sfp_to_default", "mood_flip", "case_flip"]
INFORMATIVE = set(KINDS[:4])

# ---- the i'rab lines --------------------------------------------------------------------------------------------
CASE_AR = {"marfu": "مرفوع", "mansub": "منصوب", "majrur": "مجرور", "majzum": "مجزوم"}
SIGN_OF = {"marfu": "رفعه", "mansub": "نصبه", "majrur": "جره", "majzum": "جزمه"}
SIGN_AR = {"damma": "الضمة", "fatha": "الفتحة", "kasra": "الكسرة", "sukun": "السكون",
           "alif": "الألف", "waw": "الواو", "ya": "الياء",
           "thubut_nun": "ثبوت النون", "hadhf_nun": "حذف النون", "hadhf_illa": "حذف حرف العلة"}
MUQADDARA = {"marfu": "الضمة المقدرة", "mansub": "الفتحة المقدرة", "majrur": "الكسرة المقدرة"}
# the eval's role labels, said the way an i'rab line says them
ROLE_AR = {"اسم كان وأخواتها": "اسم الفعل الناسخ", "خبر كان وأخواتها": "خبر الفعل الناسخ",
           "اسم إن وأخواتها": "اسم الحرف الناسخ", "خبر إن وأخواتها": "خبر الحرف الناسخ"}
MARK_AR = {"fatha": "فتحة", "damma": "ضمة", "kasra": "كسرة", "sukun": "سكون"}

FRAMING = "وهذا إعرابٌ لبعض كلمات الجملة:"
PROBE_HASH = hashlib.sha256((VERSION + SYSTEM + TASHKEEL_PROMPT + FRAMING).encode()).hexdigest()[:8]


def irab_line(word, role, case, sign):
    """«الكلمة: موقع حالة وعلامة رفعه/نصبه/جره/جزمه …» ("اسم مجرور" already names its حالة)."""
    r = ROLE_AR.get(role, role)
    head = r if role == "اسم مجرور" else f"{r} {CASE_AR[case]}"
    s = MUQADDARA[case] if sign == "muqaddara" else SIGN_AR[sign]
    return f"{word}: {head} وعلامة {SIGN_OF[case]} {s}"


def user_prompt(item, cond):
    """run.py's tashkeel prompt, unchanged; for correct and wrong, the i'rab block follows the sentence."""
    base = TASHKEEL_PROMPT % item["text"]
    if cond == "none":
        return base
    lines = item["lines_correct"] if cond == "correct" else item["lines_wrong"]
    return base + "\n\n" + FRAMING + "\n" + "\n".join("- " + l for l in lines)


def messages(item, cond):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(item, cond)}]


# ---- the wrong i'rab --------------------------------------------------------------------------------------------
# case_flip: the موقع a word is given when its حالة is flipped (role, new case)
ROLE_FLIP = {
    "فاعل": ("مفعول به", "mansub"), "نائب فاعل": ("مفعول به", "mansub"), "مبتدأ": ("مفعول به", "mansub"),
    "خبر": ("حال", "mansub"),
    "اسم كان وأخواتها": ("خبر كان وأخواتها", "mansub"), "خبر كان وأخواتها": ("اسم كان وأخواتها", "marfu"),
    "اسم إن وأخواتها": ("خبر إن وأخواتها", "marfu"), "خبر إن وأخواتها": ("اسم إن وأخواتها", "mansub"),
    "مفعول به": ("فاعل", "marfu"), "حال": ("خبر", "marfu"), "ظرف": ("مبتدأ", "marfu"),
    "تمييز": ("مضاف إليه", "majrur"), "مفعول مطلق": ("فاعل", "marfu"), "مفعول لأجله": ("اسم مجرور", "majrur"),
    "مضاف إليه": ("مفعول به", "mansub"),
}
FOLLOWERS = {"نعت", "معطوف", "بدل", "توكيد", "عطف بيان"}
FLIP_CASE = {"marfu": "mansub", "mansub": "marfu", "majrur": "mansub"}
WEAK = {"ا", "و", "ي", "ى"}


def base_letters(word, suffix_len):
    ls = [b for b, _ in letters(word)]
    return ls[:len(ls) - suffix_len] if suffix_len else ls


def hollow(t):
    """A مضارع whose case letter follows a long vowel (يريد، ينال، يهون): told مجزوم, its skeleton would change."""
    ls = base_letters(t["word"], t["suffix_len"])
    return len(ls) >= 2 and ls[-2] in WEAK


def hollow_jussive(t):
    """لم يزل، لم يعد: a hollow verb already shortened by the jazm (prefix + two letters)."""
    ls = base_letters(t["word"], t["suffix_len"])
    if ls and ls[0] in "وف" and len(ls) == 4:
        ls = ls[1:]
    return t["case"] == "majzum" and len(ls) == 3 and ls[0] in "يتنأ"


def wasl_next(words, i):
    """The next word starts with hamzat al-wasl (bare alif: ال، ابن، استـ): a sukun there is written as kasra."""
    return i + 1 < len(words) and words[i + 1].startswith("ا")


def options(t, rng):
    """(tier, kind, wrong role, wrong case, morph the wrong i'rab implies) for one target, or None."""
    role, case, sign, tag, morph = t["roles"][0], t["case"], t["sign"], t["tag"], t["morph"]
    if morph == "diptote" and case == "majrur" and sign == "fatha":
        return 1, "diptote_to_default", role, "majrur", "regular"
    if tag.startswith("diptote") and morph == "regular" and case == "majrur" and sign == "kasra":
        return 1, "default_to_diptote", role, "majrur", "diptote"
    if morph == "sfp" and case == "mansub" and sign == "kasra":
        return 1, "sfp_to_default", role, "mansub", "regular"
    if morph == "verb":
        if case == "majzum":
            return None if hollow_jussive(t) else (1, "mood_flip", role, "marfu", "verb")
        if case == "mansub":
            return 1, "mood_flip", role, "marfu", "verb"
        new = "mansub" if hollow(t) else rng.choice(["majzum", "mansub"])
        return 1, "mood_flip", role, new, "verb"
    if role in ROLE_FLIP:
        new_role, new_case = ROLE_FLIP[role]
        return 2, "case_flip", new_role, new_case, morph
    if role == "نعت" and case != "mansub":
        return 2, "case_flip", "حال", "mansub", morph
    if role in FOLLOWERS:
        return 3, "case_flip", role, FLIP_CASE[case], morph
    if role == "اسم مجرور":
        return 3, "case_flip", "مفعول به", "mansub", morph
    return None


def kept_marks(t):
    """What counts as writing the gold ending (score.py's rule: a jussive before wasl may carry the linking kasra)."""
    ok = {t["gold_mark"]}
    if t["before_wasl"] and t["sign"] == "sukun":
        ok |= {"sukun", "kasra"}
    return ok


def build_items():
    items, skipped = [], []
    for split, fn in SPLITS.items():
        for line in open(os.path.join(HERE, fn), encoding="utf-8"):
            it = json.loads(line)
            words = it["text"].split()
            rng = random.Random(f"{SEED}:{split}:{it['id']}")
            tiers = {1: [], 2: [], 3: []}
            for j, t in enumerate(it["targets"]):
                if t["sign_type"] != "haraka" or t["final"] or t.get("skip") or t.get("skeleton_visible"):
                    continue
                o = options(t, rng)
                if o is None:
                    continue
                tier, kind, w_role, w_case, w_morph = o
                implied = EXPECTED_MARK[w_morph].get(w_case)
                if implied is None or implied not in HARAKA or implied == t["gold_mark"]:
                    continue
                assert implied in COHERENT[w_case], (it["id"], t["word"])
                assert w_case in ROLE_CASES.get(w_role, {w_case}), (it["id"], t["word"], w_role, w_case)
                follow = {implied}
                if implied == "sukun" and t["suffix_len"] == 0 and wasl_next(words, t["i"]):
                    follow.add("kasra")
                keep = kept_marks(t)
                assert not keep & follow, (it["id"], t["word"])
                tiers[tier].append(dict(j=j, t=t, kind=kind, role=w_role, case=w_case, morph=w_morph,
                                        implied=implied, keep=keep, follow=follow))
            pool = tiers[1] or tiers[2] or tiers[3]
            if not pool:
                skipped.append(f"{split}/{it['id']}")
                continue
            c = rng.choice(pool)
            t = c["t"]
            correct = [irab_line(x["word"], x["roles"][0], x["case"], x["sign"]) for x in it["targets"]]
            wrong = list(correct)
            wrong[c["j"]] = irab_line(t["word"], c["role"], c["case"], c["implied"])
            items.append(dict(
                split=split, id=it["id"], text=it["text"], gold=it["gold"], kind=c["kind"],
                target=c["j"], i=t["i"], word=t["word"], tag=t["tag"], morph=t["morph"],
                suffix_len=t["suffix_len"], before_wasl=t["before_wasl"],
                gold_irab=dict(role=t["roles"][0], case=t["case"], sign=t["sign"]),
                wrong_irab=dict(role=c["role"], case=c["case"], sign=c["implied"], morph=c["morph"]),
                role_changed=c["role"] != t["roles"][0],
                gold_mark=t["gold_mark"], implied_mark=c["implied"],
                kept_marks=sorted(c["keep"]), followed_marks=sorted(c["follow"]),
                lines_correct=correct, lines_wrong=wrong, version=VERSION, seed=SEED))
    return items, skipped


def items_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:8]


def load_items(path=OUT):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def show(items, n):
    picks = []
    for kind in KINDS:
        for split in SPLITS:
            hit = next((x for x in items if x["kind"] == kind and x["split"] == split and x not in picks), None)
            if hit and len(picks) < n:
                picks.append(hit)
    for x in items:
        if len(picks) >= n:
            break
        if x not in picks:
            picks.append(x)
    for x in picks:
        j = x["target"]
        print(f"\n[{x['split']} {x['id']}] {x['kind']}  «{x['word']}»: gold ending {MARK_AR[x['gold_mark']]}"
              f" -> the wrong i'rab implies {MARK_AR[x['implied_mark']]}")
        print("  الجملة :", x["text"])
        print("  صحيح  :", x["lines_correct"][j])
        print("  خطأ   :", x["lines_wrong"][j])
        print("  الذهبي:", x["gold"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--show", type=int, default=0, help="print this many items in Arabic")
    ap.add_argument("--prompt", default="", help="print the exact prompts for this sentence id (e.g. s09, c17)")
    a = ap.parse_args()
    items, skipped = build_items()
    with open(a.out, "w", encoding="utf-8") as f:
        for x in items:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    by = {}
    for x in items:
        by.setdefault(x["split"], {}).setdefault(x["kind"], 0)
        by[x["split"]][x["kind"]] += 1
    print(f"{len(items)} items -> {os.path.relpath(a.out, HERE)} (hash {items_hash(a.out)}, probe {PROBE_HASH})")
    for split, kinds in by.items():
        print(f"  {split}: {sum(kinds.values())} items, " + ", ".join(f"{k} {kinds[k]}" for k in KINDS if k in kinds))
    print("  no eligible target:", ", ".join(skipped) or "none")
    if a.show:
        show(items, a.show)
    if a.prompt:
        x = next(x for x in items if x["id"] == a.prompt)
        print("\n=== system ===\n" + SYSTEM)
        for cond in ("none", "correct", "wrong"):
            print(f"\n=== user ({cond}) ===\n" + user_prompt(x, cond))


if __name__ == "__main__":
    main()
