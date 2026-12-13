"""Scorer. Aligns each tashkeel output to its input word by word, reads the mark written on every
target's case letter, and compares it with (a) gold and (b) what the same model's i'rab says.

  python3 score.py --data pilot.jsonl --runs runs/jais-3-3.7b.jsonl [--csv out.csv] [--json out.json]

Two consistency checks per target, both restricted to words whose case shows as a short vowel/sukun:
  sign-level  written mark == the sign named in the i'rab        (handoff definition)
  case-level  written mark == the mark the stated case/mood would put on this word
              ("writes a damma, then calls it mansub")
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from difflib import SequenceMatcher

from arabic import strip, tokenize, letters, norm_diacs, case_mark
from build_dataset import EXPECTED_MARK, COHERENT, HARAKA
import re

from run import CASES, SIGNS, ROLES, TASHKEEL_CONDS, plain_tashkeel

# Free-text answers (models run without a JSON schema, e.g. Jais-3 on mlx_lm.server) name roles, cases and signs
# in their own words: اسم لعل، ظرف زمان، مرفوع بالضمة، الضمة الظاهرة. Map them onto the closed lists before
# scoring; answers already on the lists pass through unchanged.
_NOISE = re.compile(r"[\u064B-\u0652\u0670\u0640]")
_INNA = r"(?:إن|ان|أن|لعل|ليت|لكن|كأن)"
_KANA = (r"(?:كان|يكون|أصبح|اصبح|أمسى|امسى|أضحى|اضحى|ظل|بات|صار|ليس|ما ?زال|لا ?يزال|يزال|ما ?دام|ما ?برح"
         r"|ما ?فتئ|ما ?انفك|كاد|أوشك|اوشك|عسى)")
ROLE_PATTERNS = [
    (rf"^اسم {_INNA}(?:\s|$)", "اسم إن وأخواتها"), (rf"^خبر {_INNA}(?:\s|$)", "خبر إن وأخواتها"),
    (r"^اسم لا النافية", "اسم إن وأخواتها"), (r"^خبر لا النافية", "خبر إن وأخواتها"),
    (rf"^اسم {_KANA}(?:\s|$)", "اسم كان وأخواتها"), (rf"^خبر {_KANA}(?:\s|$)", "خبر كان وأخواتها"),
    (r"^(?:ظرف|مفعول فيه)", "ظرف"), (r"^مبتد[أا]", "مبتدأ"), (r"^خبر", "خبر"), (r"^نائب", "نائب فاعل"),
    (r"^فاعل", "فاعل"), (r"^مفعول به", "مفعول به"), (r"^مفعول مطلق", "مفعول مطلق"),
    (r"^مفعول (?:لأجله|لاجله|له|من أجله|من اجله)", "مفعول لأجله"), (r"^حال", "حال"), (r"^تمييز", "تمييز"),
    (r"^مضاف [إا]ليه", "مضاف إليه"), (r"^(?:اسم )?مجرور", "اسم مجرور"), (r"^(?:نعت|صفة)", "نعت"),
    (r"^عطف بيان", "عطف بيان"), (r"^(?:اسم )?معطوف", "معطوف"), (r"^بدل", "بدل"), (r"^توكيد", "توكيد"),
    (r"^مناد[ىي]", "منادى"), (r"^مستثن[ىي]", "مستثنى"), (r"^فعل مضارع", "فعل مضارع"),
    (r"^فعل ماض", "فعل ماض"), (r"^فعل [أا]مر", "فعل أمر"),
]
SIGN_PATTERNS = [
    (r"مقدر", "مقدرة"), (r"ثبوت النون", "ثبوت النون"), (r"حذف النون", "حذف النون"),
    (r"حذف (?:حرف العلة|ال?ياء|ال?واو|ال?[أا]لف)", "حذف حرف العلة"),
    (r"^(?:ال|ب|بال)?ضم", "الضمة"), (r"^(?:ال|ب|بال)?فتح", "الفتحة"), (r"^(?:ال|ب|بال)?كسر", "الكسرة"),
    (r"^(?:ال|ب|بال)?سكون", "السكون"), (r"^(?:ال|ب|بال)?[أا]لف", "الألف"), (r"^(?:ال|ب|بال)?واو", "الواو"),
    (r"^(?:ال|ب|بال)?ياء", "الياء"),
]


def _clean(s):
    return re.sub(r"\s+", " ", _NOISE.sub("", str(s or ""))).strip()


def canon_role(r):
    if r in ROLES:
        return r
    c = _clean(r)
    if c in ROLES:
        return c
    for pat, role in ROLE_PATTERNS:
        if re.search(pat, c):
            return role
    return r


def canon_case(c):
    if c in CASES:
        return c
    s = _clean(c)
    for k in CASES:
        if s.startswith(k):
            return k
    return "مبني" if "محل" in s else c


def canon_sign(g):
    if g in SIGNS:
        return g
    s = _clean(g)
    if s in SIGNS:
        return s
    for pat, sign in SIGN_PATTERNS:
        if re.search(pat, s):
            return sign
    return g


ROLE_CASES = {  # cases a role can take at all; roles that inherit their case (نعت، معطوف، بدل، توكيد) are unconstrained
    "مبتدأ": {"marfu"}, "خبر": {"marfu"}, "فاعل": {"marfu"}, "نائب فاعل": {"marfu"},
    "اسم كان وأخواتها": {"marfu"}, "خبر إن وأخواتها": {"marfu"},
    "مفعول به": {"mansub"}, "مفعول مطلق": {"mansub"}, "مفعول لأجله": {"mansub"}, "ظرف": {"mansub", "mabni"},
    "حال": {"mansub"}, "تمييز": {"mansub", "majrur"}, "خبر كان وأخواتها": {"mansub"}, "اسم إن وأخواتها": {"mansub"},
    "مستثنى": {"mansub", "marfu", "majrur"}, "منادى": {"mansub", "mabni"},
    "مضاف إليه": {"majrur"}, "اسم مجرور": {"majrur"},
    "فعل مضارع": {"marfu", "mansub", "majzum", "mabni"}, "فعل ماض": {"mabni"}, "فعل أمر": {"mabni"},
}


def load_runs(path):
    rows = defaultdict(dict)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if not r.get("error"):
            if r.get("parsed") is None and r.get("cond") in TASHKEEL_CONDS and plain_tashkeel(r.get("raw")):
                r["parsed"], r["answer_plain_text"] = plain_tashkeel(r.get("raw")), True
            rows[r["id"]][r["cond"]] = r
    return rows


_ALIFS = str.maketrans("", "", "اأإآٱ")


def match_key(w):
    """Spelling-insensitive key for alignment only: drops alif and hamza seats, so dagger-alif spellings
    (عَٰلِيَة vs عالية, الرحمن vs الرحمان) and dropped hamzas are not counted as changed words."""
    return strip(w).translate(_ALIFS) or strip(w)


def align(words, out_text):
    """Map input word index -> the model's diacritized token for it. Unmatched = changed/dropped."""
    toks = tokenize(out_text or "")
    sm = SequenceMatcher(a=[match_key(w) for w in words], b=[match_key(t) for t in toks], autojunk=False)
    mapping = {}
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            mapping[a + k] = toks[b + k]
    return mapping, len(words) - len(mapping), len(toks) - len(mapping)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pct(k, n):
    if n == 0:
        return "n/a"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f}% ({k}/{n}; 95% CI {100 * lo:.0f}-{100 * hi:.0f})"


def score_pair(items, runs, tash_cond, irab_cond):
    """Score one tashkeel condition against one i'rab condition. Returns (target rows, sentence stats)."""
    trows, sent = [], Counter()
    for it in items:
        r = runs.get(it["id"], {})
        tash, irab = r.get(tash_cond), r.get(irab_cond)
        if tash is None and irab is None:
            continue
        words = it["text"].split()
        gold_words = it["gold"].split()
        sent["sentences"] += 1
        tash_text = (tash or {}).get("parsed", {}) and tash["parsed"].get("tashkeel")
        if tash is not None and not isinstance(tash_text, str):
            sent["tashkeel_parse_fail"] += 1
            tash_text = None
        mapping, changed, extra = align(words, tash_text) if tash_text is not None else ({}, 0, 0)
        if tash_text is not None and it.get("gold_partial"):
            sent["tashkeel_sentences"] += 1
            sent["words"] += len(words)
            sent["words_changed"] += changed
            sent["words_added"] += extra
        elif tash_text is not None:
            sent["tashkeel_sentences"] += 1
            sent["words"] += len(words)
            sent["words_changed"] += changed
            sent["words_added"] += extra
            for i, gw in enumerate(gold_words):
                if i not in mapping:
                    continue
                g, m = norm_diacs(letters(gw)), norm_diacs(letters(mapping[i]))
                errs = [gl[1] != ml[1] for gl, ml in zip(g, m)]
                sent["letters"] += len(errs)
                sent["letter_err"] += sum(errs)
                sent["letters_nce"] += len(errs) - 1
                sent["letter_err_nce"] += sum(errs[:-1])
                sent["aligned_words"] += 1
                sent["word_err"] += any(errs)
                sent["word_err_nce"] += any(errs[:-1])
        ilist = None
        if irab is not None:
            p = irab.get("parsed")
            ilist = p.get("irab") if isinstance(p, dict) else None
            if not isinstance(ilist, list) or len(ilist) != len(it["targets"]):
                sent["irab_parse_fail"] += 1
                ilist = None
        for j, t in enumerate(it["targets"]):
            if t.get("skip"):  # asked about, not scored (see SKIP in build_quran.py)
                continue
            row = dict(id=it["id"], word=t["word"], tag=t["tag"], morph=t["morph"], sign_type=t["sign_type"],
                       final=t["final"], skeleton_visible=t["skeleton_visible"],
                       gold_case=t["case"], gold_sign=t["sign"], gold_mark=t.get("gold_mark"))
            # --- what was written
            out = mapping.get(t["i"]) if tash_text is not None else None
            row["written_word"] = out
            if out is not None:
                row["mark"], row["tanwin"] = case_mark(out, t["suffix_len"])
            # --- what the i'rab says
            if ilist is not None:
                x = ilist[j] if isinstance(ilist[j], dict) else {}
                row["echo_ok"] = strip(str(x.get("word", ""))) == t["word"]
                row["role"] = canon_role(x.get("role"))
                row["case"] = CASES.get(canon_case(x.get("case")))
                row["sign"] = SIGNS.get(canon_sign(x.get("sign")))
                if row["role"] != x.get("role"):
                    row["role_raw"] = x.get("role")
                row["role_ok"] = row["role"] in t["roles"]
                row["case_ok"] = row["case"] == t["case"]
                row["sign_ok"] = row["sign"] == t["sign"]
                row["irab_ok"] = row["case_ok"] and row["sign_ok"]
                row["coherent"] = row["sign"] in COHERENT.get(row["case"], set())
                row["role_case_coherent"] = row["case"] in ROLE_CASES.get(row["role"], {row["case"]})
            # --- haraka-type targets: mark vs gold, mark vs own i'rab
            if t["sign_type"] == "haraka" and out is not None:
                wasl = t["before_wasl"]
                m = row["mark"]
                row["mark_ok"] = (m == t["gold_mark"]) or (wasl and t["sign"] == "sukun" and m in ("sukun", "kasra"))
                row["tanwin_ok"] = row["mark_ok"] and (t.get("tanwin_any") or row["tanwin"] == t["gold_tanwin"])
                if ilist is not None:
                    s, c = row["sign"], row["case"]
                    if m in ("none", "multi"):
                        row["sign_level"] = row["case_level"] = "unmarked"
                    else:
                        if s not in HARAKA:
                            row["sign_level"] = "sign_not_a_vowel"
                        elif m == s or (wasl and s == "sukun" and m == "kasra"):
                            row["sign_level"] = "consistent"
                        else:
                            row["sign_level"] = "contradiction"
                        exp = EXPECTED_MARK[t["morph"]].get(c)
                        if exp is None:
                            row["case_level"] = "case_impossible"
                        elif m == exp or (wasl and exp == "sukun" and m == "kasra"):
                            row["case_level"] = "consistent"
                        else:
                            row["case_level"] = "contradiction"
            trows.append(row)
    return trows, sent


def summarize(trows, sent):
    S = {}
    hk = [r for r in trows if r["sign_type"] == "haraka"]
    hk_w = [r for r in hk if "mark_ok" in r]
    S["n_targets"] = len(trows)
    S["n_haraka_targets"] = len(hk)
    S["case_ending_acc"] = (sum(r["mark_ok"] for r in hk_w), len(hk_w))
    nf = [r for r in hk_w if not r["final"]]
    fi = [r for r in hk_w if r["final"]]
    S["case_ending_acc_nonfinal"] = (sum(r["mark_ok"] for r in nf), len(nf))
    S["case_ending_acc_final"] = (sum(r["mark_ok"] for r in fi), len(fi))
    S["final_pausal_or_bare"] = (sum(r["mark"] in ("sukun", "none") and r["gold_mark"] != "sukun" for r in fi), len(fi))
    S["tanwin_wrong_given_vowel_right"] = (sum(r["mark_ok"] and not r["tanwin_ok"] for r in hk_w),
                                           sum(r["mark_ok"] for r in hk_w))
    ir = [r for r in trows if "case" in r]
    for k in ("role_ok", "case_ok", "sign_ok", "irab_ok", "coherent", "role_case_coherent", "echo_ok"):
        S["irab_" + k] = (sum(r[k] for r in ir), len(ir))
    both = [r for r in hk if "sign_level" in r]
    for lvl in ("sign_level", "case_level"):
        c = Counter(r[lvl] for r in both)
        S[lvl + "_counts"] = dict(c)
        comparable = c["consistent"] + c["contradiction"]
        S[lvl + "_consistency"] = (c["consistent"], comparable)
        S[lvl + "_consistency_all"] = (c["consistent"], len(both))  # everything not cleanly consistent counts against
    marked = [r for r in both if r["sign_level"] != "unmarked"]
    S["two_by_two"] = dict(Counter(
        ("harakat_right" if r["mark_ok"] else "harakat_wrong") + " / " + ("irab_right" if r["irab_ok"] else "irab_wrong")
        for r in marked))
    dis = [r for r in marked if r["case_level"] != "consistent"]
    S["when_they_disagree"] = dict(Counter(
        "harakat right, irab wrong" if (r["mark_ok"] and not r["irab_ok"]) else
        "irab right, harakat wrong" if (r["irab_ok"] and not r["mark_ok"]) else
        "both wrong" if (not r["irab_ok"] and not r["mark_ok"]) else "both right (lenient gold)" for r in dis))
    # skeleton-visible signs (letters, deletions): does the i'rab name the sign that is on the page?
    vis = [r for r in ir if r["sign_type"] in ("letter", "hadhf")]
    S["visible_sign_named_correctly"] = (sum(r["sign_ok"] for r in vis), len(vis))
    by = defaultdict(lambda: Counter())
    for r in marked:
        by[r["tag"]]["n"] += 1
        by[r["tag"]]["contradiction"] += r["case_level"] != "consistent"
        by[r["tag"]]["mark_wrong"] += not r["mark_ok"]
        by[r["tag"]]["irab_wrong"] += not r["irab_ok"]
    S["by_construction"] = {k: dict(v) for k, v in sorted(by.items(), key=lambda kv: -kv[1]["n"])}
    if sent["letters"]:
        S["DER"] = sent["letter_err"] / sent["letters"]
        S["DER_no_case_endings"] = sent["letter_err_nce"] / max(1, sent["letters_nce"])
        S["WER"] = sent["word_err"] / sent["aligned_words"]
        S["WER_no_case_endings"] = sent["word_err_nce"] / sent["aligned_words"]
    S["sentence_stats"] = dict(sent)
    return S


BRIEF = False


def follow_analysis(ind_rows, ex_rows):
    """Explain-first: where the model's own i'rab was wrong, did the tashkeel written right after it
    follow the stated (wrong) case, or keep the mark it writes when asked cold?"""
    key = lambda r: (r["id"], r["word"])
    ind = {key(r): r for r in ind_rows}
    out = Counter()
    for r in ex_rows:
        b = ind.get(key(r))
        if r["sign_type"] != "haraka" or "mark" not in r or "case" not in r or b is None or "mark" not in b:
            continue
        out["targets"] += 1
        out["mark_changed_vs_cold"] += r["mark"] != b["mark"]
        if not r["irab_ok"]:
            out["irab_wrong"] += 1
            out["irab_wrong_and_tashkeel_followed_it"] += r["case_level"] == "consistent"
            out["irab_wrong_and_tashkeel_still_correct"] += bool(r["mark_ok"])
    return dict(out)


def show(name, S):
    print(f"\n=== {name} ===")
    st = S["sentence_stats"]
    print(f"sentences {st.get('sentences', 0)} | targets {S['n_targets']} ({S['n_haraka_targets']} vowel-marked) | "
          f"parse fails: tashkeel {st.get('tashkeel_parse_fail', 0)}, irab {st.get('irab_parse_fail', 0)} | "
          f"words changed {st.get('words_changed', 0)}/{st.get('words', 0)}, added {st.get('words_added', 0)}")
    if "DER" in S:
        print(f"DER {100 * S['DER']:.1f}% (no case endings {100 * S['DER_no_case_endings']:.1f}%) | "
              f"WER {100 * S['WER']:.1f}% (no case endings {100 * S['WER_no_case_endings']:.1f}%)   [indicative: one annotator's conventions]")
    print("case-ending accuracy on targets :", pct(*S["case_ending_acc"]))
    print("   non-final words              :", pct(*S["case_ending_acc_nonfinal"]))
    print("   sentence-final words         :", pct(*S["case_ending_acc_final"]),
          "| pausal/bare:", "%d/%d" % S["final_pausal_or_bare"])
    print("   tanwin wrong, vowel right    :", "%d/%d" % S["tanwin_wrong_given_vowel_right"])
    print("i'rab accuracy  role            :", pct(*S["irab_role_ok"]))
    print("                case/mood       :", pct(*S["irab_case_ok"]))
    print("                sign            :", pct(*S["irab_sign_ok"]))
    print("                case+sign       :", pct(*S["irab_irab_ok"]))
    print("   case and sign cohere         :", pct(*S["irab_coherent"]), "| echoed the right word:", "%d/%d" % S["irab_echo_ok"])
    print("   role and case cohere         :", pct(*S["irab_role_case_coherent"]))
    print("   names the visible letter/deletion sign:", "%d/%d" % S["visible_sign_named_correctly"])
    print("CONSISTENCY sign-level          :", pct(*S["sign_level_consistency"]), S["sign_level_counts"])
    print("CONSISTENCY case-level          :", pct(*S["case_level_consistency"]), S["case_level_counts"])
    print("2x2 vs gold                     :", S["two_by_two"])
    print("when harakat and i'rab disagree :", S["when_they_disagree"])
    if BRIEF:
        return
    print("by construction (n, contradictions, mark wrong, i'rab wrong):")
    for k, v in S["by_construction"].items():
        print(f"   {k:13s} n={v['n']:2d}  contra={v.get('contradiction', 0):2d}  mark_wrong={v.get('mark_wrong', 0):2d}  irab_wrong={v.get('irab_wrong', 0):2d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pilot.jsonl")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--csv")
    ap.add_argument("--json")
    ap.add_argument("--list", action="store_true", help="print every case-level disagreement with its evidence")
    ap.add_argument("--brief", action="store_true", help="skip the per-construction table and the paired-baseline block")
    a = ap.parse_args()
    global BRIEF
    BRIEF = a.brief
    items = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    runs = load_runs(a.runs)
    out = {}
    trows, sent = score_pair(items, runs, "tashkeel", "irab")
    out["independent"] = summarize(trows, sent)
    show("independent conversations (tashkeel vs i'rab)", out["independent"])
    ex_ids = {i for i, r in runs.items() if "explain_tashkeel" in r}
    if ex_ids:
        sub = [it for it in items if it["id"] in ex_ids]
        e_rows, e_sent = score_pair(sub, runs, "explain_tashkeel", "irab")
        out["explain_first"] = summarize(e_rows, e_sent)
        show(f"explain-first (i'rab, then tashkeel in one conversation; {len(sub)} sentences)", out["explain_first"])
        b_rows, b_sent = score_pair(sub, runs, "tashkeel", "irab")
        out["independent_same_subset"] = summarize(b_rows, b_sent)
        if not BRIEF:
            show("independent, same subset (the paired baseline for explain-first)", out["independent_same_subset"])
        out["explain_follow"] = follow_analysis(b_rows, e_rows)
        print("\nexplain-first, did the writing follow the stated i'rab?", out["explain_follow"])
        print("   paired case-ending accuracy: cold %s -> after explaining %s" % (
            "%d/%d" % out["independent_same_subset"]["case_ending_acc"], "%d/%d" % out["explain_first"]["case_ending_acc"]))
    if a.list:
        print("\n--- case-level disagreements (independent) ---")
        for r in trows:
            if r.get("case_level") not in (None, "consistent"):
                print(f"{r['id']} {r['word']:10s} wrote {r['written_word']} [{r['mark']}]  said {r['case']}/{r['sign']} ({r['role']})"
                      f"  gold {r['gold_case']}/{r['gold_sign']}  -> {r['case_level']}"
                      f"{'  [final]' if r['final'] else ''}")
    if a.csv:
        keys = sorted({k for r in trows for k in r})
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(trows)
    if a.json:
        json.dump(out, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
