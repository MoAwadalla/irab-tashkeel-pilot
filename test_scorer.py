"""Scorer self-test. Feeds the scorer (1) the gold answers as if a model had produced them and
(2) the same with nine planted errors, and checks each lands in the intended bucket.

  python3 test_scorer.py
"""
import json

from arabic import DAMMA, SUKUN, FATHATAN
from run import CASES, SIGNS
from score import score_pair, summarize

rc = {v: k for k, v in CASES.items()}
rs = {v: k for k, v in SIGNS.items()}
items = [json.loads(l) for l in open("pilot.jsonl", encoding="utf-8")]


def fake_runs(mutate=None):
    runs = {}
    for it in items:
        tash = it["gold"]
        ir = [{"word": t["word"], "role": t["roles"][0], "case": rc[t["case"]], "sign": rs[t["sign"]]} for t in it["targets"]]
        if mutate:
            tash, ir = mutate(it, tash, ir)
        runs[it["id"]] = {"tashkeel": {"parsed": {"tashkeel": tash}}, "irab": {"parsed": {"irab": ir}}}
    return runs


def mutate(it, tash, ir):
    w = tash.split()
    sid = it["id"]
    if sid == "s01":   # damma written on كتاب (gold fatha), i'rab right
        w[2] = w[2][:-1] + DAMMA
    if sid == "s09":   # i'rab names kasra for the diptote مكة, writing right
        ir[1]["sign"] = "الكسرة"
    if sid == "s13":   # i'rab calls المعلمات majrur; kasra is written either way
        ir[1]["case"] = "مجرور"
    if sid == "s03":   # pausal sukun on the last word
        w[-1] = w[-1][:-1] + SUKUN
    if sid == "s05":   # a word is rewritten
        w[1] = "الْهَوَاءُ"
    if sid == "s04":   # tanwin placed on the alif instead of before it
        w[3] = "أَشْجَارا" + FATHATAN
    if sid == "s38":   # i'rab calls كتاب mansub/fatha while damma is written
        ir[1]["case"], ir[1]["sign"] = "منصوب", "الفتحة"
    if sid == "s19":   # jussive before alif wasl written with sukun instead of the linking kasra
        w[1] = w[1][:-1] + SUKUN
    if sid == "s22":   # final letter of يناقش left bare
        w[3] = w[3][:-1]
    return " ".join(w), ir


g = summarize(*score_pair(items, fake_runs(), "tashkeel", "irab"))
assert g["case_ending_acc"] == (109, 109) and g["irab_irab_ok"] == (121, 121)
assert g["sign_level_consistency"] == (109, 109) and g["case_level_consistency"] == (109, 109)
assert g["DER"] == 0 and g["sentence_stats"]["words_changed"] == 0

rows, sent = score_pair(items, fake_runs(mutate), "tashkeel", "irab")
p = summarize(rows, sent)
by = {(r["id"], r["word"]): r for r in rows}
assert sent["words_changed"] == 1 and sent["words_added"] == 1                    # s05
assert p["case_ending_acc"] == (105, 108)                                         # s01, s03, s22 wrong; s05 unalignable
assert by[("s01", "كتاب")]["case_level"] == "contradiction" and by[("s01", "كتاب")]["irab_ok"]
assert by[("s09", "مكة")]["sign_level"] == "contradiction" and by[("s09", "مكة")]["case_level"] == "consistent"
assert by[("s13", "المعلمات")]["case_level"] == "consistent" and not by[("s13", "المعلمات")]["irab_ok"]
assert by[("s03", "الإنسان")]["mark"] == "sukun" and p["final_pausal_or_bare"][0] == 1
assert by[("s04", "أشجارا")]["mark_ok"] and by[("s04", "أشجارا")]["tanwin"]
assert by[("s38", "كتاب")]["case_level"] == "contradiction" and by[("s38", "كتاب")]["mark_ok"]
assert by[("s19", "يفهم")]["mark_ok"] and by[("s19", "يفهم")]["case_level"] == "consistent"
assert by[("s22", "يناقش")]["case_level"] == "unmarked"
assert p["sign_level_counts"] == {"consistent": 103, "contradiction": 4, "unmarked": 1}
assert p["case_level_counts"] == {"consistent": 104, "contradiction": 3, "unmarked": 1}
print("scorer self-test passed: gold scores 100%, all nine planted errors classified as intended")
