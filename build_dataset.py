"""Pilot dataset: 40 fresh MSA sentences, gold tashkeel, gold i'rab for 121 target words.

Authoring format per sentence: (id, gold_diacritized, [targets]).
Target: (undiacritized word, accepted roles, case, sign, construction, extra flags).
The undiacritized input is derived by stripping the gold, so the two can never drift apart.
"""
import json
import sys
from arabic import strip, tokenize, case_mark, ALIF

# case: marfu / mansub / majrur / majzum
# sign: damma fatha kasra sukun | alif waw ya | thubut_nun hadhf_nun hadhf_illa | muqaddara
R = dict(
    fail=["فاعل"], naib=["نائب فاعل"], mafool=["مفعول به"], mubtada=["مبتدأ"], khabar=["خبر"],
    mudaf=["مضاف إليه"], majrur=["اسم مجرور"], mudaf_or_majrur=["مضاف إليه", "اسم مجرور"],
    ism_kana=["اسم كان وأخواتها"], khabar_kana=["خبر كان وأخواتها"],
    ism_inna=["اسم إن وأخواتها"], khabar_inna=["خبر إن وأخواتها"],
    naat=["نعت"], maatuf=["معطوف"], hal=["حال"], zarf=["ظرف"], munada=["منادى"],
    mudari=["فعل مضارع"],
)

S = [
 ("s01", "قَرَأَ الطَّالِبُ كِتَابَ النَّحْوِ فِي الْمَكْتَبَةِ", [
    ("الطالب", R["fail"], "marfu", "damma", "basic"),
    ("كتاب", R["mafool"], "mansub", "fatha", "idafa"),
    ("النحو", R["mudaf"], "majrur", "kasra", "idafa")]),
 ("s02", "شَرَحَ الدَّرْسَ الْمُعَلِّمُ الْجَدِيدُ لِلطُّلَّابِ", [
    ("الدرس", R["mafool"], "mansub", "fatha", "word_order"),
    ("المعلم", R["fail"], "marfu", "damma", "word_order"),
    ("الجديد", R["naat"], "marfu", "damma", "naat")]),
 ("s03", "إِنَّ الْعِلْمَ نُورٌ يَهْدِي الْإِنْسَانَ", [
    ("العلم", R["ism_inna"], "mansub", "fatha", "inna"),
    ("نور", R["khabar_inna"], "marfu", "damma", "inna"),
    ("الإنسان", R["mafool"], "mansub", "fatha", "basic")]),
 ("s04", "إِنَّ فِي الْحَدِيقَةِ أَشْجَارًا عَالِيَةً", [
    ("الحديقة", R["majrur"], "majrur", "kasra", "jarr"),
    ("أشجارا", R["ism_inna"], "mansub", "fatha", "inna", {"skeleton_visible": True}),
    ("عالية", R["naat"], "mansub", "fatha", "naat")]),
 ("s05", "كَانَ الْجَوُّ بَارِدًا فِي الصَّبَاحِ", [
    ("الجو", R["ism_kana"], "marfu", "damma", "kana"),
    ("باردا", R["khabar_kana"], "mansub", "fatha", "kana", {"skeleton_visible": True}),
    ("الصباح", R["majrur"], "majrur", "kasra", "jarr")]),
 ("s06", "أَصْبَحَتِ الْمَدِينَةُ هَادِئَةً بَعْدَ الْمَطَرِ", [
    ("المدينة", R["ism_kana"], "marfu", "damma", "kana"),
    ("هادئة", R["khabar_kana"], "mansub", "fatha", "kana"),
    ("المطر", R["mudaf_or_majrur"], "majrur", "kasra", "idafa")]),
 ("s07", "كَانَ فِي الْقَرْيَةِ طَبِيبٌ وَاحِدٌ", [
    ("القرية", R["majrur"], "majrur", "kasra", "jarr"),
    ("طبيب", R["ism_kana"] + R["fail"], "marfu", "damma", "kana"),  # كان التامة: طبيب فاعل
    ("واحد", R["naat"], "marfu", "damma", "naat")]),
 ("s08", "لَيْسَتِ الْمُشْكِلَةُ صَعْبَةً كَمَا ظَنَّ الْمُهَنْدِسُ", [
    ("المشكلة", R["ism_kana"], "marfu", "damma", "kana"),
    ("صعبة", R["khabar_kana"], "mansub", "fatha", "kana"),
    ("المهندس", R["fail"], "marfu", "damma", "basic")]),
 ("s09", "سَافَرَ أَحْمَدُ إِلَى مَكَّةَ مَعَ إِبْرَاهِيمَ", [
    ("أحمد", R["fail"], "marfu", "damma", "diptote"),
    ("مكة", R["majrur"], "majrur", "fatha", "diptote"),
    ("إبراهيم", R["mudaf_or_majrur"], "majrur", "fatha", "diptote")]),
 ("s10", "صَلَّى النَّاسُ فِي مَسَاجِدَ كَثِيرَةٍ", [
    ("الناس", R["fail"], "marfu", "damma", "basic"),
    ("مساجد", R["majrur"], "majrur", "fatha", "diptote"),
    ("كثيرة", R["naat"], "majrur", "kasra", "naat")]),
 ("s11", "مَرَرْتُ بِمَسَاجِدِ الْمَدِينَةِ الْقَدِيمَةِ", [
    ("بمساجد", R["majrur"], "majrur", "kasra", "diptote"),
    ("المدينة", R["mudaf"], "majrur", "kasra", "idafa"),
    ("القديمة", R["naat"], "majrur", "kasra", "naat")]),
 ("s12", "جَلَسَ الرَّجُلُ تَحْتَ شَجَرَةٍ خَضْرَاءَ", [
    ("الرجل", R["fail"], "marfu", "damma", "basic"),
    ("شجرة", R["mudaf_or_majrur"], "majrur", "kasra", "idafa"),
    ("خضراء", R["naat"], "majrur", "fatha", "diptote")]),
 ("s13", "كَرَّمَ الْمُدِيرُ الْمُعَلِّمَاتِ الْمُجْتَهِدَاتِ", [
    ("المدير", R["fail"], "marfu", "damma", "basic"),
    ("المعلمات", R["mafool"], "mansub", "kasra", "sound_fem_pl"),
    ("المجتهدات", R["naat"], "mansub", "kasra", "sound_fem_pl")]),
 ("s14", "إِنَّ الطَّالِبَاتِ مُجْتَهِدَاتٌ فِي دِرَاسَتِهِنَّ", [
    ("الطالبات", R["ism_inna"], "mansub", "kasra", "sound_fem_pl"),
    ("مجتهدات", R["khabar_inna"], "marfu", "damma", "inna"),
    ("دراستهن", R["majrur"], "majrur", "kasra", "jarr", {"suffix_len": 2})]),
 ("s15", "اشْتَرَى الْوَالِدَانِ هَدِيَّتَيْنِ لِلطِّفْلَيْنِ", [
    ("الوالدان", R["fail"], "marfu", "alif", "letter_sign"),
    ("هديتين", R["mafool"], "mansub", "ya", "letter_sign"),
    ("للطفلين", R["majrur"], "majrur", "ya", "letter_sign")]),
 ("s16", "يَحْتَرِمُ الْمُوَاطِنُونَ الْمُهَنْدِسِينَ الْمُخْلِصِينَ", [
    ("يحترم", R["mudari"], "marfu", "damma", "verb_mood"),
    ("المواطنون", R["fail"], "marfu", "waw", "letter_sign"),
    ("المهندسين", R["mafool"], "mansub", "ya", "letter_sign")]),
 ("s17", "زَارَ أَبُو خَالِدٍ أَخَاهُ فِي بَيْتِ أَبِيهِ", [
    ("أبو", R["fail"], "marfu", "waw", "letter_sign"),
    ("خالد", R["mudaf"], "majrur", "kasra", "idafa"),
    ("أخاه", R["mafool"], "mansub", "alif", "letter_sign"),
    ("أبيه", R["mudaf"], "majrur", "ya", "letter_sign")]),
 ("s18", "لَمْ يَحْضُرْ مُدِيرُ الشَّرِكَةِ الِاجْتِمَاعَ", [
    ("يحضر", R["mudari"], "majzum", "sukun", "verb_mood"),
    ("مدير", R["fail"], "marfu", "damma", "idafa"),
    ("الشركة", R["mudaf"], "majrur", "kasra", "idafa")]),
 ("s19", "لَمْ يَفْهَمِ التِّلْمِيذُ السُّؤَالَ", [
    ("يفهم", R["mudari"], "majzum", "sukun", "verb_mood", {"before_wasl": True}),
    ("التلميذ", R["fail"], "marfu", "damma", "basic"),
    ("السؤال", R["mafool"], "mansub", "fatha", "basic")]),
 ("s20", "لَمْ يَنْسَ الْمُسَافِرُ جَوَازَ السَّفَرِ", [
    ("ينس", R["mudari"], "majzum", "hadhf_illa", "verb_mood"),
    ("المسافر", R["fail"], "marfu", "damma", "basic"),
    ("جواز", R["mafool"], "mansub", "fatha", "idafa")]),
 ("s21", "الطُّلَّابُ لَنْ يَتْرُكُوا الْقِرَاءَةَ", [
    ("الطلاب", R["mubtada"], "marfu", "damma", "basic"),
    ("يتركوا", R["mudari"], "mansub", "hadhf_nun", "verb_mood"),
    ("القراءة", R["mafool"], "mansub", "fatha", "basic")]),
 ("s22", "يُرِيدُ الْمُدِيرُ أَنْ يُنَاقِشَ الْخُطَّةَ الْجَدِيدَةَ", [
    ("يريد", R["mudari"], "marfu", "damma", "verb_mood"),
    ("يناقش", R["mudari"], "mansub", "fatha", "verb_mood"),
    ("الخطة", R["mafool"], "mansub", "fatha", "basic")]),
 ("s23", "لَنْ يُسَافِرَ الْوَفْدُ قَبْلَ نِهَايَةِ الْأُسْبُوعِ", [
    ("يسافر", R["mudari"], "mansub", "fatha", "verb_mood"),
    ("الوفد", R["fail"], "marfu", "damma", "basic"),
    ("نهاية", R["mudaf_or_majrur"], "majrur", "kasra", "idafa")]),
 ("s24", "تُعَدُّ الْقَاهِرَةُ أَكْبَرَ مُدُنِ إِفْرِيقِيَا", [
    ("القاهرة", R["naib"], "marfu", "damma", "passive"),
    ("أكبر", R["mafool"], "mansub", "fatha", "passive"),
    ("مدن", R["mudaf"], "majrur", "kasra", "idafa")]),
 ("s25", "دَخَلَتِ الْمُعَلِّمَةُ الْفَصْلَ مُبْتَسِمَةً", [
    ("المعلمة", R["fail"], "marfu", "damma", "basic"),
    ("الفصل", R["mafool"] + R["zarf"], "mansub", "fatha", "basic"),  # دخل + مكان: مفعول به على التوسع أو ظرف
    ("مبتسمة", R["hal"], "mansub", "fatha", "hal")]),
 ("s26", "قَرَأَتْ سَلْمَى ثَلَاثَ رِوَايَاتٍ فِي الْعُطْلَةِ", [
    ("ثلاث", R["mafool"], "mansub", "fatha", "number"),
    ("روايات", R["mudaf"], "majrur", "kasra", "number"),
    ("العطلة", R["majrur"], "majrur", "kasra", "jarr")]),
 ("s27", "مُدِيرُ مَدْرَسَةِ الْقَرْيَةِ رَجُلٌ كَرِيمٌ", [
    ("مدير", R["mubtada"], "marfu", "damma", "idafa"),
    ("مدرسة", R["mudaf"], "majrur", "kasra", "idafa"),
    ("رجل", R["khabar"], "marfu", "damma", "basic")]),
 ("s28", "نَافِذَةُ الْبَيْتِ الْكَبِيرِ مَفْتُوحَةٌ", [
    ("البيت", R["mudaf"], "majrur", "kasra", "idafa"),
    ("الكبير", R["naat"], "majrur", "kasra", "naat"),
    ("مفتوحة", R["khabar"], "marfu", "damma", "basic")]),
 ("s29", "سَيَّارَةُ الْمُدِيرِ الْجَدِيدَةُ سَرِيعَةٌ", [
    ("المدير", R["mudaf"], "majrur", "kasra", "idafa"),
    ("الجديدة", R["naat"], "marfu", "damma", "naat"),
    ("سريعة", R["khabar"], "marfu", "damma", "basic")]),
 ("s30", "زَارَ الْوَزِيرُ الْمَدْرَسَةَ وَالْمُسْتَشْفَى وَالْمَكْتَبَةَ", [
    ("المدرسة", R["mafool"], "mansub", "fatha", "basic"),
    ("والمستشفى", R["maatuf"], "mansub", "muqaddara", "taqdiri"),
    ("والمكتبة", R["maatuf"], "mansub", "fatha", "atf")]),
 ("s31", "لَا يَعْرِفُ الْغَرِيبُ طَرِيقَ الْمَحَطَّةِ", [
    ("يعرف", R["mudari"], "marfu", "damma", "verb_mood"),
    ("طريق", R["mafool"], "mansub", "fatha", "idafa"),
    ("المحطة", R["mudaf"], "majrur", "kasra", "idafa")]),
 ("s32", "إِنْ تَجْتَهِدْ فِي عَمَلِكَ تَنْجَحْ فِي حَيَاتِكَ", [
    ("تجتهد", R["mudari"], "majzum", "sukun", "verb_mood"),
    ("عملك", R["majrur"], "majrur", "kasra", "jarr", {"suffix_len": 1}),
    ("تنجح", R["mudari"], "majzum", "sukun", "verb_mood")]),
 ("s33", "يَا طَالِبَ الْعِلْمِ احْتَرِمْ مُعَلِّمَكَ", [
    ("طالب", R["munada"], "mansub", "fatha", "munada"),
    ("العلم", R["mudaf"], "majrur", "kasra", "idafa"),
    ("معلمك", R["mafool"], "mansub", "fatha", "basic", {"suffix_len": 1})]),
 ("s34", "جَلَسَ الضَّيْفُ أَمَامَ الْمُدِيرِ سَاعَةً كَامِلَةً", [
    ("المدير", R["mudaf_or_majrur"], "majrur", "kasra", "idafa"),
    ("ساعة", R["zarf"], "mansub", "fatha", "zarf"),
    ("كاملة", R["naat"], "mansub", "fatha", "naat")]),
 ("s35", "لَعَلَّ الطَّبِيبَ الَّذِي زَارَنَا أَمْسِ مَشْغُولٌ الْيَوْمَ", [
    ("الطبيب", R["ism_inna"], "mansub", "fatha", "inna"),
    ("مشغول", R["khabar_inna"], "marfu", "damma", "inna"),
    ("اليوم", R["zarf"], "mansub", "fatha", "zarf")]),
 ("s36", "ظَلَّتِ الْأُمُّ سَاهِرَةً بِجَانِبِ طِفْلِهَا الْمَرِيضِ", [
    ("الأم", R["ism_kana"], "marfu", "damma", "kana"),
    ("ساهرة", R["khabar_kana"], "mansub", "fatha", "kana"),
    ("المريض", R["naat"], "majrur", "kasra", "naat")]),
 ("s37", "سَمِعَ الطُّلَّابُ أَنَّ الِامْتِحَانَ قَرِيبٌ جِدًّا", [
    ("الطلاب", R["fail"], "marfu", "damma", "basic"),
    ("الامتحان", R["ism_inna"], "mansub", "fatha", "inna"),
    ("قريب", R["khabar_inna"], "marfu", "damma", "inna")]),
 ("s38", "عَلَى الطَّاوِلَةِ كِتَابٌ قَدِيمٌ", [
    ("الطاولة", R["majrur"], "majrur", "kasra", "jarr"),
    ("كتاب", R["mubtada"], "marfu", "damma", "basic"),
    ("قديم", R["naat"], "marfu", "damma", "naat")]),
 ("s39", "أَعْطَى الْمُعَلِّمُ الطَّالِبَ جَائِزَةً ثَمِينَةً", [
    ("المعلم", R["fail"], "marfu", "damma", "basic"),
    ("الطالب", R["mafool"], "mansub", "fatha", "basic"),
    ("جائزة", R["mafool"], "mansub", "fatha", "basic")]),
 ("s40", "الْأَطْفَالُ يَلْعَبُونَ فِي الْحَدِيقَةِ", [
    ("الأطفال", R["mubtada"], "marfu", "damma", "basic"),
    ("يلعبون", R["mudari"], "marfu", "thubut_nun", "verb_mood"),
    ("الحديقة", R["majrur"], "majrur", "kasra", "jarr")]),
]

HARAKA = {"damma", "fatha", "kasra", "sukun"}
LETTER = {"alif", "waw", "ya"}
COHERENT = {  # which signs can go with which case/mood at all
    "marfu": {"damma", "alif", "waw", "thubut_nun", "muqaddara"},
    "mansub": {"fatha", "kasra", "alif", "ya", "hadhf_nun", "muqaddara"},
    "majrur": {"kasra", "fatha", "ya", "muqaddara"},
    "majzum": {"sukun", "hadhf_nun", "hadhf_illa"},
}


# how the word inflects *in this sentence* (a diptote under idafa or with al- inflects regularly)
DIPTOTE_HERE = {"أحمد", "مكة", "إبراهيم", "مساجد", "خضراء"}
SFP = {"المعلمات", "المجتهدات", "الطالبات", "مجتهدات", "روايات"}
EXPECTED_MARK = {  # the mark each case/mood shows on this kind of word; None = case impossible for it
    "regular": {"marfu": "damma", "mansub": "fatha", "majrur": "kasra", "majzum": None},
    "diptote": {"marfu": "damma", "mansub": "fatha", "majrur": "fatha", "majzum": None},
    "sfp": {"marfu": "damma", "mansub": "kasra", "majrur": "kasra", "majzum": None},
    "verb": {"marfu": "damma", "mansub": "fatha", "majzum": "sukun", "majrur": None},
}


def sign_type(sign):
    return "haraka" if sign in HARAKA else "letter" if sign in LETTER else "taqdiri" if sign == "muqaddara" else "hadhf"


def build():
    items, problems = [], []
    for sid, gold, targets in S:
        gwords = tokenize(gold)
        words = [strip(w) for w in gwords]
        tlist = []
        for t in targets:
            word, roles, case, sign, tag = t[:5]
            extra = t[5] if len(t) > 5 else {}
            hits = [i for i, w in enumerate(words) if w == word]
            if len(hits) != 1:
                problems.append(f"{sid}: target {word} found {len(hits)} times")
                continue
            i = hits[0]
            st = sign_type(sign)
            if sign not in COHERENT[case]:
                problems.append(f"{sid}: {word} gold case {case} with sign {sign}")
            morph = ("verb" if roles == R["mudari"] else "diptote" if word in DIPTOTE_HERE
                     else "sfp" if word in SFP else "regular")
            entry = dict(i=i, word=word, roles=roles, case=case, sign=sign, sign_type=st, tag=tag, morph=morph,
                         final=(i == len(words) - 1), suffix_len=extra.get("suffix_len", 0),
                         skeleton_visible=extra.get("skeleton_visible", False),
                         before_wasl=extra.get("before_wasl", False))
            if st == "haraka":
                vowel, tan = case_mark(gwords[i], entry["suffix_len"])
                entry["gold_mark"], entry["gold_tanwin"] = vowel, tan
                ok = {sign} | ({"kasra"} if (sign == "sukun" and entry["before_wasl"]) else set())
                if EXPECTED_MARK[morph][case] != sign:
                    problems.append(f"{sid}: {word} morph {morph} + case {case} expects {EXPECTED_MARK[morph][case]}, gold sign {sign}")
                if vowel not in ok:
                    problems.append(f"{sid}: {word} gold sign {sign} but gold tashkeel writes {vowel} ({gwords[i]})")
            tlist.append(entry)
        items.append(dict(id=sid, text=" ".join(words), gold=" ".join(gwords), targets=tlist))
    return items, problems


if __name__ == "__main__":
    items, problems = build()
    out = sys.argv[1] if len(sys.argv) > 1 else "pilot.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    n = sum(len(it["targets"]) for it in items)
    by = {}
    for it in items:
        for t in it["targets"]:
            by[t["sign_type"]] = by.get(t["sign_type"], 0) + 1
    print(f"{len(items)} sentences, {n} targets, by sign type: {by}")
    print("final-word targets:", sum(t["final"] for it in items for t in it["targets"]))
    for p in problems:
        print("PROBLEM:", p)
    print("gold self-check:", "clean" if not problems else f"{len(problems)} problem(s)")
