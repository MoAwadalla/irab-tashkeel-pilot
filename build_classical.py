"""Classical prose split: 16 sentences from two lesser-known books in the Shamela library
(Usama ibn Munqidh, al-I'tibar; Ibn Jubayr, al-Rihla). Shamela's text is essentially unvowelled, so the
gold here is hand-drafted (Claude) and covers the target words only: each sentence is stored with just
its targets vowelled. DER/WER are skipped for these items. NEEDS REVIEW by someone trained in nahw.

  python3 -I build_classical.py classical.jsonl
"""
import json
import sys

from arabic import strip, tokenize, case_mark
from build_dataset import R, EXPECTED_MARK, COHERENT, sign_type

R = dict(R, badal=["بدل", "نعت"], tamyiz=["تمييز"], mubtada_or_khabar=["مبتدأ", "خبر"],
         ism_kana_or_mubtada=["اسم كان وأخواتها", "مبتدأ"])

# (id, source, sentence with ONLY the targets vowelled, [(bare word, roles, case, sign, morph, tag, extra)])
S = [
 ("c01", "الاعتبار ص59", "فاجتاز جُمْعَةُ النُّمَيْرِيُّ بواحد منهم فخطا إليه وضربه على رأسه وعلى رأسه قَلَنْسُوَةٌ فقطعها وشق جَبْهَتَهُ", [
    ("جمعة", R["fail"], "marfu", "damma", "diptote", "diptote"),
    ("النميري", R["naat"], "marfu", "damma", "regular", "naat"),
    ("قلنسوة", R["mubtada"], "marfu", "damma", "regular", "fronted_khabar"),
    ("جبهته", R["mafool"], "mansub", "fatha", "regular", "basic", {"suffix_len": 1})]),
 ("c02", "الاعتبار ص59", "فقلت له يا أَبَا مَحْمُودٍ", [
    ("أبا", R["munada"], "mansub", "alif", "regular", "letter_sign"),
    ("محمود", R["mudaf"], "majrur", "kasra", "regular", "idafa")]),
 ("c03", "الاعتبار ص59", "وكان لا يزال على وجهه خِرْقَةٌ سَوْدَاءُ وهو رمد وفي عَيْنَيْهِ عُرُوقٌ حمر", [
    ("خرقة", R["ism_kana_or_mubtada"], "marfu", "damma", "regular", "kana"),
    ("سوداء", R["naat"], "marfu", "damma", "diptote", "diptote"),
    ("عينيه", R["majrur"], "majrur", "ya", "regular", "letter_sign"),
    ("عروق", R["mubtada"], "marfu", "damma", "regular", "fronted_khabar")]),
 ("c04", "الاعتبار ص59", "فلما أصابه ذلك الْجُرْحُ وخرج منه الدَّمُ الْكَثِيرُ زال ما كان يشكوه من عينيه", [
    ("الجرح", R["badal"], "marfu", "damma", "regular", "badal"),
    ("الدم", R["fail"], "marfu", "damma", "regular", "word_order"),
    ("الكثير", R["naat"], "marfu", "damma", "regular", "naat")]),
 ("c05", "الاعتبار ص59", "ولم يَعُدْ يَنَالُهُ منهما رَمَدٌ ولا ألم", [
    ("يعد", R["mudari"], "majzum", "sukun", "verb", "verb_mood"),
    ("يناله", R["mudari"], "marfu", "damma", "verb", "verb_mood", {"suffix_len": 1}),
    ("رمد", R["fail"], "marfu", "damma", "regular", "word_order")]),
 ("c06", "الاعتبار ص59", "فجاءني ابْنُ عمي ذَخِيرَةُ الدَّوْلَةِ أَبُو القنا خطام", [
    ("ابن", R["fail"], "marfu", "damma", "regular", "basic"),
    ("ذخيرة", R["badal"], "marfu", "damma", "regular", "badal"),
    ("الدولة", R["mudaf"], "majrur", "kasra", "regular", "idafa"),
    ("أبو", R["badal"], "marfu", "waw", "regular", "letter_sign")]),
 ("c07", "الاعتبار ص59", "قلت لِلْغُلَامِ قدم له الْحِصَانَ الْأَحْمَرَ", [
    ("للغلام", R["majrur"], "majrur", "kasra", "regular", "jarr"),
    ("الحصان", R["mafool"], "mansub", "fatha", "regular", "basic"),
    ("الأحمر", R["naat"], "mansub", "fatha", "regular", "naat")]),
 ("c08", "الاعتبار ص59", "فَسَاعَةَ ما استوى في سَرْجِهِ حمل على الإفرنج وَحْدَهُ", [
    ("فساعة", R["zarf"], "mansub", "fatha", "regular", "zarf"),
    ("سرجه", R["majrur"], "majrur", "kasra", "regular", "jarr", {"suffix_len": 1}),
    ("وحده", R["hal"], "mansub", "fatha", "regular", "hal", {"suffix_len": 1})]),
 ("c09", "الاعتبار ص59", "وعليه زَرَدِيَّةٌ حَصِينَةٌ ما تَعْمَلُ رِمَاحُهُمْ فيها", [
    ("زردية", R["mubtada"], "marfu", "damma", "regular", "fronted_khabar"),
    ("حصينة", R["naat"], "marfu", "damma", "regular", "naat"),
    ("تعمل", R["mudari"], "marfu", "damma", "verb", "verb_mood"),
    ("رماحهم", R["fail"], "marfu", "damma", "regular", "word_order", {"suffix_len": 2})]),
 ("c10", "رحلة ابن جبير ص43", "ومن أَعْجَبِ أَمْرِ هذه الجلاب أن شُرُعَهَا مَنْسُوجَةٌ من خوص شجر المقل", [
    ("أعجب", R["majrur"], "majrur", "kasra", "regular", "diptote_in_idafa"),
    ("أمر", R["mudaf"], "majrur", "kasra", "regular", "idafa"),
    ("شرعها", R["ism_inna"], "mansub", "fatha", "regular", "inna", {"suffix_len": 2}),
    ("منسوجة", R["khabar_inna"], "marfu", "damma", "regular", "inna")]),
 ("c11", "رحلة ابن جبير ص43", "يَحْمِلُ أَهْلَهَا على ذلك الْحِرْصُ وَالرَّغْبَةُ في الكراء", [
    ("يحمل", R["mudari"], "marfu", "damma", "verb", "verb_mood"),
    ("أهلها", R["mafool"], "mansub", "fatha", "regular", "word_order", {"suffix_len": 2}),
    ("الحرص", R["fail"], "marfu", "damma", "regular", "word_order"),
    ("والرغبة", R["maatuf"], "marfu", "damma", "regular", "atf")]),
 ("c12", "رحلة ابن جبير ص43", "فَأَحَقُّ بلاد الله بحسبة يكون السَّيْفُ دِرَّتَهَا هذه الْبَلْدَةُ", [
    ("فأحق", R["mubtada_or_khabar"], "marfu", "damma", "regular", "fronted_khabar"),
    ("السيف", R["ism_kana"], "marfu", "damma", "regular", "kana"),
    ("درتها", R["khabar_kana"], "mansub", "fatha", "regular", "kana", {"suffix_len": 2}),
    ("البلدة", R["badal"], "marfu", "damma", "regular", "badal")]),
 ("c13", "رحلة ابن جبير ص43", "وَأَهْلُهَا السَّاكِنُونَ بها من قَبِيلِ السودان يُعْرَفُونَ بالبجاة", [
    ("وأهلها", R["mubtada"], "marfu", "damma", "regular", "basic", {"suffix_len": 2}),
    ("الساكنون", R["naat"], "marfu", "waw", "regular", "letter_sign"),
    ("قبيل", R["majrur"], "majrur", "kasra", "regular", "jarr"),
    ("يعرفون", R["mudari"], "marfu", "thubut_nun", "verb", "verb_mood")]),
 ("c14", "رحلة ابن جبير ص43", "ويمكن أن يَجِدَ مَرْكَبًا من الروم يُقْلِعُ إلى سَبْتَةَ", [
    ("يجد", R["mudari"], "mansub", "fatha", "verb", "verb_mood"),
    ("مركبا", R["mafool"], "mansub", "fatha", "regular", "basic", {"skeleton_visible": True}),
    ("يقلع", R["mudari"], "marfu", "damma", "verb", "verb_mood"),
    ("سبتة", R["majrur"], "majrur", "fatha", "diptote", "diptote")]),
 ("c15", "رحلة ابن جبير ص43", "وإن طال طَرِيقُهُ بهذا التَّحْلِيقِ فَيَهُونُ لما يلقى بعيذاب", [
    ("طريقه", R["fail"], "marfu", "damma", "regular", "basic", {"suffix_len": 1}),
    ("التحليق", R["badal"], "majrur", "kasra", "regular", "badal"),
    ("فيهون", R["mudari"], "marfu", "damma", "verb", "verb_mood")]),
 ("c16", "رحلة ابن جبير ص43", "وهذه الْفِرْقَةُ من السودان الْمَذْكُورِينَ فِرْقَةٌ أَضَلُّ من الأنعام سَبِيلًا وأقل عقولا", [
    ("الفرقة", R["badal"], "marfu", "damma", "regular", "badal"),
    ("المذكورين", R["naat"], "majrur", "ya", "regular", "letter_sign"),
    ("فرقة", R["khabar"], "marfu", "damma", "regular", "basic"),
    ("أضل", R["naat"], "marfu", "damma", "diptote", "diptote"),
    ("سبيلا", R["tamyiz"], "mansub", "fatha", "regular", "tamyiz", {"skeleton_visible": True})]),
]


def build():
    items, problems = [], []
    for sid, src, gold, targets in S:
        gwords = tokenize(gold)
        words = [strip(w) for w in gwords]
        tl = []
        for t in targets:
            word, roles, case, sign, morph, tag = t[:6]
            extra = t[6] if len(t) > 6 else {}
            hits = [i for i, w in enumerate(words) if w == word]
            if len(hits) != 1:
                problems.append(f"{sid}: {word} found {len(hits)}x")
                continue
            i = hits[0]
            st = sign_type(sign)
            if sign not in COHERENT[case]:
                problems.append(f"{sid}: {word} {case}/{sign} incoherent")
            e = dict(i=i, word=word, roles=roles, case=case, sign=sign, sign_type=st, tag=tag, morph=morph,
                     final=(i == len(words) - 1), suffix_len=extra.get("suffix_len", 0),
                     skeleton_visible=extra.get("skeleton_visible", False), before_wasl=False)
            if st == "haraka":
                v, tan = case_mark(gwords[i], e["suffix_len"])
                e["gold_mark"], e["gold_tanwin"] = v, tan
                if EXPECTED_MARK[morph].get(case) != sign:
                    problems.append(f"{sid}: {word} {morph}+{case} expects {EXPECTED_MARK[morph].get(case)}, got {sign}")
                if v != sign:
                    problems.append(f"{sid}: {word} sign {sign} but vowelled {v} ({gwords[i]})")
            tl.append(e)
        items.append(dict(id=sid, text=" ".join(words), gold=" ".join(gwords), gold_partial=True, source=src, targets=tl))
    return items, problems


if __name__ == "__main__":
    items, problems = build()
    with open(sys.argv[1] if len(sys.argv) > 1 else "classical.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    n = sum(len(it["targets"]) for it in items)
    print(f"{len(items)} sentences, {n} targets ({sum(t['sign_type'] == 'haraka' for it in items for t in it['targets'])} vowel-marked)")
    for p in problems:
        print("PROBLEM:", p)
    print("gold self-check:", "clean" if not problems else f"{len(problems)} problem(s)")
