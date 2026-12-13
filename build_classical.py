"""Classical prose split, from lesser-known books in the Shamela library. Shamela's text is essentially
unvowelled, so the gold is hand-drafted (Claude) and covers the target words only: each sentence is stored
with just its targets vowelled. DER/WER are skipped for these items. NEEDS REVIEW by someone trained in nahw.

  pilot  (c01-c16): al-I'tibar (Usama ibn Munqidh) and Ibn Jubayr's Rihla, picked by hand in round 2.
  batch1 (c17-c39): six more books, pages drawn at random (seed 20261127, 4 per book, see PAGE_DRAWS);
                    from each page, the first sentences that pass the rules below, in page order.

Sentence rules (batch1 on): 6-22 words of the author's own prose (no verse, Quran, hadith chain, honorific
ligature or editorial bracket); at least 3 targets covering at least 2 cases; every target's i'rab decidable
from the sentence alone (the c11 lesson: no target whose case turns on context outside the sentence); no
target that carries an editor's variant note. Text is the Shamela page minus footnote markers, punctuation
and honorific ligatures; the edition's spelling slips are normalized and listed per sentence in EDITION_FIXES
(dropped or misplaced hamza, final ه for ة, words run together), so each item records how it differs from print.

Second pass (Nov 30): all 39 sentences re-verified on their Shamela pages; c11's الحرص and والرغبة dropped
(out of context they also parse as على ذلك الحرصِ, بدل from ذلك, and both pilot models read it so);
عطف بيان added to the role list and accepted wherever بدل is; منيعٌ in يقال له منيعٌ also accepts خبر.

Third pass (Dec 12): every target re-derived blind and compared (no case or sign changed); two targets
dropped because the unvowelled sentence allows another case: c34 الطعام
(أَشْخَصَ الطعامَ or أُشْخِصَ الطعامُ) and c36 ملك (ملكُ الحيرة as بدل, or ملكَ الحيرة as خبر كان).
Then Qwen3.8 27B was run on the split and each of its disagreements read: c27 وسائر dropped (alone, the
sentence also reads وسائرِ المدن as معطوف on مدائن), and c11 removed whole, since once الحرص can be read as
مجرور its other noun أهلها can be فاعل. The noun after مع and بين accepts اسم مجرور as well as مضاف إليه, as
in the MSA split. 38 sentences, 145 targets.

Fourth pass (Dec 13): internal vowels of every target word re-read. One slip fixed: c24 المُفَجَّع (the poet's
laqab takes a fatha on the jim; the gold had a kasra). The case ending was right, so no score changes.
c36 نائبا also accepts حال, the role it has under the ملكَ reading that got ملك dropped.

Mohamed's review (Dec 13): 51 targets marked صحيح so far (review_verdicts.json). c26 كبيرة and كثيرة dropped: he
could not settle them, and the outside diacritizers split three ways (رفع as خبر, نصب as حال, جر). c37 فراسخ
stays: he was unsure, but it is the مبتدأ مؤخر after a ظرف, the construction of وبينهما حجابٌ (Quran 7:46).
38 sentences, 143 targets.

  python3 build_classical.py classical.jsonl
"""
import json
import sys

from arabic import strip, tokenize, case_mark
from build_dataset import R, EXPECTED_MARK, COHERENT, sign_type

R = dict(R, badal=["بدل", "نعت", "عطف بيان"], tamyiz=["تمييز"], mubtada_or_khabar=["مبتدأ", "خبر"],
         ism_kana_or_mubtada=["اسم كان وأخواتها", "مبتدأ"], naat_or_badal=["نعت", "بدل", "عطف بيان"],
         khabar_or_mubtada=["خبر", "مبتدأ"], maf_mutlaq=["مفعول مطلق"], maf_liajlih=["مفعول لأجله", "حال"],
         mafool_or_zarf=["مفعول به", "ظرف"], naib=["نائب فاعل"],
         # a laqab or kunya after a name is a proper noun, so بدل or عطف بيان but not نعت
         badal_name=["بدل", "عطف بيان"],
         # يقال له منيعٌ: نائب فاعل, or خبر of a dropped مبتدأ (هو منيعٌ), as i'rab books give for يقال له إبراهيم
         naib_or_khabar=["نائب فاعل", "خبر"])

# Shamela (book_id, page_id) behind each source label, for links and re-verification
SOURCE_PAGES = {
    "الاعتبار ص59": (21564, 60), "رحلة ابن جبير ص43": (10883, 40),
    "الإفادة والاعتبار ص26": (37031, 21), "نشوار المحاضرة ج1 ص152": (10275, 180),
    "نشوار المحاضرة ج4 ص104": (10275, 1267), "أحسن التقاسيم ص99": (23696, 100),
    "أحسن التقاسيم ص291": (23696, 292), "تاريخ دمشق لابن القلانسي ج1 ص40": (22799, 64),
    "النوادر السلطانية ص61": (12716, 35), "الفخري ص34": (12400, 29),
}
# batch1 page draws: random.Random(20261127), 4 page_ids per book from its body range; pages that were
# verse, lists or indexes yielded nothing and the next draw was used
PAGE_DRAWS = {10275: [180, 1100, 1267, 2456], 23696: [90, 100, 292, 443], 37031: [21, 23, 24, 31],
              22799: [64, 118, 195, 505], 12716: [35, 98, 119, 314], 12400: [29, 42, 92, 265]}
# how our text differs from the printed edition (besides footnote markers, punctuation and ligatures)
EDITION_FIXES = {
    "c01": "فأجتاز جمعه -> فاجتاز جمعة", "c03": "خرقه -> خرقة", "c07": "للغلامقدم -> للغلام قدم",
    "c08": "أستوىفي -> استوى في", "c09": "زرديه حصينه -> زردية حصينة", "c10": "اعجب -> أعجب",
    "c13": "واهلها -> وأهلها", "c14": "الى -> إلى", "c15": "وان -> وإن", "c16": "واقل -> وأقل",
    "c26": "اجلّ -> أجل",
}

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
    ("ذخيرة", R["badal_name"], "marfu", "damma", "regular", "badal"),
    ("الدولة", R["mudaf"], "majrur", "kasra", "regular", "idafa"),
    ("أبو", R["badal_name"], "marfu", "waw", "regular", "letter_sign")]),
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
 # ---- batch1: pages drawn at random (see PAGE_DRAWS) ----
 ("c17", "الإفادة والاعتبار ص26", "فأخرج إليه الحلبية وَالنَّقَّابِينَ والحجارين وَجَمَاعَةً من عُظَمَاءِ دولته وَأُمَرَاءِ مملكته وأمرهم بهدمه ووكلهم بخرابه", [
    ("والنقابين", R["maatuf"], "mansub", "ya", "regular", "letter_sign"),
    ("وجماعة", R["maatuf"], "mansub", "fatha", "regular", "atf"),
    ("عظماء", R["majrur"], "majrur", "kasra", "regular", "diptote_in_idafa"),
    ("وأمراء", R["maatuf"], "majrur", "kasra", "regular", "diptote_in_idafa")]),
 ("c18", "الإفادة والاعتبار ص26", "فخيموا عندها وحشروا عليها الرِّجَالَ وَالصُّنَّاعَ ووفروا عليهم النَّفَقَاتِ", [
    ("الرجال", R["mafool"], "mansub", "fatha", "regular", "basic"),
    ("والصناع", R["maatuf"], "mansub", "fatha", "regular", "atf"),
    ("النفقات", R["mafool"], "mansub", "kasra", "sfp", "sound_fem_pl")]),
 ("c19", "الإفادة والاعتبار ص26", "وأقاموا نحو ثمانية أشهر بخيلهم ورجلهم يَهْدِمُونَ كُلَّ يوم بعد بذل الجهد واستفراغ الوسع الْحَجَرَ وَالْحَجَرَيْنِ", [
    ("يهدمون", R["mudari"], "marfu", "thubut_nun", "verb", "verb_mood"),
    ("كل", R["zarf"], "mansub", "fatha", "regular", "zarf"),
    ("الحجر", R["mafool"], "mansub", "fatha", "regular", "word_order"),
    ("والحجرين", R["maatuf"], "mansub", "ya", "regular", "letter_sign")]),
 ("c20", "الإفادة والاعتبار ص26", "فَقَوْمٌ من فوق يَدْفَعُونَهُ بِالْأَسَافِينِ والأمخال وقوم من أسفل يَجْذِبُونَهُ بالقلوس والأشطان", [
    ("فقوم", R["mubtada"], "marfu", "damma", "regular", "basic"),
    ("يدفعونه", R["mudari"], "marfu", "thubut_nun", "verb", "verb_mood"),
    ("بالأسافين", R["majrur"], "majrur", "kasra", "regular", "diptote_with_al"),
    ("يجذبونه", R["mudari"], "marfu", "thubut_nun", "verb", "verb_mood")]),
 ("c21", "الإفادة والاعتبار ص26", "وبإزاء الْأَهْرَامِ من الضفة الشرقية مَغَايِرُ كَثِيرَةُ العدد كبيرة المقدار عميقة الأغوار مُتَدَاخِلَةٌ", [
    ("الأهرام", R["mudaf"], "majrur", "kasra", "regular", "idafa"),
    ("مغاير", R["mubtada"], "marfu", "damma", "diptote", "diptote"),
    ("كثيرة", R["naat"], "marfu", "damma", "regular", "naat"),
    ("متداخلة", R["naat"], "marfu", "damma", "regular", "naat")]),
 ("c22", "نشوار المحاضرة ج1 ص152", "إن الْمُعْتَضِدَ أمر بِرَجُلٍ فسد بالقطن أنفه سَدًّا شَدِيدًا", [
    ("المعتضد", R["ism_inna"], "mansub", "fatha", "regular", "inna"),
    ("برجل", R["majrur"], "majrur", "kasra", "regular", "jarr"),
    ("سدا", R["maf_mutlaq"], "mansub", "fatha", "regular", "maf_mutlaq", {"skeleton_visible": True}),
    ("شديدا", R["naat"], "mansub", "fatha", "regular", "naat", {"skeleton_visible": True})]),
 ("c23", "نشوار المحاضرة ج1 ص152", "فلم يَزَلْ يَنْتَفِخُ ويزيد إلى أن طار قِحْفُ رَأْسِهِ ومات", [
    ("يزل", R["mudari"], "majzum", "sukun", "verb", "verb_mood"),
    ("ينتفخ", R["mudari"], "marfu", "damma", "verb", "verb_mood"),
    ("قحف", R["fail"], "marfu", "damma", "regular", "basic"),
    ("رأسه", R["mudaf"], "majrur", "kasra", "regular", "idafa", {"suffix_len": 1})]),
 ("c24", "نشوار المحاضرة ج4 ص104", "ومدح الْمُفَجَّعُ أَبَا القاسم التَّنُوخِيَّ فرأى منه جَفَاءً فكتب إليه", [
    ("المفجع", R["fail"], "marfu", "damma", "regular", "basic"),
    ("أبا", R["mafool"], "mansub", "alif", "regular", "letter_sign"),
    ("التنوخي", R["naat_or_badal"], "mansub", "fatha", "regular", "naat"),
    ("جفاء", R["mafool"], "mansub", "fatha", "regular", "basic")]),
 ("c25", "أحسن التقاسيم ص99", "ولهم بالمراكب صَاعَانِ يُعْطُونَ بأحدهما جِرَايَاتِ الْمَلَّاحِينَ ويتعاملون بالكبير", [
    ("صاعان", R["mubtada"], "marfu", "alif", "regular", "letter_sign"),
    ("يعطون", R["mudari"], "marfu", "thubut_nun", "verb", "verb_mood"),
    ("جرايات", R["mafool"], "mansub", "kasra", "sfp", "sound_fem_pl"),
    ("الملاحين", R["mudaf"], "majrur", "ya", "regular", "letter_sign")]),
 ("c26", "أحسن التقاسيم ص291", "وهلاورد هي أَجَلُّ من هلبك كبيرة كثيرة الْفَوَاكِهِ خصبة جدا", [
    ("أجل", R["khabar"], "marfu", "damma", "diptote", "diptote"),
    ("الفواكه", R["mudaf"], "majrur", "kasra", "regular", "diptote_with_al")]),
 ("c27", "أحسن التقاسيم ص291", "ومنك أَكْبَرُ مَدَائِنِ الكورة وسائر الْمُدُنِ على ما وصفنا", [
    ("أكبر", R["khabar_or_mubtada"], "marfu", "damma", "regular", "diptote_in_idafa"),
    ("مدائن", R["mudaf"], "majrur", "kasra", "regular", "diptote_in_idafa"),
    ("المدن", R["mudaf"], "majrur", "kasra", "regular", "idafa")]),
 ("c28", "أحسن التقاسيم ص291", "وَكُلُّ مُدُنِ هذا الْإِقْلِيمِ عَامِرَةٌ ومن الخيرات مملوءة", [
    ("وكل", R["mubtada"], "marfu", "damma", "regular", "basic"),
    ("مدن", R["mudaf"], "majrur", "kasra", "regular", "idafa"),
    ("الإقليم", R["badal"], "majrur", "kasra", "regular", "badal"),
    ("عامرة", R["khabar"], "marfu", "damma", "regular", "basic")]),
 ("c29", "تاريخ دمشق لابن القلانسي ج1 ص40", "فلما نظر الْمَغَارِبَةُ الذين كانوا مع أَبِي تغلب إلى مغاربة الفضل قد أقبلوا مع عسكر ابن جراح حملوا يُرِيدُونَ الدُّخُولَ معهم", [
    ("المغاربة", R["fail"], "marfu", "damma", "regular", "basic"),
    ("أبي", R["mudaf_or_majrur"], "majrur", "ya", "regular", "letter_sign"),
    ("يريدون", R["mudari"], "marfu", "thubut_nun", "verb", "verb_mood"),
    ("الدخول", R["mafool"], "mansub", "fatha", "regular", "basic")]),
 ("c30", "تاريخ دمشق لابن القلانسي ج1 ص40", "ولم يَزَلْ على ذلك حتى تبعه رَجُلٌ من أَصْحَابِ ابن جراح يقال له مَنِيعٌ", [
    ("يزل", R["mudari"], "majzum", "sukun", "verb", "verb_mood"),
    ("رجل", R["fail"], "marfu", "damma", "regular", "word_order"),
    ("أصحاب", R["majrur"], "majrur", "kasra", "regular", "jarr"),
    ("منيع", R["naib_or_khabar"], "marfu", "damma", "regular", "passive")]),
 ("c31", "تاريخ دمشق لابن القلانسي ج1 ص40", "وخلت الدِّيَارُ لابن جراح وأتت بَنُو طيء على النَّاسِ وشملهم الْبَلَاءُ منهم", [
    ("الديار", R["fail"], "marfu", "damma", "regular", "basic"),
    ("بنو", R["fail"], "marfu", "waw", "regular", "letter_sign"),
    ("الناس", R["majrur"], "majrur", "kasra", "regular", "jarr"),
    ("البلاء", R["fail"], "marfu", "damma", "regular", "word_order")]),
 ("c32", "تاريخ دمشق لابن القلانسي ج1 ص40", "وكان الْعَزِيزُ قد خاف من الْمَلِكِ عضد الدولة فناخسره بن بويه خَوْفًا شَدِيدًا", [
    ("العزيز", R["ism_kana"], "marfu", "damma", "regular", "kana"),
    ("الملك", R["majrur"], "majrur", "kasra", "regular", "jarr"),
    ("خوفا", R["maf_mutlaq"], "mansub", "fatha", "regular", "maf_mutlaq", {"skeleton_visible": True}),
    ("شديدا", R["naat"], "mansub", "fatha", "regular", "naat", {"skeleton_visible": True})]),
 ("c33", "النوادر السلطانية ص61", "ثم أظهر الْكِتَابَ ووقف عليه وبكى بُكَاءً شديدا حتى أبكانا من غَيْرِ أن نَعْلَمَ السَّبَبَ", [
    ("الكتاب", R["mafool"], "mansub", "fatha", "regular", "basic"),
    ("بكاء", R["maf_mutlaq"], "mansub", "fatha", "regular", "maf_mutlaq"),
    ("غير", R["majrur"], "majrur", "kasra", "regular", "jarr"),
    ("نعلم", R["mudari"], "mansub", "fatha", "verb", "verb_mood"),
    ("السبب", R["mafool"], "mansub", "fatha", "regular", "basic")]),
 ("c34", "النوادر السلطانية ص61", "واستدعى بِشَيْءٍ من الماورد فغسل عَيْنَيْهِ ثم أشخص الطعام وحضر النَّاسُ", [
    ("بشيء", R["majrur"], "majrur", "kasra", "regular", "jarr"),
    ("عينيه", R["mafool"], "mansub", "ya", "regular", "letter_sign"),
    ("الناس", R["fail"], "marfu", "damma", "regular", "basic")]),
 ("c35", "النوادر السلطانية ص61", "وكان صَابِرًا على مُرِّ العيش وخشونته مع الْقُدْرَةِ التَّامَّةِ على غير ذلك احْتِسَابًا لله تعالى", [
    ("صابرا", R["khabar_kana"], "mansub", "fatha", "regular", "kana", {"skeleton_visible": True}),
    ("مر", R["majrur"], "majrur", "kasra", "regular", "jarr"),
    ("القدرة", R["mudaf_or_majrur"], "majrur", "kasra", "regular", "idafa"),
    ("التامة", R["naat"], "majrur", "kasra", "regular", "naat"),
    ("احتسابا", R["maf_liajlih"], "mansub", "fatha", "regular", "maf_liajlih", {"skeleton_visible": True})]),
 ("c36", "الفخري ص34", "كان النُّعْمَانُ بن الْمُنْذِرِ ملك الحيرة نَائِبًا لكسرى على العرب", [
    ("النعمان", R["ism_kana"], "marfu", "damma", "regular", "kana"),
    ("المنذر", R["mudaf"], "majrur", "kasra", "regular", "idafa"),
    ("نائبا", R["khabar_kana"] + ["حال"], "mansub", "fatha", "regular", "kana", {"skeleton_visible": True})]),
 ("c37", "الفخري ص34", "وبين الْحِيرَةِ وَالْمَدَائِنِ التي كانت سَرِيرَ ملك الأكاسرة فَرَاسِخُ مَعْدُودَةٌ", [
    ("الحيرة", R["mudaf_or_majrur"], "majrur", "kasra", "regular", "idafa"),
    ("والمدائن", R["maatuf"], "majrur", "kasra", "regular", "diptote_with_al"),
    ("سرير", R["khabar_kana"], "mansub", "fatha", "regular", "kana"),
    ("فراسخ", R["mubtada"], "marfu", "damma", "diptote", "diptote"),
    ("معدودة", R["naat"], "marfu", "damma", "regular", "naat")]),
 ("c38", "الفخري ص34", "وكان متى أراد خَلْعَ طَاعَتِهِ دخل الْبَرِّيَّةَ فأمن شره", [
    ("خلع", R["mafool"], "mansub", "fatha", "regular", "basic"),
    ("طاعته", R["mudaf"], "majrur", "kasra", "regular", "idafa", {"suffix_len": 1}),
    ("البرية", R["mafool_or_zarf"], "mansub", "fatha", "regular", "basic")]),
 ("c39", "الفخري ص34", "كان أَحَدُهُمْ يَلْبَسُ الثَّوْبَ من الكرباس الْغَلِيظِ وفي رجله نَعْلَانِ من ليف", [
    ("أحدهم", R["ism_kana"], "marfu", "damma", "regular", "kana", {"suffix_len": 2}),
    ("يلبس", R["mudari"], "marfu", "damma", "verb", "verb_mood"),
    ("الثوب", R["mafool"], "mansub", "fatha", "regular", "basic"),
    ("الغليظ", R["naat"], "majrur", "kasra", "regular", "naat"),
    ("نعلان", R["mubtada"], "marfu", "alif", "regular", "letter_sign")]),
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
        book, page = SOURCE_PAGES[src]
        items.append(dict(id=sid, text=" ".join(words), gold=" ".join(gwords), gold_partial=True, source=src,
                          shamela=f"https://shamela.ws/book/{book}/{page}", batch="pilot" if int(sid[1:]) <= 16 else "batch1",
                          edition_fixes=EDITION_FIXES.get(sid, ""),
                          targets=tl))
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
