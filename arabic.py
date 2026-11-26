"""Arabic text helpers shared by the dataset builder, harness and scorer."""
import re
import unicodedata

FATHATAN, DAMMATAN, KASRATAN = "ً", "ٌ", "ٍ"
FATHA, DAMMA, KASRA = "َ", "ُ", "ِ"
SHADDA, SUKUN = "ّ", "ْ"
DAGGER_ALIF = "ٰ"
TATWEEL = "ـ"
DIACRITICS = {FATHATAN, DAMMATAN, KASRATAN, FATHA, DAMMA, KASRA, SHADDA, SUKUN, DAGGER_ALIF}
# other combining marks we silently drop (Quranic annotation, maddah above, hamza above/below combining)
_OTHER_MARKS = re.compile("[ؐ-ؚۖ-ۭٓ-ٟ]")
ALIF, ALIF_MAQSURA, ALIF_WASLA = "ا", "ى", "ٱ"
PUNCT = "،؛؟.!:,;?\"'«»()[]{}…-–—"


def clean(text: str) -> str:
    """NFC-normalise, drop tatweel and exotic marks, keep the eight standard diacritics."""
    text = unicodedata.normalize("NFC", text)
    # NFC composes alif+madda etc; decompose nothing else. Remove tatweel and non-standard marks.
    text = text.replace(TATWEEL, "").replace(ALIF_WASLA, ALIF)
    kept = []
    for ch in text:
        if ch in DIACRITICS:
            kept.append(ch)
        elif _OTHER_MARKS.match(ch):
            continue
        else:
            kept.append(ch)
    return "".join(kept)


def strip(text: str) -> str:
    """Remove all diacritics (and tatweel)."""
    return "".join(ch for ch in clean(text) if ch not in DIACRITICS)


def tokenize(text: str):
    """Whitespace tokens with surrounding punctuation removed; empty tokens dropped."""
    out = []
    for tok in clean(text).split():
        tok = tok.strip(PUNCT)
        if strip(tok):
            out.append(tok)
    return out


def letters(word: str):
    """Split a (possibly diacritized) word into [(base_letter, frozenset(diacritics))]."""
    out = []
    for ch in clean(word):
        if ch in DIACRITICS:
            if out:
                out[-1][1].add(ch)
        else:
            out.append([ch, set()])
    return [(b, frozenset(d)) for b, d in out]


VOWEL_OF = {
    FATHA: "fatha", FATHATAN: "fatha",
    DAMMA: "damma", DAMMATAN: "damma",
    KASRA: "kasra", KASRATAN: "kasra",
    SUKUN: "sukun",
}
TANWIN = {FATHATAN, DAMMATAN, KASRATAN}


def mark_of(diacs) -> tuple:
    """(vowel, has_tanwin) for one letter's diacritics. vowel in fatha/damma/kasra/sukun/none/multi."""
    vowels = {VOWEL_OF[d] for d in diacs if d in VOWEL_OF}
    tan = any(d in TANWIN for d in diacs)
    if not vowels:
        return "none", False
    if len(vowels) > 1:
        return "multi", tan
    return next(iter(vowels)), tan


def case_mark(word: str, suffix_len: int = 0) -> tuple:
    """Return (vowel, has_tanwin) of the case-bearing letter.

    suffix_len = number of base letters of an attached pronoun after the case letter (كتابه -> 1).
    Tanwin fath written with a supporting alif (كتابًا / كتاباً) is read off the letter before the alif.
    """
    ls = letters(word)
    if not ls:
        return "none", False
    idx = len(ls) - 1 - suffix_len
    if idx < 0:
        return "none", False
    if suffix_len == 0 and ls[idx][0] == ALIF and idx >= 1:
        prev = ls[idx - 1][1]
        here = ls[idx][1]
        if FATHATAN in prev or FATHATAN in here:
            return "fatha", True
    return mark_of(ls[idx][1])


def norm_diacs(ls):
    """Normalise a word's letters for DER: sukun == bare, tanwin-fath on a final alif moved back one letter,
    dagger alif ignored."""
    ls = [[b, set(d) - {SUKUN, DAGGER_ALIF}] for b, d in ls]
    if len(ls) >= 2 and ls[-1][0] == ALIF and FATHATAN in ls[-1][1]:
        ls[-1][1].discard(FATHATAN)
        ls[-2][1].add(FATHATAN)
    return [(b, frozenset(d)) for b, d in ls]
