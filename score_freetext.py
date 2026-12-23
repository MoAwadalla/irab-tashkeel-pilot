#!/usr/bin/env python3
"""Grader for the free-text i'rab probe (probe_freetext.py).

Two readers turn each free-text i'rab into run.py's closed vocabulary (ROLES, and the CASES / SIGNS codes),
independently of each other:

  rule    the rule-based reader below (read_rule): free and deterministic. It reads the first analysis of the
          word itself. A leading clause about an attached particle («الواو حرف عطف…») and trailing clauses about
          an attached pronoun («والواو ضمير متصل…») are set aside. The sign is the one named after «وعلامة
          رفعه/نصبه/جره/جزمه» (or right after the case: «مرفوع بالضمة»); in «س نيابة عن ص» it is س; «المقدرة»
          and «منع من ظهورها» make it مقدرة; ثبوت النون، حذف النون، حذف حرف العلة (or the letter's name) and
          الألف/الواو/الياء are read as such; a word called مبني gets the case مبني. A second analysis («ويجوز…»,
          «أو …») is not graded: the first one is, and the row is flagged "hedged".
  sonnet  Claude Sonnet as an extractor (--extract). It sees only the analysis text, never the sentence, the
          word or the gold, and returns {role, case, sign} from the closed lists, or «غير واضح».

An answer whose JSON breaks only on unescaped quotation marks inside a text is repaired, graded and flagged in
review.csv (repair_quotes). Every other unreadable answer stays unread.

Each reading is compared with the gold in code. Headline: i'rab right = حالة and علامة both right (score.py's
irab_ok), as a share of ALL targets asked; a target with no answer counts as not right. The closed-list run of
the same model, split and thinking mode (runs/<label>/<split>.<mode>.r1.jsonl) is scored with score.py on the
same targets.

  python3 score_freetext.py              # rule reader, plus the Sonnet readings already logged
  python3 score_freetext.py --extract    # also ask Sonnet for the missing ones (costs; --budget-usd, default 4)

Writes results/freetext/: freetext_vs_closed.csv (one row per model, split and thinking mode), targets.csv
(every target: the text, both readings, the closed-list answer, the gold), review.csv (every disagreement between
the readers, every unclear reading and every second analysis, to check by hand), by_construction.csv,
summary.json, freetext_vs_closed.png, and closed/*.json (score.py --json of each closed-list run). Sonnet's
calls are logged in runs/probes/freetext/_extractor/ and count toward the probe's spend cap.
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run  # noqa: E402  imported, never edited
import score  # noqa: E402  imported, never edited
import probe_freetext as probe  # noqa: E402
from arabic import strip  # noqa: E402

CASE_AR = {v: k for k, v in run.CASES.items()}
SIGN_AR = {v: k for k, v in run.SIGNS.items()}

# ---- rule-based reader ----------------------------------------------------------------------------------
_DIAC = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي"})
PUNCT = "«»\"'“”()[]{}،,؛;.:!؟?-–—*"


def clean(text):
    """NFKC, no diacritics or tatweel, single spaces."""
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = _DIAC.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def fold(s):
    """Spelling-insensitive twin of clean() text, the same length (so spans carry over): hamza seats on alif,
    ta marbuta and alif maqsura folded. Every pattern below is written in this folded spelling."""
    return s.translate(_FOLD)


CASE_ADJ = re.compile(r"(?<!\w)(?:ال)?(مرفوع|منصوب|مجرور|مخفوض|مجزوم|مبني)(?:ه|ا|ان|ين|ون|تان|تين)?(?!\w)")
CASE_OF = {"مرفوع": "marfu", "منصوب": "mansub", "مجرور": "majrur", "مخفوض": "majrur", "مجزوم": "majzum",
           "مبني": "mabni"}
CUE_OF = {"رفع": "marfu", "نصب": "mansub", "جر": "majrur", "خفض": "majrur", "جزم": "majzum", "بناء": "mabni",
          "اعراب": None}
ALAMA = re.compile(r"(?<!\w)و?(?:ال)?علام(?:ه|ته|تها)(?:\s+(?:ال)?(رفع|نصب|جر|خفض|جزم|اعراب|بناء)(?:ه|ها)?)?"
                   r"(?!\w)\s*:?\s*")
CASE_NOUN = re.compile(r"(?<!\w)(?:حكمه|حكمها|حالته|حالتها|في\s+حاله|(?:ال)?حاله)(?:\s+(?:ال)?اعرابيه)?\s*:?\s*"
                       r"(?:هي\s+|هو\s+)?(?:ال)?(رفع|نصب|جر|خفض|جزم|بناء)(?!\w)")
SIGN_LEX = {"ضمه": "damma", "فتحه": "fatha", "كسره": "kasra", "سكون": "sukun", "الف": "alif", "واو": "waw",
            "ياء": "ya",
            # «وعلامة نصبه الفتح»: loose wording for the same sign, which score.py's closed-list reader accepts too
            "ضم": "damma", "فتح": "fatha", "كسر": "kasra"}
MUQ = {"مقدره", "المقدره", "مقدر", "المقدر", "تقديرا", "مقدرتان", "المقدرتان", "منع"}
STOP_TOK = {"نيابه", "عوضا", "عوض", "بدلا", "بدل", "لانه", "لانها", "لان", "لكونه", "لكونها", "وهو", "وهي"}
NUN = {"النون", "نون"}
# a leading clause about an attached particle: «الواو حرف عطف مبني على الفتح لا محل له من الإعراب،»
LEAD = re.compile(r"\s*(?:(?:ال)?(?:واو|فاء|باء|لام|كاف|سين|تاء|همزه)|[وفبلك])\s*:?\s*"
                  r"(?:حرف|عاطفه|استئنافيه|جاره|زائده)[^،,؛;.]*[،,؛;.]\s*")
QUOTED = re.compile(r"\s*و?\s*[«\"“(\[]\s*[^»\"”)\]]{1,30}\s*[»\"”)\]]\s*:?\s*")  # the word echoed in quotes
LABEL = re.compile(r"\s*([^\s:،,؛;.]{1,25}(?:\s[^\s:،,؛;.]{1,25})?)\s*:\s*")  # "المستشفى:" or "الموقع الإعرابي:"
# trailing clauses about an attached pronoun or the rest of the sentence: «، والواو ضمير متصل…»، «، والجملة…»
TRAIL = re.compile(r"[،,؛;.]\s*و?\s*(?:(?:ال)?(?:هاء|كاف|ياء|واو|نون|ميم|تاء|الف|هم|هما|كم|نا|ها)\s+(?:ضمير|حرف)"
                   r"|ضمير(?!\w)|(?:ال)?فاعل\s+ضمير|(?:ال)?جمله|شبه\s+الجمله|(?:ال)?جار\s+و)")
HEDGE_WORD = re.compile(r"(?<!\w)(?:و?يجوز|و?قيل|و?يحتمل|و?يصح|(?:ال)?وجه(?:ان|ين)|(?:ال)?اوجه)(?!\w)")
ALT = re.compile(r"(?<!\w)او\s+(?:هو|هي|يكون|تكون|علي|انه|انها|ان|(?:ال)?(?:حال|تمييز|بدل|نعت|صفه|مفعول|خبر|مبتدا"
                 r"|فاعل|ظرف|منصوب|مرفوع|مجرور|معطوف|اسم))")
ROLE_FALLBACK = [
    (r"علي\s+(?:ال)?حال(?:يه)?(?!\w)", "حال"), (r"علي\s+(?:ال)?ظرفيه", "ظرف"), (r"علي\s+(?:ال)?تمييز", "تمييز"),
    (r"علي\s+(?:ال)?مفعوليه\s+(?:ال)?مطلقه", "مفعول مطلق"),
    (r"علي\s+(?:ال)?مفعوليه\s+(?:لاجله|له|من\s+اجله)", "مفعول لأجله"), (r"علي\s+(?:ال)?مفعوليه", "مفعول به"),
    (r"علي\s+(?:ال)?استثناء", "مستثنى"), (r"علي\s+(?:ال)?نداء", "منادى"), (r"علي\s+(?:ال)?بدليه", "بدل"),
    (r"علي\s+(?:ال)?(?:نعت|وصفيه|صفه)", "نعت"), (r"علي\s+(?:ال)?عطف", "معطوف"),
]
DESCRIPTORS = re.compile(r"^(?:لفظ الجلالة|لفظ الجلاله|اسم علم|علم|اسم موصول|اسم إشارة|اسم اشارة|اسم اشاره)\s+")


def toks_of(s):
    return [w for w in (x.strip(PUNCT) for x in s.split()) if w]


def lex_sign(tok):
    for p in ("", "ب", "بال", "ال", "وال", "فال", "و"):
        if tok.startswith(p) and tok[len(p):] in SIGN_LEX:
            return SIGN_LEX[tok[len(p):]]
    return None


def sign_from_tokens(toks, limit=6):
    """The first sign named in these tokens (the words after «وعلامة رفعه…»)."""
    for i, w in enumerate(toks[:limit]):
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if w in ("حذف", "بحذف"):
            return "hadhf_nun" if nxt in NUN else "hadhf_illa"
        if w in ("ثبوت", "بثبوت"):
            return "thubut_nun" if nxt in NUN else None
        if w in MUQ:
            return "muqaddara"
        s = lex_sign(w)
        if s:
            for w2 in toks[i + 1:i + 6]:  # «الضمة المقدرة …» / «… منع من ظهورها»: estimated, whichever vowel
                if w2 in STOP_TOK:
                    break
                if w2 in MUQ:
                    return "muqaddara"
            return s
        if w in STOP_TOK:
            return None
    return None


def role_word(s):
    s = re.split(r"[،,؛;.:]", s.strip(" " + PUNCT), maxsplit=1)[0].strip()  # «خبر كان، الحالة: …» -> «خبر كان»
    if not s:
        return None
    r = score.canon_role(s)
    return r if r in run.ROLES else None


def has_signal(seg):
    return bool(CASE_ADJ.search(seg) or ALAMA.search(seg) or CASE_NOUN.search(seg))


def main_span(c, t):
    """(start, end, hedged): where the first analysis of the word itself sits in the folded text t."""
    s = 0
    while True:
        m = LEAD.match(t, s)
        if not m:
            break
        s = m.end()
    m = QUOTED.match(t, s)
    if m and m.end() < len(t):
        s = m.end()
    else:
        m = LABEL.match(t, s)
        if m and not role_word(c[m.start(1):m.end(1)]) and not CASE_ADJ.search(m.group(1)):
            s = m.end()
    e = len(t)
    marks = [m.start() for m in (HEDGE_WORD.search(t, s), ALT.search(t, s)) if m]
    if marks and has_signal(t[s:min(marks)]):
        e = min(marks)
    m = TRAIL.search(t, s, e)
    if m and has_signal(t[s:m.start()]):
        e = m.start()
    return s, e, bool(marks)


def find_case(seg):
    """(case code or None, problem). The first case word, except that «مجرور لفظًا مرفوع محلًا» gives the case
    of the written form, and a case named for the place only («… محلًا») yields to another one."""
    adjs = list(CASE_ADJ.finditer(seg))

    def after(m):
        return seg[m.end():m.end() + 8].lstrip()
    pick = next((m for m in adjs if after(m).startswith("لفظ")), None)
    if pick is None:
        pick = next((m for m in adjs if not after(m).startswith("محل")), adjs[0] if adjs else None)
    adj = CASE_OF[pick.group(1)] if pick else None
    a = ALAMA.search(seg)
    cue = CUE_OF.get(a.group(1)) if a and a.group(1) else None
    n = CASE_NOUN.search(seg)
    noun = CUE_OF.get(n.group(1)) if n else None
    if adj and cue and adj != cue and "mabni" not in (adj, cue):
        return None, "case_conflict"  # «مجرور وعلامة نصبه…»: the text contradicts itself
    return adj or cue or noun, ""


def find_sign(seg):
    a = ALAMA.search(seg)
    if a:
        s = sign_from_tokens(toks_of(seg[a.end():]))
        if s:
            return s
    for m in CASE_ADJ.finditer(seg):  # «مرفوع بالضمة الظاهرة», «مجرور بالفتحة نيابة عن الكسرة»
        nxt = toks_of(seg[m.end():])[:6]
        if nxt and nxt[0] in ("بحذف", "بثبوت"):
            s = sign_from_tokens(nxt[:2])
            if s:
                return s
        if nxt and nxt[0].startswith("ب") and lex_sign(nxt[0]):
            return sign_from_tokens(nxt)
    if MUQ & set(toks_of(seg)) - {"منع"} or "منع من ظهور" in seg:
        return "muqaddara"
    return None


def find_role(c, t):
    """c: the clean main span, t: its folded twin."""
    m = re.search(r"موقع\w*(?:\s+(?:ال)?اعرابي)?\s*:\s*([^،,؛;.]+)", t)
    if m:
        r = role_word(c[m.start(1):m.end(1)])
        if r:
            return r
    if re.match(r"\s*مجرور\s+بالاضافه", t):
        return "مضاف إليه"
    head = DESCRIPTORS.sub("", c.strip(" " + PUNCT))
    r = role_word(head)
    if r:
        return r
    parts = head.split(" ", 1)  # the word itself echoed first: «مساجد اسم مجرور…», «والمستشفى معطوف…»
    if len(parts) == 2 and not CASE_ADJ.search(fold(parts[0])):
        r = role_word(DESCRIPTORS.sub("", parts[1]))
        if r:
            return r
    m = re.search(r"علي\s+انه\s+", t) or re.search(r"في\s+محل\s+(?:رفع|نصب|جر|جزم)\s+", t)
    if m:
        r = role_word(c[m.end():])
        if r:
            return r
    for pat, role in ROLE_FALLBACK:
        if re.search(pat, t):
            return role
    return None


def read_rule(text):
    """{role, case, sign, hedged, note} read from one free-text i'rab. role is a run.ROLES entry, case and sign
    are run.CASES / run.SIGNS codes; None where the text does not say (sign is not read for a مبني word)."""
    c = clean(text)
    t = fold(c)
    res = dict(role=None, case=None, sign=None, hedged=False, note="")
    if not t:
        res["note"] = "empty"
        return res
    s, e, hedged = main_span(c, t)
    seg_t, seg_c = t[s:e], c[s:e]
    case, problem = find_case(seg_t)
    res.update(role=find_role(seg_c, seg_t), case=case, hedged=hedged)
    notes = [problem] if problem else []
    if case == "mabni":
        notes.append("mabni")
    else:
        res["sign"] = find_sign(seg_t)
    if hedged:
        notes.append("hedged")
    res["note"] = ";".join(notes)
    return res


def unclear_fields(role, case, sign):
    out = [k for k, v in (("role", role), ("case", case)) if v is None]
    if sign is None and case != "mabni":
        out.append("sign")
    return out


# ---- Sonnet extractor --------------------------------------------------------------------------------------
UNCLEAR = "غير واضح"
EXTRACTOR = "claude-sonnet-5-5"
EXTRACT_SYSTEM = "أنت قارئ دقيق لنصوص الإعراب. أجب دائمًا بصيغة JSON فقط دون أي شرح."
EXTRACT_PROMPT = (
    "ستجد أدناه نصوص إعراب مرقمة كتبها غيرك، كل نص منها إعراب كلمة واحدة. لا تُعرِب أنت شيئًا: انقل ما يقوله "
    "كل نص في ثلاثة حقول:\n"
    "- role: الموقع الإعرابي الذي يذكره النص، واحد من: " + "، ".join(run.ROLES) +
    " («غير ذلك» إذا ذكر النص موقعًا ليس في القائمة).\n"
    "- case: الحالة الإعرابية التي يذكرها النص، واحدة من: " + "، ".join(run.CASES) + ".\n"
    "- sign: علامة الإعراب التي يذكرها النص، واحدة من: " + "، ".join(run.SIGNS) + ".\n"
    "قواعد:\n"
    "1. انقل ما في النص ولو رأيته خطأ. لا تصحح، ولا تستعمل معرفتك بالكلمة أو بالجملة.\n"
    "2. إذا قال النص «س نيابة عن ص» فالعلامة س. وإذا قال إن العلامة مقدرة أو «منع من ظهورها» فاختر «مقدرة».\n"
    "3. إذا ذكر النص أكثر من وجه فخذ الوجه الأول وحده.\n"
    "4. خذ إعراب الكلمة نفسها، لا إعراب حرف أو ضمير متصل بها (مثل «الواو حرف عطف» أو «والهاء ضمير متصل»).\n"
    "5. إذا قال النص إن الكلمة مبنية فالحالة «مبني».\n"
    "6. تُفهم الحالة من قوله «وعلامة رفعه/نصبه/جره/جزمه» إن لم يذكرها صراحة. وإذا لم يذكر النص حقلًا، أو "
    "تناقض فيه، فضع «" + UNCLEAR + "» في ذلك الحقل وحده.\n"
    'أجب بصيغة JSON فقط، نتيجة واحدة لكل نص وبالترتيب نفسه: {"readings": [{"n": 1, "role": "...", '
    '"case": "...", "sign": "..."}]}\n\n'
    "النصوص:\n%s"
)
EXTRACT_HASH = hashlib.sha256((EXTRACT_SYSTEM + EXTRACT_PROMPT).encode()).hexdigest()[:8]
BATCH = 12  # texts per extractor call; a sentence is never split across calls


def extract_schema(n):
    item = {"type": "object",
            "properties": {"n": {"type": "integer"}, "role": {"enum": run.ROLES + [UNCLEAR]},
                           "case": {"enum": list(run.CASES) + [UNCLEAR]},
                           "sign": {"enum": list(run.SIGNS) + [UNCLEAR]}},
            "required": ["n", "role", "case", "sign"], "additionalProperties": False}
    return {"type": "object",
            "properties": {"readings": {"type": "array", "items": item, "minItems": n, "maxItems": n}},
            "required": ["readings"], "additionalProperties": False}


def last_json_with(raw, key):
    s = raw or ""
    end = s.rfind("}")
    while end != -1:
        start = s.rfind("{", 0, end)
        while start != -1:
            try:
                obj = json.loads(s[start:end + 1])
                if isinstance(obj, dict) and key in obj:
                    return obj
            except ValueError:
                pass
            start = s.rfind("{", 0, start)
        end = s.rfind("}", 0, end)
    return None


def text_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def rows_of(path):
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                yield json.loads(line)
            except ValueError:
                continue


def aligned_readings(r):
    """The readings of one extractor row, in the order of its items, or None."""
    p = r.get("parsed")
    rd = p.get("readings") if isinstance(p, dict) else None
    keys = r.get("items") or []
    if not isinstance(rd, list) or len(rd) != len(keys) or not all(isinstance(x, dict) for x in rd):
        return None
    ns = [x.get("n") for x in rd]
    if sorted(n for n in ns if isinstance(n, int)) == list(range(1, len(rd) + 1)):
        rd = sorted(rd, key=lambda x: x["n"])
    return rd


def load_extractions(path):
    """(id, idx, text hash) -> {role, case, sign} as Sonnet returned them (the last clean answer wins)."""
    cache = {}
    for r in rows_of(path):
        if r.get("error"):
            continue
        rd = aligned_readings(r)
        if rd is None:
            continue
        for k, x in zip(r["items"], rd):
            cache[(k["id"], k["idx"], k["h"])] = {f: x.get(f) for f in ("role", "case", "sign")}
    return cache


def sonnet_codes(x):
    """(role, case code, sign code) from a Sonnet reading; «غير واضح» or anything off the lists -> None."""
    if not x:
        return None, None, None
    return (x.get("role") if x.get("role") in run.ROLES else None, run.CASES.get(x.get("case")),
            run.SIGNS.get(x.get("sign")))


# ---- one probe run file --------------------------------------------------------------------------------------
FNAME = re.compile(r"^(?P<split>.+)\.(?P<mode>off|on|off-plain)\.r(?P<run>\d+)\.jsonl$")
SPLIT_NAME = {"pilot": "MSA", "classical": "Classical", "quran_v1": "Quran"}
MODEL_NAME = {"claude-haiku-5-5": "Haiku 5.5", "claude-sonnet-5-5": "Sonnet 5.5"}


def run_files(probe_root):
    out = []
    for path in sorted(glob.glob(os.path.join(probe_root, "*", "*.jsonl"))):
        label = os.path.basename(os.path.dirname(path))
        m = FNAME.match(os.path.basename(path))
        if m and not label.startswith("_"):
            out.append(dict(path=path, label=label, split=m["split"], mode=m["mode"], run=int(m["run"])))
    return out


FIELD = re.compile(r'("(?:word|text)"\s*:\s*")([^\n{}]*?)("\s*(?=,\s*"(?:word|text)"\s*:|\}))')


def repair_quotes(raw):
    """The answer whose only fault is unescaped quotation marks inside a field, which breaks the JSON
    («اللام حرف جر، و"طفلين" اسم مجرور…»), or None. Only the quotation marks are escaped; no word changes."""
    fixed = FIELD.sub(lambda m: m[1] + re.sub(r'(?<!\\)"', r'\\"', m[2]) + m[3], raw or "")
    return probe.parse_free(fixed) if fixed != raw else None


def load_gen(path):
    """(clean row per id, error row per id, scope): scope is None when the run covers the whole split."""
    rows, errors, scope, full = {}, {}, set(), False
    for r in rows_of(path):
        if r.get("cond") != probe.COND:
            continue
        sc = r.get("ids_scope", "all")
        if sc == "all":
            full = True
        else:
            scope.update(x for x in sc.split(",") if x)
        if r.get("error") == "no_irab" and r.get("finish") == "stop":
            parsed = repair_quotes(r.get("raw"))
            if parsed is not None:
                r = dict(r, parsed=parsed, error=None, json_repaired=True)
        if r.get("error"):
            errors[r["id"]] = r
        else:
            rows[r["id"]] = r
    return rows, errors, (None if full else scope)


def free_items(row, n):
    """The list of n {word, text} items of one answered sentence, or None when it does not line up."""
    p = (row or {}).get("parsed")
    lst = p.get("irab_free") if isinstance(p, dict) else None
    if not isinstance(lst, list) or len(lst) != n:
        return None
    return [x if isinstance(x, dict) else {} for x in lst]


def gather(f, items, args):
    """Every scored target in the run's scope: its free text (or why there is none)."""
    rows, errors, scope = load_gen(f["path"])
    out = []
    for it in items:
        if scope is not None and it["id"] not in scope:
            continue
        r = rows.get(it["id"])
        lst = free_items(r, len(it["targets"]))
        for j, t in enumerate(it["targets"]):
            if t.get("skip"):
                continue
            rec = dict(id=it["id"], idx=j, word=t["word"], text="", echo_ok="")
            if r is None:
                e = errors.get(it["id"])
                rec["status"] = "no_answer" if e is None else ("cut_off" if e.get("cut_off") else "error")
            elif lst is None:
                rec["status"] = "parse_fail"
            else:
                x = lst[j]
                text = x.get("text") if isinstance(x.get("text"), str) else ""
                rec.update(status="answered" if text.strip() else "empty", text=text,
                           echo_ok=strip(str(x.get("word", ""))) == t["word"],
                           json_repaired=bool(r.get("json_repaired")))
            out.append((it, t, rec))
    return out, scope


def extract_path(f, probe_root):
    return os.path.join(probe_root, "_extractor", f["label"], f"{f['split']}.{f['mode']}.r{f['run']}.jsonl")


def is_local(path):
    """A run of a local model (rows not from the Claude API)."""
    return next((r.get("provider") != "anthropic" for r in rows_of(path) if r.get("cond") == probe.COND), False)


def in_sample(f, rec, rate):
    """A fixed pseudo-random share of a run's targets (the same ones on every rerun)."""
    h = hashlib.sha256(f"{f['label']}|{f['split']}|{f['mode']}|{rec['id']}|{rec['idx']}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF < rate


def wants_sonnet(f, rec, rate):
    """Claude runs: every text. Local runs (--local-sample): the texts the rule reader cannot fully read
    (an unclear field or a second analysis) plus a fixed sample of the rest."""
    if rate >= 1:
        return True
    rd = read_rule(rec["text"])
    return bool(unclear_fields(rd["role"], rd["case"], rd["sign"]) or rd["hedged"] or "case_conflict" in rd["note"]
                or in_sample(f, rec, rate))


def extract_missing(f, targets, cache, ctx):
    """Ask Sonnet for the texts of this run file that have no reading yet. Returns the number of calls."""
    rate = ctx["local_sample"] if is_local(f["path"]) else 1.0
    pending = defaultdict(list)
    for it, t, rec in targets:
        if (rec["status"] == "answered" and (rec["id"], rec["idx"], text_hash(rec["text"])) not in cache
                and wants_sonnet(f, rec, rate)):
            pending[rec["id"]].append(rec)
    batches, cur = [], []
    for sid, recs in pending.items():  # whole sentences, about BATCH texts per call
        if cur and len(cur) + len(recs) > BATCH:
            batches.append(cur)
            cur = []
        cur += recs
    if cur:
        batches.append(cur)
    if not batches:
        return 0
    path = extract_path(f, ctx["probe_root"])
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def one(batch):
        with ctx["lock"]:
            if ctx["spent"][0] >= ctx["budget"]:
                ctx["over"].set()
                return
        texts = "\n".join(f"{k}) {' '.join(rec['text'].split())}" for k, rec in enumerate(batch, 1))
        msgs = [{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": EXTRACT_PROMPT % texts}]
        row = dict(kind="extract", model=ctx["model"], model_key=ctx["model"], provider="anthropic", thinking="off",
                   thinking_mode=ctx["mode"], reasoning_effort=ctx["effort"] or "model default", auth=ctx["auth"],
                   prompt_hash=EXTRACT_HASH, run_file=os.path.relpath(f["path"], ctx["probe_root"]),
                   items=[dict(id=rec["id"], idx=rec["idx"], h=text_hash(rec["text"])) for rec in batch])
        try:
            row.update(probe.ask_claude(ctx["base_url"], ctx["model"], msgs, extract_schema(len(batch)),
                                        60 * len(batch), ctx["cred"], True, ctx["think"], ctx["effort"], {},
                                        ctx["room"]))
            row["parsed"] = last_json_with(row["raw"], "readings")
            if row.get("finish") == "max_tokens":
                row["error"] = "max_tokens"
            elif aligned_readings(row) is None:
                row["error"] = "readings do not line up with the texts"
        except Exception as e:  # logged, never fatal
            row["error"] = repr(e)
        cost = probe.row_usd(row, ctx["prices"])
        row["usd"] = round(cost, 6)
        with ctx["lock"]:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            ctx["spent"][0] += cost
            ctx["calls"][0] += 1
            if row.get("error"):
                print(f"  extractor error ({os.path.basename(f['path'])}): {str(row['error'])[:160]}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, ctx["workers"])) as ex:
        list(ex.map(one, batches))
    cache.update(load_extractions(path))
    return len(batches)


def closed_targets(items, closed_path):
    """(id, idx) -> score.py's row for that target in the closed-list run; None when there is no such run."""
    if not os.path.exists(closed_path):
        return None
    runs = score.load_runs(closed_path)
    trows, _ = score.score_pair(items, runs, "tashkeel", "irab")
    rows = iter(trows)
    out = {}
    for it in items:  # score_pair's own order: sentences with any row, scored targets in order
        r = runs.get(it["id"], {})
        if r.get("tashkeel") is None and r.get("irab") is None:
            continue
        for j, t in enumerate(it["targets"]):
            if t.get("skip"):
                continue
            row = next(rows)
            assert row["id"] == it["id"] and row["word"] == t["word"], (row["id"], row["word"], it["id"], t["word"])
            out[(it["id"], j)] = row
    return out


def score_py_json(data_path, closed_path, out_json):
    """score.py --json of the closed-list run (a cross-check of the closed-list numbers used here)."""
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    p = subprocess.run([sys.executable, os.path.join(HERE, "score.py"), "--data", data_path, "--runs", closed_path,
                        "--brief", "--json", out_json], capture_output=True, text=True, cwd=HERE)
    if p.returncode != 0:
        print(f"  score.py failed on {closed_path}: {p.stderr[-300:]}", flush=True)
        return None
    return json.load(open(out_json, encoding="utf-8"))


def mcnemar_p(b, c):
    """Exact two-sided McNemar test on the discordant pairs (b: only free text right, c: only closed right)."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def pct(k, n):
    return round(100 * k / n, 1) if n else None


def ci(k, n):
    if not n:
        return None, None
    lo, hi = score.wilson(k, n)
    return round(100 * lo, 1), round(100 * hi, 1)


def grade_file(f, args, ctx):
    data_path = os.path.join(args.data_dir, f["split"] + ".jsonl")
    items = [json.loads(l) for l in open(data_path, encoding="utf-8")]
    targets, scope = gather(f, items, args)
    cache = load_extractions(extract_path(f, args.probe_root))
    if args.extract and ctx is not None:
        extract_missing(f, targets, cache, ctx)
    closed_path = os.path.join(args.closed_root, f["label"], f"{f['split']}.{f['mode']}.r{f['run']}.jsonl")
    closed = closed_targets(items, closed_path)
    check = None
    if closed is not None:
        S = score_py_json(data_path, closed_path,
                          os.path.join(args.results, "closed", f"{f['label']}.{f['split']}.{f['mode']}.json"))
        if S is not None:
            mine = sum(bool(r.get("irab_ok")) for r in closed.values())
            check = dict(score_py_irab_ok=S["independent"]["irab_irab_ok"], recount_irab_ok=mine,
                         agrees=S["independent"]["irab_irab_ok"][0] == mine)
            if not check["agrees"]:
                print(f"  WARNING: closed-list recount {mine} differs from score.py {S['independent']['irab_irab_ok']}"
                      f" for {closed_path}", flush=True)
    recs = []
    for it, t, rec in targets:
        rec.update(label=f["label"], split=f["split"], mode=f["mode"], tag=t["tag"], morph=t["morph"],
                   sign_type=t["sign_type"], gold_case=t["case"], gold_sign=t["sign"], gold_roles="|".join(t["roles"]))
        if rec["status"] == "answered":
            rd = read_rule(rec["text"])
            son = cache.get((rec["id"], rec["idx"], text_hash(rec["text"])))
        else:
            rd, son = dict(role=None, case=None, sign=None, hedged=False, note=rec["status"]), None
        s_role, s_case, s_sign = sonnet_codes(son)
        rec.update(rule_role=rd["role"] or "", rule_case=rd["case"] or "", rule_sign=rd["sign"] or "",
                   rule_hedged=rd["hedged"], rule_note=rd["note"], sonnet_read=son is not None,
                   sonnet_role=(son or {}).get("role", ""), sonnet_case=s_case or "", sonnet_sign=s_sign or "")
        rec["rule_ok"] = rd["case"] == t["case"] and rd["sign"] == t["sign"]
        rec["rule_role_ok"] = rd["role"] in t["roles"]
        rec["sonnet_ok"] = son is not None and s_case == t["case"] and s_sign == t["sign"]
        rec["sonnet_role_ok"] = son is not None and s_role in t["roles"]
        rec["both_ok"] = rec["rule_ok"] and rec["sonnet_ok"]
        rec["either_ok"] = rec["rule_ok"] or rec["sonnet_ok"]
        reasons = []
        if son is not None:
            rec["agree_case_sign"] = rd["case"] == s_case and (rd["case"] == "mabni" or rd["sign"] == s_sign)
            rec["agree_role"] = rd["role"] == s_role
            if not rec["agree_case_sign"]:
                reasons.append("readers disagree on " + "+".join(k for k, a, b in (
                    ("case", rd["case"], s_case), ("sign", rd["sign"], s_sign)) if a != b))
            if not rec["agree_role"]:
                reasons.append("readers disagree on role")
            unclear_s = unclear_fields(s_role, s_case, s_sign)
            if unclear_s:
                reasons.append("sonnet unclear: " + ",".join(unclear_s))
        else:
            rec["agree_case_sign"] = rec["agree_role"] = ""
        if rec["status"] == "answered":
            unclear_r = unclear_fields(rd["role"], rd["case"], rd["sign"])
            if unclear_r:
                reasons.append("rule unclear: " + ",".join(unclear_r))
            if rd["hedged"]:
                reasons.append("second analysis")
            if "case_conflict" in rd["note"]:
                reasons.append("text contradicts itself on the case")
        c = closed.get((rec["id"], rec["idx"])) if closed is not None else None
        if rec["echo_ok"] is False:
            reasons.append("free text names a different target")
        if rec.get("json_repaired"):
            reasons.append("JSON repaired (unescaped quotation marks)")
        if c and c.get("echo_ok") is False:
            reasons.append("closed list names a different target")
        rec["review"] = "; ".join(reasons)
        rec["closed_echo_ok"] = (c or {}).get("echo_ok", "")
        rec.update(closed_case=(c or {}).get("case") or "", closed_sign=(c or {}).get("sign") or "",
                   closed_role=(c or {}).get("role") or "", closed_ok=bool(c and c.get("irab_ok")),
                   closed_role_ok=bool(c and c.get("role_ok")), closed_available=closed is not None)
        recs.append(rec)
    n = len(recs)
    k = lambda key: sum(bool(r[key]) for r in recs)  # noqa: E731
    son_read = [r for r in recs if r["sonnet_read"]]
    answered = [r for r in recs if r["status"] == "answered"]
    matched = [r for r in answered if r["echo_ok"] and r["closed_echo_ok"]]
    # A correct JSON response may contain only a role. Keep such omissions in the
    # all-target metric, and report coverage separately from accuracy when readable.
    readable = [r for r in matched if r["rule_case"] and r["rule_sign"]
                and r["closed_case"] and r["closed_sign"]]
    full = bool(answered) and len(son_read) == len(answered)  # Sonnet-based shares only when it read every answer
    b = sum(r["rule_ok"] and not r["closed_ok"] for r in recs)
    c_ = sum(r["closed_ok"] and not r["rule_ok"] for r in recs)
    summ = dict(label=f["label"], split=f["split"], mode=f["mode"], run=f["run"],
                scope="all" if scope is None else f"{len(scope)} sentences", n_targets=n,
                n_answered=len(answered), n_no_answer=n - len(answered),
                matched_words=len(matched), matched_free_ok=sum(r["rule_ok"] for r in matched),
                matched_closed_ok=sum(r["closed_ok"] for r in matched),
                readable_pairs=len(readable), readable_free_ok=sum(r["rule_ok"] for r in readable),
                readable_closed_ok=sum(r["closed_ok"] for r in readable),
                closed_available=closed is not None, closed_ok=k("closed_ok") if closed is not None else None,
                free_ok_rule=k("rule_ok"), free_ok_sonnet=k("sonnet_ok") if full else None,
                free_ok_both=k("both_ok") if full else None, free_ok_either=k("either_ok") if full else None,
                closed_role_ok=k("closed_role_ok") if closed is not None else None,
                free_role_ok_rule=k("rule_role_ok"), free_role_ok_sonnet=k("sonnet_role_ok") if full else None,
                sonnet_coverage="all" if full else ("sample" if son_read else "none"),
                sonnet_read=len(son_read), agree_case_sign=sum(r["agree_case_sign"] is True for r in son_read),
                agree_role=sum(r["agree_role"] is True for r in son_read),
                rule_unclear=sum("rule unclear" in r["review"] for r in recs),
                sonnet_unclear=sum("sonnet unclear" in r["review"] for r in recs),
                hedged=sum(bool(r["rule_hedged"]) for r in recs), echo_mismatch=sum(r["echo_ok"] is False for r in recs),
                n_review=sum(bool(r["review"]) for r in recs),
                only_free_right=b if closed is not None else None, only_closed_right=c_ if closed is not None else None,
                mcnemar_p=round(mcnemar_p(b, c_), 4) if closed is not None else None, closed_check=check)
    for key in ("closed_ok", "free_ok_rule", "free_ok_sonnet", "free_ok_both", "free_ok_either", "closed_role_ok",
                "free_role_ok_rule", "free_role_ok_sonnet"):
        v = summ[key]
        summ[key + "_pct"] = pct(v, n) if v is not None else None
        summ[key + "_ci"] = ci(v, n) if v is not None else None
    if summ["closed_ok"] is not None:
        summ["delta_pts"] = round(summ["free_ok_rule_pct"] - summ["closed_ok_pct"], 1) if n else None
    return summ, recs


# ---- outputs ----------------------------------------------------------------------------------------------------
def write_csv(path, rows, keys=None):
    keys = keys or sorted({k for r in rows for k in r})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})


TARGET_KEYS = ["label", "split", "mode", "id", "idx", "word", "tag", "morph", "sign_type", "status", "text",
               "rule_role", "rule_case", "rule_sign", "rule_hedged", "rule_note", "sonnet_read", "sonnet_role",
               "sonnet_case", "sonnet_sign", "agree_case_sign", "agree_role", "rule_ok", "sonnet_ok", "rule_role_ok",
               "sonnet_role_ok", "closed_role", "closed_case", "closed_sign", "closed_ok", "closed_role_ok",
               "gold_roles", "gold_case", "gold_sign", "echo_ok", "closed_echo_ok", "review"]
REVIEW_KEYS = ["label", "split", "mode", "id", "idx", "word", "review", "text", "rule_role", "rule_case", "rule_sign",
               "sonnet_role", "sonnet_case", "sonnet_sign", "gold_roles", "gold_case", "gold_sign"]
COMPARE_KEYS = ["label", "split", "mode", "run", "scope", "n_targets", "n_answered", "n_no_answer",
                "matched_words", "matched_free_ok", "matched_closed_ok",
                "readable_pairs", "readable_free_ok", "readable_closed_ok",
                "closed_ok", "closed_ok_pct", "closed_ok_ci", "free_ok_rule", "free_ok_rule_pct", "free_ok_rule_ci",
                "delta_pts", "only_free_right", "only_closed_right", "mcnemar_p", "free_ok_sonnet",
                "free_ok_sonnet_pct", "free_ok_both_pct", "free_ok_either_pct", "sonnet_coverage", "closed_role_ok_pct",
                "free_role_ok_rule_pct", "free_role_ok_sonnet_pct", "sonnet_read", "agree_case_sign", "agree_role",
                "rule_unclear", "sonnet_unclear", "hedged", "echo_mismatch", "n_review"]


def constructions(recs):
    """Per construction (tag) and inflection class (morph): closed vs free text, per run and pooled."""
    out = []
    groups = defaultdict(list)
    for r in recs:
        if not r["closed_available"]:
            continue
        for dim in ("tag", "morph"):
            groups[(dim, r[dim], r["label"], r["split"], r["mode"])].append(r)
            groups[(dim, r[dim], "all", "all", "all")].append(r)
    for (dim, key, label, split, mode), rs in groups.items():
        n, a, b = len(rs), sum(r["closed_ok"] for r in rs), sum(r["rule_ok"] for r in rs)
        out.append(dict(dimension=dim, key=key, label=label, split=split, mode=mode, n=n, closed_ok=a, free_ok=b,
                        closed_pct=pct(a, n), free_pct=pct(b, n), delta_pts=round(100 * (b - a) / n, 1)))
    out.sort(key=lambda r: (r["label"] != "all", r["dimension"], -abs(r["delta_pts"]), r["key"]))
    return out


def draw_chart(summaries, path):
    """Closed list vs free text per model, split and thinking mode, with 95% Wilson intervals."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except Exception as e:  # the numbers are in the CSV either way
        print(f"(no chart: matplotlib is not available here: {e!r})", flush=True)
        return False
    rows = [s for s in summaries if s["closed_ok"] is not None and s["n_targets"]]
    if not rows:
        return False
    order = {"pilot": 0, "classical": 1, "quran_v1": 2}
    rows.sort(key=lambda s: (s["label"], order.get(s["split"], 9), s["split"], s["mode"]))
    closed_c, free_c, ink, ink2, grid = "#84b9f3", "#1757ac", "#191919", "#666666", "#e6e6e6"
    head, foot, row_h, width = 1.15, 0.8, 0.46, 9.0  # inches
    h = head + foot + row_h * len(rows)
    fig = plt.figure(figsize=(width, h), dpi=200)
    ax = fig.add_axes((3.35 / width, foot / h, 1 - 3.35 / width - 0.75 / width, row_h * len(rows) / h))
    lows = []
    for i, s in enumerate(rows):
        y = len(rows) - 1 - i
        for val, (lo, hi), color, dy in ((s["closed_ok_pct"], s["closed_ok_ci"], closed_c, 0.12),
                                         (s["free_ok_rule_pct"], s["free_ok_rule_ci"], free_c, -0.12)):
            ax.plot([lo, hi], [y + dy, y + dy], color=color, lw=2, solid_capstyle="round", zorder=2)
            ax.plot([val], [y + dy], "o", ms=8, color=color, mec="white", mew=2, zorder=3)
            lows.append(lo)
        d = s["delta_pts"]
        ax.text(1.02, y, f"{d:+.1f}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=9,
                color=ink if abs(d) >= 0.05 else ink2)
    labels = [f"{MODEL_NAME.get(s['label'], s['label'])} · {SPLIT_NAME.get(s['split'], s['split'])} · thinking "
              f"{s['mode']}   n={s['n_targets']}" for s in rows]
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels[::-1], fontsize=9, color=ink)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    left = max(0, min(10 * math.floor(min(lows) / 10), 90))
    ax.set_xlim(left, 100.5)
    ax.set_xlabel("i'rab right: case (ḥāla) and sign (ʿalāma) both right, % of all targets", fontsize=9, color=ink2)
    ax.tick_params(axis="x", labelsize=9, colors=ink2)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=grid, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#b3b3b3")
    ax.text(1.02, len(rows) - 0.45, "Δ pts", transform=ax.get_yaxis_transform(), va="bottom", ha="left", fontsize=9,
            color=ink2)
    handles = [Line2D([0], [0], marker="o", color=closed_c, lw=2, ms=8, mec="white", mew=2,
                      label="closed list: role, case and sign picked from fixed lists"),
               Line2D([0], [0], marker="o", color=free_c, lw=2, ms=8, mec="white", mew=2,
                      label="free text: the i'rab written out, read by the rule reader")]
    fig.text(0.02, 1 - 0.12 / h, "Same words, two ways of asking: closed-list vs free-text i'rab", ha="left",
             va="top", fontsize=12, color=ink)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.015, 1 - 0.42 / h), ncol=2, frameon=False,
               fontsize=8.5, labelcolor=ink, handlelength=1.6, columnspacing=1.6)
    fig.text(0.02, 0.12 / h, "Dots: share right; bars: 95% Wilson intervals. A target with no answer counts as not "
             "right.", fontsize=8, color=ink2, va="bottom")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description="Grader for the free-text i'rab probe (see the module docstring).")
    ap.add_argument("--extract", action="store_true", help="ask Claude Sonnet for the readings not logged yet (costs)")
    ap.add_argument("--local-sample", type=float, default=0.2,
                    help="local models only: Sonnet reads the texts the rule reader cannot fully read plus this "
                         "share of the rest (1 = every text). Claude runs are always read in full")
    ap.add_argument("--budget-usd", type=float, default=4.0,
                    help="hard cap on the Claude dollars logged under runs/probes/freetext/ (probe + grader)")
    ap.add_argument("--workers", type=int, default=4, help="extractor calls in flight at once")
    ap.add_argument("--base-url", default="", help="default: $ANTHROPIC_BASE_URL or the Claude API")
    ap.add_argument("--key-file", default=os.path.join(HERE, ".env"))
    ap.add_argument("--extractor-model", default=EXTRACTOR)
    ap.add_argument("--probe-root", default=probe.PROBE_DIR)
    ap.add_argument("--closed-root", default=os.path.join(HERE, "runs"))
    ap.add_argument("--results", default=os.path.join(HERE, "results", "freetext"))
    ap.add_argument("--data-dir", default=HERE)
    ap.add_argument("--no-chart", action="store_true")
    a = ap.parse_args()

    files = run_files(a.probe_root)
    if not files:
        sys.exit(f"No probe runs under {a.probe_root} (expected <label>/<split>.<off|on>.r1.jsonl)")
    prices = probe.load_prices()
    ctx = None
    if a.extract:
        spent = probe.spent_usd(a.probe_root, prices)
        if spent >= a.budget_usd:
            print(f"No extraction: Claude spend logged for this probe is ${spent:.4f}, at or over the "
                  f"${a.budget_usd:g} cap; grading with the readings already logged.", flush=True)
        else:
            if a.extractor_model not in prices:
                sys.exit(f"No price known for {a.extractor_model}")
            source, cred = run.claude_credentials(a.key_file)
            if not source:
                sys.exit(probe.no_credentials_message(a.key_file))
            think, effort, mode = run.claude_setup(a.extractor_model, "off", "", "")
            ctx = dict(probe_root=a.probe_root, base_url=probe.claude_base_url(a.base_url), model=a.extractor_model,
                       cred=cred, auth="ant sign-in" if callable(cred) else "api key", think=think, effort=effort,
                       mode=mode, room=6000 if mode == "adaptive" else 0, prices=prices, budget=a.budget_usd,
                       spent=[spent], lock=threading.Lock(), over=threading.Event(), calls=[0], workers=a.workers,
                       local_sample=a.local_sample)

    summaries, all_recs = [], []
    for f in files:
        s, recs = grade_file(f, a, ctx)
        summaries.append(s)
        all_recs += recs
    spent = probe.spent_usd(a.probe_root, prices)

    os.makedirs(a.results, exist_ok=True)
    write_csv(os.path.join(a.results, "targets.csv"), all_recs, TARGET_KEYS)
    review = [r for r in all_recs if r["review"]]
    write_csv(os.path.join(a.results, "review.csv"), review, REVIEW_KEYS)
    write_csv(os.path.join(a.results, "freetext_vs_closed.csv"), summaries, COMPARE_KEYS)
    cons = constructions(all_recs)
    write_csv(os.path.join(a.results, "by_construction.csv"), cons,
              ["dimension", "key", "label", "split", "mode", "n", "closed_ok", "free_ok", "closed_pct", "free_pct",
               "delta_pts"])
    movers = [r for r in cons if r["label"] == "all" and r["dimension"] == "tag" and r["n"] >= 10]
    movers.sort(key=lambda r: -abs(r["delta_pts"]))
    son = [r for r in all_recs if r["sonnet_read"]]
    summary = dict(generated=time.strftime("%Y-%m-%d %H:%M"), prompt_version=probe.PROMPT_VERSION,
                   prompt_hash=probe.PROMPT_HASH, extract_prompt_hash=EXTRACT_HASH,
                   spend_usd=round(spent, 4), budget_usd=a.budget_usd,
                   extractor_calls_this_run=ctx["calls"][0] if ctx else 0,
                   stopped_at_cap=bool(ctx and ctx["over"].is_set()),
                   readers=dict(targets_with_text=sum(r["status"] == "answered" for r in all_recs),
                                sonnet_read=len(son), agree_case_sign=sum(r["agree_case_sign"] is True for r in son),
                                agree_role=sum(r["agree_role"] is True for r in son)),
                   review_rows=len(review), runs=summaries, constructions_that_move_most=movers[:8])
    json.dump(summary, open(os.path.join(a.results, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False,
              indent=1)
    chart = False if a.no_chart else draw_chart(summaries, os.path.join(a.results, "freetext_vs_closed.png"))

    print(f"\n{'model':18s} {'split':9s} {'mode':4s} {'n':>4s}  {'closed':>7s}  {'free(rule)':>10s}  "
          f"{'free(sonnet)':>12s}  {'Δ pts':>6s}  {'agree':>7s}  review")
    for s in summaries:
        cl = f"{s['closed_ok_pct']:.1f}%" if s["closed_ok"] is not None else "-"
        sn = (f"{s['free_ok_sonnet_pct']:.1f}%" if s["free_ok_sonnet"] is not None
              else f"sample {s['sonnet_read']}" if s["sonnet_read"] else "-")
        dl = f"{s['delta_pts']:+.1f}" if s.get("delta_pts") is not None else "-"
        ag = f"{s['agree_case_sign']}/{s['sonnet_read']}" if s["sonnet_read"] else "-"
        print(f"{s['label']:18s} {s['split']:9s} {s['mode']:4s} {s['n_targets']:4d}  {cl:>7s}  "
              f"{s['free_ok_rule_pct']:9.1f}%  {sn:>12s}  {dl:>6s}  {ag:>7s}  {s['n_review']}")
    rd = summary["readers"]
    if rd["sonnet_read"]:
        print(f"readers agree on case+sign for {rd['agree_case_sign']} of {rd['sonnet_read']} texts read by both, "
              f"on role for {rd['agree_role']}")
    print(f"review.csv: {len(review)} rows | Claude spend logged for this probe: ${spent:.4f} (cap ${a.budget_usd:g})"
          + (" | STOPPED AT THE CAP" if summary["stopped_at_cap"] else "") + (" | chart written" if chart else ""))
    print(f"results in {a.results}")
    if summary["stopped_at_cap"]:
        sys.exit(4)


if __name__ == "__main__":
    main()
