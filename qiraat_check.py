"""Look up every Quran target in the ten readings, one by one.

  python3 qiraat_check.py fetch quran_v1.jsonl      # one page per verse from nquran.com (الشاطبية والدرة), cached
  python3 qiraat_check.py report quran_v1.jsonl     # every i'rab-type difference in those verses, and the targets it touches

Pages are cached under data/qiraat_pages/ (not committed). The site lists, word by word, how each of the ten
readers and their rawis read the verse. Most entries are about pronunciation (إمالة, نقل, مد ...); the report keeps
the ones that mention رفع, نصب, خفض, جزم or تنوين, which are the ones that can change a case ending.
"""
import html
import json
import os
import re
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PAGES = os.path.join(HERE, "data", "qiraat_pages")
URL = "https://www.nquran.com/ar/index.php?group=tb1&tpath=2&sorano={s}&ayano={v}"
MARKS = re.compile(r"[ً-ٰٟۖ-ۭـ࣐-ࣿ]")
IRAB = re.compile(r"(رفع|نصب|خفض|بالجر|بجر|جزم|تنوين|منون|مرفوع|منصوب|مجرور|مجزوم|لما لم يسم|بالإضافة)")


def norm(w):
    w = MARKS.sub("", w)
    w = re.sub("[أإآٱ]", "ا", w).replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي").replace("ء", "")
    return w.replace("ا", "")


def segments(path):
    s = open(path, encoding="utf-8", errors="ignore").read()
    t = re.sub(r"<script.*?</script>|<style.*?</style>", "", s, flags=re.S)
    t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)))
    m = re.search(r"في قوله تعالى \{", t)
    if not m:
        return None   # the site lists nothing for this verse
    body = t[m.start():].split("الآية التالية")[0]
    parts = re.split(r"في قوله تعالى \{[^}]*\} - رقم الآية: \d+ في قوله تعالى \{([^}]*)\}", body)
    return [(parts[i], parts[i + 1].strip()) for i in range(1, len(parts) - 1, 2)]


def items(data):
    return [json.loads(l) for l in open(os.path.join(HERE, data), encoding="utf-8")]


def fetch(data):
    os.makedirs(PAGES, exist_ok=True)
    for it in items(data):
        s, v = it["id"][1:].split(":")
        path = os.path.join(PAGES, f"{s}-{v}.html")
        if os.path.exists(path) and os.path.getsize(path) > 0:
            continue
        req = urllib.request.Request(URL.format(s=s, v=v), headers={"User-Agent": "Mozilla/5.0"})
        open(path, "wb").write(urllib.request.urlopen(req, timeout=30).read())
        time.sleep(0.6)
    print("pages:", len(os.listdir(PAGES)))


def report(data):
    n = touched = nobody = 0
    for it in items(data):
        s, v = it["id"][1:].split(":")
        sg = segments(os.path.join(PAGES, f"{s}-{v}.html"))
        if sg is None:
            nobody += 1
            continue
        for words, readings in sg:
            if not IRAB.search(readings):
                continue
            n += 1
            hit = [t for t in it["targets"] if norm(t["word"]) in [norm(w) for w in words.split()]]
            touched += bool(hit)
            tag = "; ".join(f"TARGET {t['word']} ({'not scored' if t.get('skip') else 'tanwin free' if t.get('tanwin_any') else 'SCORED'})" for t in hit) or "no target"
            print(f"{s}:{v} {{{words}}} [{tag}] {readings[:230]}")
    print(f"{n} i'rab-type differences in {len(items(data))} verses; {touched} touch a target; {nobody} verses have no entry on the site")


if __name__ == "__main__":
    {"fetch": fetch, "report": report}[sys.argv[1]](sys.argv[2])
