"""Harness: three prompt conditions against any OpenAI-compatible chat endpoint
(llama.cpp server, LM Studio on :1234, or a hosted API). Stdlib only. Every raw output is logged.

  python3 run.py --base-url http://localhost:1234/v1 --model qwen3.5-4b --data pilot.jsonl --out runs/qwen.jsonl

Conditions
  tashkeel  fresh conversation: diacritize the sentence
  irab      fresh conversation: i'rab of the target words (never sees the tashkeel answer)
  explain   one conversation: i'rab first, then tashkeel (RQ5); logged as explain_tashkeel
"""
import argparse
import json
import os
import time
import urllib.request

SYSTEM = "أنت خبير في النحو والصرف العربي. أجب دائمًا بصيغة JSON فقط دون أي شرح."

ROLES = ["مبتدأ", "خبر", "فاعل", "نائب فاعل", "مفعول به", "مفعول مطلق", "مفعول لأجله", "ظرف", "حال", "تمييز",
         "مضاف إليه", "اسم مجرور", "اسم كان وأخواتها", "خبر كان وأخواتها", "اسم إن وأخواتها", "خبر إن وأخواتها",
         "نعت", "معطوف", "بدل", "توكيد", "منادى", "مستثنى", "فعل مضارع", "فعل ماض", "فعل أمر", "غير ذلك"]
CASES = {"مرفوع": "marfu", "منصوب": "mansub", "مجرور": "majrur", "مجزوم": "majzum", "مبني": "mabni"}
SIGNS = {"الضمة": "damma", "الفتحة": "fatha", "الكسرة": "kasra", "السكون": "sukun",
         "الألف": "alif", "الواو": "waw", "الياء": "ya",
         "ثبوت النون": "thubut_nun", "حذف النون": "hadhf_nun", "حذف حرف العلة": "hadhf_illa", "مقدرة": "muqaddara"}

TASHKEEL_PROMPT = (
    "شكِّل الجملة التالية تشكيلًا كاملًا (جميع الحروف)، واضبط أواخر الكلمات بعلامات الإعراب كما تُنطق في الوصل، "
    "ولا تسكِّن آخر الجملة للوقف. لا تغيِّر أي كلمة، ولا تُضِف ولا تحذف شيئًا.\n"
    'أجب بهذه الصيغة فقط: {"tashkeel": "الجملة مشكولة"}\n\n'
    "الجملة: %s"
)
IRAB_PROMPT = (
    "أعرِب الكلمات المحددة في الجملة التالية. لكل كلمة حدِّد:\n"
    "- role: موقعها الإعرابي، واحد من: " + "، ".join(ROLES) + ".\n"
    "- case: حالتها الإعرابية، واحدة من: " + "، ".join(CASES) + ".\n"
    "- sign: علامة إعرابها، واحدة من: " + "، ".join(SIGNS) + " (اختر «مقدرة» إذا كانت العلامة لا تظهر على آخر الكلمة).\n"
    'أجب بصيغة JSON فقط وبترتيب الكلمات نفسه: {"irab": [{"word": "...", "role": "...", "case": "...", "sign": "..."}]}\n\n'
    "الجملة: %s\n"
    "الكلمات المطلوب إعرابها: %s"
)
FOLLOWUP_TASHKEEL = (
    "الآن، بناءً على إعرابك، شكِّل الجملة نفسها تشكيلًا كاملًا (جميع الحروف)، واضبط أواخر الكلمات بعلامات الإعراب "
    "كما تُنطق في الوصل، ولا تسكِّن آخر الجملة للوقف. لا تغيِّر أي كلمة.\n"
    'أجب بهذه الصيغة فقط: {"tashkeel": "الجملة مشكولة"}'
)

TASHKEEL_SCHEMA = {"type": "object", "properties": {"tashkeel": {"type": "string", "maxLength": 400}},
                   "required": ["tashkeel"], "additionalProperties": False}


def irab_schema(n):
    item = {"type": "object",
            "properties": {"word": {"type": "string", "maxLength": 24}, "role": {"enum": ROLES},
                           "case": {"enum": list(CASES)}, "sign": {"enum": list(SIGNS)}},
            "required": ["word", "role", "case", "sign"], "additionalProperties": False}
    return {"type": "object",
            "properties": {"irab": {"type": "array", "items": item, "minItems": n, "maxItems": n}},
            "required": ["irab"], "additionalProperties": False}


def chat(base_url, model, messages, schema, name, max_tokens, extra, api_key, structured=True):
    body = {"model": model, "messages": messages, "temperature": 0, "seed": 0, "max_tokens": max_tokens}
    if structured:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}
    body.update(extra)
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        resp = json.loads(r.read())
    msg = resp["choices"][0]["message"]
    return dict(raw=msg.get("content") or "", reasoning=msg.get("reasoning_content"),
                finish=resp["choices"][0].get("finish_reason"), usage=resp.get("usage"),
                seconds=round(time.time() - t0, 2))


def parse(raw):
    """Last JSON object in the text that carries one of our keys (tolerates code fences or
    reasoning text printed before the answer)."""
    s = raw or ""
    end = s.rfind("}")
    while end != -1:
        start = s.rfind("{", 0, end)
        while start != -1:
            try:
                obj = json.loads(s[start:end + 1])
                if isinstance(obj, dict) and ("tashkeel" in obj or "irab" in obj):
                    return obj
            except Exception:
                pass
            start = s.rfind("{", 0, start)
        end = s.rfind("}", 0, end)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:1234/v1")
    ap.add_argument("--model", required=True, help="label logged with every row (and sent as the model name)")
    ap.add_argument("--data", default="pilot.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default="tashkeel,irab,explain")
    ap.add_argument("--ids", default="", help="comma-separated sentence ids; default all")
    ap.add_argument("--explain-ids", default="", help="restrict the explain condition to these ids")
    ap.add_argument("--extra", default="{}", help="JSON merged into every request body")
    ap.add_argument("--no-schema", action="store_true", help="do not send response_format (plain-prompt JSON)")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "none"))
    a = ap.parse_args()

    items = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    if a.ids:
        keep = set(a.ids.split(","))
        items = [it for it in items if it["id"] in keep]
    explain_ids = set(a.explain_ids.split(",")) if a.explain_ids else None
    conds = a.conditions.split(",")
    extra = json.loads(a.extra)
    done = {}  # (id, cond) -> logged row, so a rerun resumes instead of repeating
    if os.path.exists(a.out):
        for l in open(a.out, encoding="utf-8"):
            r = json.loads(l)
            if not r.get("error"):
                done[(r["id"], r["cond"])] = r
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out = open(a.out, "a", encoding="utf-8")

    def log(row):
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()

    def call(it, cond, messages, schema, name, max_tokens):
        row = dict(id=it["id"], cond=cond, model=a.model)
        try:
            row.update(chat(a.base_url, a.model, messages, schema, name, max_tokens, extra, a.api_key, not a.no_schema))
            row["parsed"] = parse(row["raw"])
        except Exception as e:  # logged, never fatal
            row["error"] = repr(e)
        log(row)
        if not row.get("error"):
            done[(it["id"], cond)] = row
        return row

    t_start = time.time()
    for k, it in enumerate(items, 1):
        targets = "  ".join(f"{j}) {t['word']}" for j, t in enumerate(it["targets"], 1))
        n = len(it["targets"])
        sys_msg = {"role": "system", "content": SYSTEM}
        irab_user = {"role": "user", "content": IRAB_PROMPT % (it["text"], targets)}
        if "tashkeel" in conds and (it["id"], "tashkeel") not in done:
            call(it, "tashkeel", [sys_msg, {"role": "user", "content": TASHKEEL_PROMPT % it["text"]}],
                 TASHKEEL_SCHEMA, "tashkeel", 400)
        if "irab" in conds and (it["id"], "irab") not in done:
            call(it, "irab", [sys_msg, irab_user], irab_schema(n), "irab", 120 * n)
        if "explain" in conds and (explain_ids is None or it["id"] in explain_ids) \
                and (it["id"], "explain_tashkeel") not in done:
            # turn 1 is the same prompt as the standalone i'rab call; at temperature 0 the answer is the
            # same, so reuse it when we have it instead of paying for it twice
            first = done.get((it["id"], "irab")) or call(it, "irab", [sys_msg, irab_user], irab_schema(n), "irab", 120 * n)
            if not first.get("error"):
                call(it, "explain_tashkeel",
                     [sys_msg, irab_user, {"role": "assistant", "content": first["raw"]},
                      {"role": "user", "content": FOLLOWUP_TASHKEEL}], TASHKEEL_SCHEMA, "tashkeel", 400)
        print(f"[{a.model}] {k}/{len(items)} {it['id']}  elapsed {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
