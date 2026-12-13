"""Run an outside diacritizer over a split, as independent evidence for the gold case endings.

  pip install mishkal catt-tashkeel        (CATT also needs onnxruntime)
  python3 ext_tashkeel.py catt_ed classical     tools: catt_ed, catt_eo (CATT, Abjad AI), mishkal (Zerrouki)

Output goes to runs/_ext/<tool>.<split>.jsonl in the same shape as a model run, so score.py and
verify_gold.py can read it. Neither tool is an LLM: CATT is a small character transformer trained on
human-vowelled text, Mishkal is rule- and lexicon-based.
"""
import sys, json, os, time
if os.environ.get('EXT_PYLIB'):
    sys.path.insert(0, os.environ['EXT_PYLIB'])
REPO = os.path.dirname(os.path.abspath(__file__))
tool, split = sys.argv[1], sys.argv[2]
items = [json.loads(l) for l in open(f'{REPO}/{split}.jsonl', encoding='utf-8')]
outdir = f'{REPO}/runs/_ext'; os.makedirs(outdir, exist_ok=True)
out = f'{outdir}/{tool}.{split}.jsonl'
if tool == 'mishkal':
    import mishkal.tashkeel
    v = mishkal.tashkeel.TashkeelClass()
    f = lambda s: v.tashkeel(s)
elif tool in ('catt_ed', 'catt_eo'):
    from catt_tashkeel import CATTEncoderDecoder, CATTEncoderOnly
    m = CATTEncoderDecoder() if tool == 'catt_ed' else CATTEncoderOnly()
    f = lambda s: m.do_tashkeel(s, verbose=False)
done = {json.loads(l)['id'] for l in open(out, encoding='utf-8')} if os.path.exists(out) else set()
t0 = time.time()
with open(out, 'a', encoding='utf-8') as fo:
    for it in items:
        if it['id'] in done: continue
        r = f(it['text'])
        fo.write(json.dumps({'id': it['id'], 'cond': 'tashkeel', 'model': tool, 'parsed': {'tashkeel': r.strip()}}, ensure_ascii=False) + '\n'); fo.flush()
        if time.time() - t0 > 140: break
print(tool, split, 'rows:', sum(1 for _ in open(out, encoding='utf-8')), 'of', len(items))
