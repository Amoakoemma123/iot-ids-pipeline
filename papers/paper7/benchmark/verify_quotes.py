"""Check that every Y code's evidence quote (from the coder whose value was kept) occurs in the paper text.
Fuzzy: whitespace/case/punctuation normalised; a quote passes if >= 70% of its 6-word shingles occur in the text."""
import json, glob, re
from pathlib import Path
OUT = Path(__file__).parent
def norm(s): return re.sub(r'[^a-z0-9%]+', ' ', s.lower()).strip()
def load(c):
    d = {}
    for f in glob.glob(str(OUT / 'codes' / f'{c}_*.jsonl')):
        for l in open(f, encoding='utf-8'):
            if l.strip(): o = json.loads(l); d[int(o['i'])] = o
    return d
c1, c2 = load('c1'), load('c2')
fin = json.load(open(OUT / 'codes_final.json', encoding='utf-8'))['included']
res = []
for r in fin:
    i = r['i']; txt = norm((OUT / 'fulltext' / f'{i:03d}.txt').read_text(encoding='utf-8'))
    for it, v in r.items():
        if v != 'Y': continue
        quotes = [q for q in [(c2[i].get('evidence') or {}).get(it), (c1[i].get('evidence') or {}).get(it)] if q]
        best = 0.0
        for q in quotes:
            for part in re.split(r'\.\.\.|…| \| |; ', str(q)):
                w = norm(part).split()
                if len(w) < 4: continue
                sh = [' '.join(w[k:k+6]) for k in range(max(1, len(w)-5))]
                best = max(best, sum(s in txt for s in sh) / len(sh))
        res.append({'i': i, 'item': it, 'score': round(best, 2), 'q': str(quotes[:1])[:160]})
bad = [x for x in res if x['score'] < 0.7]
print('Y codes:', len(res), 'quote found:', len(res) - len(bad), 'check by hand:', len(bad))
for x in bad: print(x)
json.dump(res, open(OUT / 'quote_check.json', 'w'), indent=1)
