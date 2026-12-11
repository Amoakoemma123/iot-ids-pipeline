"""Compare coder 1 and coder 2 (codes/c1_*.jsonl vs codes/c2_*.jsonl): per-item agreement, Cohen's kappa,
and a disagreement list for adjudication (disagreements.json)."""
import json, glob
from collections import Counter
from pathlib import Path

OUT = Path(__file__).parent
ITEMS = ['include', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A6t', 'A7', 'A8', 'A9', 'A10', 'A11', 'C1',
         'M_fed', 'M_adv', 'M_seq']


def load(c):
    d = {}
    for f in sorted(glob.glob(str(OUT / 'codes' / f'{c}_*.jsonl'))):
        for line in open(f, encoding='utf-8'):
            if line.strip():
                o = json.loads(line); d[int(o['i'])] = o
    return d


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return None if pe == 1 else (po - pe) / (1 - pe)


def norm(v):
    return str(v).strip().upper() if v is not None else 'NULL'


if __name__ == '__main__':
    c1, c2 = load('c1'), load('c2')
    both = sorted(set(c1) & set(c2))
    print('papers coded by both:', len(both), both)
    dis, stats = [], {}
    for it in ITEMS:
        pairs = []
        for i in both:
            if it != 'include' and not (c1[i].get('include') and c2[i].get('include')):
                continue
            a, b = norm(c1[i].get(it)), norm(c2[i].get(it))
            pairs.append((a, b))
            if a != b:
                dis.append({'i': i, 'item': it, 'c1': a, 'c2': b,
                            'ev1': (c1[i].get('evidence') or {}).get(it), 'ev2': (c2[i].get('evidence') or {}).get(it)})
        k = kappa(pairs)
        stats[it] = {'n': len(pairs), 'agree': sum(a == b for a, b in pairs),
                     'kappa': None if k is None else round(k, 2)}
        print(f"{it:8s} n={len(pairs):3d} agree={stats[it]['agree']:3d} kappa={stats[it]['kappa']}")
    (OUT / 'disagreements.json').write_text(json.dumps(dis, indent=1, ensure_ascii=False), encoding='utf-8')
    (OUT / 'agreement.json').write_text(json.dumps(stats, indent=1), encoding='utf-8')
    print('disagreements:', len(dis))
