"""Merge two coders + adjudication into codes_final.json, take the first 50 included papers in sample order,
and compute per-item prevalence with Wilson 95% CIs (results.json). Coder 2's value is used where coders agree."""
import json, glob, math
from collections import Counter
from pathlib import Path

OUT = Path(__file__).parent
N_TARGET = 50
ITEMS = ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A6t', 'A7', 'A8', 'A9', 'A10', 'A11', 'C1', 'M_fed', 'M_adv', 'M_seq']


def load(c):
    d = {}
    for f in sorted(glob.glob(str(OUT / 'codes' / f'{c}_*.jsonl'))):
        for line in open(f, encoding='utf-8'):
            if line.strip():
                o = json.loads(line); d[int(o['i'])] = o
    return d


def U(v):
    return str(v).strip().upper() if v is not None else 'NULL'


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


if __name__ == '__main__':
    c1, c2 = load('c1'), load('c2')
    adj = {(a['i'], a['item']): a['final'] for a in json.load(open(OUT / 'adjudication.json'))}
    frame = json.load(open(OUT / 'frame.json', encoding='utf-8'))['items']
    final, unresolved = {}, []
    for i in sorted(set(c1) & set(c2)):
        a, b = c1[i], c2[i]
        rec = {'i': i, 'doi': frame[i].get('doi'), 'title': frame[i].get('title'), 'year': frame[i].get('publication_year'),
               'venue': ((frame[i].get('primary_location') or {}).get('source') or {}).get('display_name')}
        inc = adj.get((i, 'include'), a['include'] if a['include'] == b['include'] else None)
        if inc is None:
            unresolved.append((i, 'include')); continue
        rec['include'] = bool(inc)
        if not rec['include']:
            rec['exclude_reason'] = adj.get((i, 'exclude_reason')) or b.get('exclude_reason') or a.get('exclude_reason')
        else:
            for it in ITEMS:
                va, vb = U(a.get(it)), U(b.get(it))
                v = adj.get((i, it), vb if va == vb else None)
                if v is None:
                    unresolved.append((i, it))
                rec[it] = U(v) if v is not None else None
            rec['A12'] = b.get('A12') or a.get('A12')
            rec['datasets'] = b.get('datasets'); rec['model_family'] = b.get('model_family')
        final[i] = rec
    if unresolved:
        print('UNRESOLVED', unresolved); raise SystemExit(1)
    order = sorted(final)
    included = [final[i] for i in order if final[i]['include']][:N_TARGET]
    last = included[-1]['i'] if included else None
    screened = [final[i] for i in order if last is not None and i <= last]
    excluded = [r for r in screened if not r['include']]
    # papers in the frame up to the last included one that could not be retrieved
    retrieved = {int(p.stem) for p in (OUT / 'fulltext').glob('*.txt') if p.stat().st_size > 20000}
    not_retrieved = [i for i in range(last + 1) if i not in retrieved] if last is not None else []
    n = len(included)
    res = {'n_included': n, 'last_frame_index': last, 'n_screened_fulltext': len(screened),
           'n_excluded': len(excluded), 'exclude_reasons': Counter(r['exclude_reason'] for r in excluded),
           'n_not_retrieved': len(not_retrieved),
           'publisher_not_retrieved': Counter(((frame[i].get('primary_location') or {}).get('source') or {}).get('host_organization_name') for i in not_retrieved),
           'items': {}}
    for it in ITEMS:
        vals = Counter(r[it] for r in included)
        applicable = n - vals.get('NA', 0)
        y = vals.get('Y', 0)
        lo, hi = wilson(y, applicable)
        res['items'][it] = {'counts': dict(vals), 'applicable': applicable, 'Y': y,
                            'pct_Y': round(100 * y / applicable, 1) if applicable else None, 'ci95': [lo, hi]}
    hl = [r['A12'] for r in included if isinstance(r.get('A12'), dict) and r['A12'].get('value') is not None]
    def pct(v):
        v = float(v); return v * 100 if v <= 1 else v
    vals = [pct(h['value']) for h in hl]
    res['headline'] = {'n': len(vals), 'ge99': sum(v >= 99 for v in vals), 'ge95': sum(v >= 95 for v in vals),
                       'median': sorted(vals)[len(vals) // 2] if vals else None}
    # all five core checks shown (A1 A2 A6 A7 A8)
    core = ['A1', 'A2', 'A5', 'A6', 'A7', 'A8']
    res['n_all_core'] = sum(all(r[c] == 'Y' for c in core) for r in included)
    res['n_core_shown_hist'] = Counter(sum(r[c] == 'Y' for c in core) for r in included)
    (OUT / 'codes_final.json').write_text(json.dumps({'included': included, 'excluded': excluded}, indent=1, ensure_ascii=False), encoding='utf-8')
    (OUT / 'results.json').write_text(json.dumps(res, indent=1, default=dict), encoding='utf-8')
    print(json.dumps(res, indent=1, default=dict))
