"""Packet-level check (CIC-IDS2017, Friday capture): numbers and table for Paper 2, Section 5.1 / Supplement S23.
Reads work/selection.json and work/validation.json (replay_cic.py) and writes
../Revision_v2/Paper2/packet_validation.json, which compute_values.py merges into values.json.
Run:  ..\\ids_env\\Scripts\\python.exe -I paper_values.py
"""
import collections
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / 'work' if (HERE / 'work' / 'validation.json').exists() else HERE / 'results'
OUT = next(p / 'packet_validation.json' for p in (HERE.parent / 'Revision_v2' / 'Paper2', HERE.parents[2] / 'papers' / 'paper2')
           if p.exists())     # working copy, or the release (experiments/paper2_adv_v2/packet_validation)
SUB = {'Subflow Fwd Packets', 'Subflow Fwd Bytes', 'Subflow Bwd Packets', 'Subflow Bwd Bytes'}
MODELS = {'cnn_none': 'CNN', 'gb_none': 'GBDT'}
NAMES = {'pad': 'Padding', 'add': 'Added packets', 'delay': 'Delay', 'all': 'All three',
         'all_rep': 'All three, with destination ACKs'}


def pct(a, b):
    return f'{100 * a / b:.0f}%' if b else '–'


def main():
    sel = json.loads((WORK / 'selection.json').read_text(encoding='utf-8'))
    V = [r for r in json.loads((WORK / 'validation.json').read_text(encoding='utf-8')) if 'rel_err' in r]
    v = {}
    cls = collections.Counter(f['class'] for f in sel['flows'])
    v['pv_n_sampled'] = f"{len(sel['flows']):,}"
    v['pv_n_per_class'] = str(min(cls.values()))
    probe = [r for r in V if r['action'] == 'all' and r['variant'] == 'mod']
    v['pv_n_flows'] = f'{len(probe):,}'
    for m, lab in MODELS.items():
        det = sum(r[f'verdict_{m}_orig'] != 'normal' for r in probe)
        v[f'pv_{m}_detected'] = f'{det:,}'
    rows = [['Change', 'Flows', 'No extra record', 'All features within 1%', 'Worst feature error, 90th percentile',
             'Same class, CNN', 'Same class, GBDT']]
    for tag, var in (('pad', 'mod'), ('add', 'mod'), ('delay', 'mod'), ('all', 'mod'), ('all', 'rep')):
        rs = [r for r in V if r['action'] == tag and r['variant'] == var]
        key = tag if var == 'mod' else 'all_rep'
        intact = [r for r in rs if r['n_records'] <= r['n_orig_records']]
        worst = np.array([max(e for n, e in r['rel_err'].items() if n not in SUB) for r in intact])
        within = int((worst <= 0.01).sum())
        same = {m: sum(r[f'verdict_{m}'] == r[f'verdict_{m}_map'] for r in rs) for m in MODELS}
        nm = var == 'rep'                        # replies are not part of the map: feature errors not meaningful
        rows.append([NAMES[key], str(len(rs)), str(len(intact)),
                     'not modelled' if nm else f'{within} ({pct(within, len(intact))})',
                     'not modelled' if nm else f'{100 * np.percentile(worst, 90):.1f}%', f"{same['cnn_none']} ({pct(same['cnn_none'], len(rs))})",
                     f"{same['gb_none']} ({pct(same['gb_none'], len(rs))})"])
        v[f'pv_{key}_intact'] = str(len(intact))
        v[f'pv_{key}_within'] = str(within)
        v[f'pv_{key}_within_pct'] = pct(within, len(intact))
        v[f'pv_{key}_p90'] = f'{100 * np.percentile(worst, 90):.1f}%'
        v[f'pv_{key}_max'] = f'{100 * worst.max():.0f}%'
        for m in MODELS:
            v[f'pv_{key}_same_{m}'] = str(same[m])
    v['pv_same_min'] = str(min(int(v[f'pv_{t}_same_{m}']) for t in ('pad', 'add', 'delay', 'all') for m in MODELS))
    # per class: which flows the map matches exactly
    for tag in ('add', 'delay'):
        rs = [r for r in V if r['action'] == tag and r['variant'] == 'mod']
        for c in ('portscan', 'bot', 'ddos'):
            rc = [r for r in rs if r['class'] == c]
            ok = sum(max(e for n, e in r['rel_err'].items() if n not in SUB) <= 0.01 for r in rc)
            v[f'pv_{tag}_{c}_within'] = f'{ok}/{len(rc)}'
    # the models' own cheapest evading actions
    for m in MODELS:
        base = [r for r in V if r['action'] == m and r['variant'] == 'mod']
        ok = {r['flow'] for r in base if r[f'verdict_{m}_map'] == 'normal'}
        v[f'pv_{m}_actions'] = str(len(base))
        v[f'pv_{m}_map_evades'] = str(len(ok))
        for tag in [m, f'{m}x1.1', f'{m}x1.25', f'{m}x1.5']:
            for var in ('mod', 'rep'):
                rs = [r for r in V if r['action'] == tag and r['variant'] == var and r['flow'] in ok]
                if not rs:
                    continue
                held = sum(r[f'verdict_{m}'] == 'normal' for r in rs)
                k = f"pv_{m}_{tag.replace(m, 'x1').replace('x1x', 'x')}_{var}"
                v[k] = f'{held}/{len(rs)}'
                v[k + '_pct'] = pct(held, len(rs))
                fails = collections.Counter(r['class'] for r in rs if r[f'verdict_{m}'] != 'normal')
                v[k + '_fail_classes'] = ', '.join(f'{c} {n}' for c, n in fails.most_common()) or 'none'
    v['pv_table'] = rows
    OUT.write_text(json.dumps(v, indent=1, ensure_ascii=False), encoding='utf-8')
    for k, x in v.items():
        if k != 'pv_table':
            print(k, '=', x)
    for r in rows:
        print(' | '.join(r))


if __name__ == '__main__':
    main()
