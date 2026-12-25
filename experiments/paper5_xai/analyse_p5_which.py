"""Stage-1 analysis of the P5 selection-rule study (run_p5_which.py outputs).

Per dataset x model x attack: attacker success per query record = (record missed on clean input) OR (attack evades).
This is paired across rules (same records, same donors). Also the conditional evasion rate among detected records
(the rate the run logs print). Paired differences vs min and vs any: record bootstrap stratified by seed, plus an
exact sign test on discordant records. H2: per class, training-set diversity of E(x) (mean distinct leaf signatures)
against the gain of the non-minimal rules over min. Writes which_summary.json next to this script.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, spearmanr

ROOT = Path(__file__).resolve().parent / 'results_guided'
RULES = ['min', 'any', 'worst', 'maxk', 'cov']
ATT = ['exhaustive', 'random', 'greedy', 'interp', 'a2pm']
B = 2000


def load(ds, model):
    fn = 'which.json' if model == 'rf' else 'which_xgb.json'
    runs = []
    for p in sorted((ROOT / ds).glob(f'seed*/{fn}')):
        w = json.load(open(p))
        g = json.load(open(p.parent / 'guided.json'))
        assert g['records']['test_idx'][:len(w['test_idx'])] == w['test_idx']
        w['test_cls'] = g['records']['cls'][:len(w['test_idx'])]
        runs.append(w)
    return runs


def success(w, att, rule):
    det = np.array(w['detected'][rule]); ev = np.array(w['attacks'][att][rule])
    return (~det) | (det & ev)


def boot_diff(runs, att, a, b, rng):
    """mean success(a) - success(b), pooled over seeds; CI by record bootstrap within seed."""
    da = [success(w, att, a).astype(float) - success(w, att, b).astype(float) for w in runs]
    point = np.mean(np.concatenate(da))
    bs = np.empty(B)
    for i in range(B):
        bs[i] = np.mean(np.concatenate([d[rng.integers(0, len(d), len(d))] for d in da]))
    d = np.concatenate(da)
    up, down = int((d > 0).sum()), int((d < 0).sum())
    p = binomtest(up, up + down).pvalue if up + down else 1.0
    return dict(diff=float(point), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)),
                n_up=up, n_down=down, p_sign=float(p))


def summarise(ds, model, rng):
    runs = load(ds, model)
    if not runs:
        return None
    out = dict(dataset=ds, model=model, seeds=[w['seed'] for w in runs], n_query=int(sum(len(w['test_idx']) for w in runs)))
    out['clean'] = {r: {k: float(np.mean([w['clean'][r][k] for w in runs])) for k in ('macro_f1', 'benign_fpr', 'binary_f1')}
                    for r in ['original'] + RULES}
    out['success'], out['cond_evasion'], out['vs_min'], out['vs_any'] = {}, {}, {}, {}
    for a in ATT:
        out['success'][a] = {r: float(np.mean(np.concatenate([success(w, a, r) for w in runs]))) for r in ['original'] + RULES}
        out['cond_evasion'][a] = {r: float(np.mean([np.mean([v for v, d in zip(w['attacks'][a][r], w['detected'][r]) if d])
                                                    for w in runs])) for r in ['original'] + RULES}
        out['vs_min'][a] = {r: boot_diff(runs, a, r, 'min', rng) for r in RULES if r != 'min'}
        out['vs_any'][a] = {r: boot_diff(runs, a, r, 'any', rng) for r in RULES if r != 'any'}
    # diversity of E(x) in training, per class, and per-class gain over min (exhaustive)
    recs = [rec for w in runs for rec in w['records']]
    out['E_diversity'] = dict(n_E=float(np.mean([r['n_E'] for r in recs])), n_sig=float(np.mean([r['n_sig'] for r in recs])),
                              share_single_sig=float(np.mean([r['n_sig'] == 1 for r in recs])))
    out['k_pick'] = {r: float(np.mean([rec['k_pick'][r] for rec in recs])) for r in RULES}
    out['pb_pick'] = {r: float(np.mean([rec['pb_pick'][r] for rec in recs])) for r in RULES}
    per_cls = {}
    classes = sorted({c for w in runs for c in w['test_cls']})
    for c in classes:
        tr = [rec['n_sig'] for rec in recs if rec['cls'] == c]
        m = [np.array(w['test_cls']) == c for w in runs]
        nq = int(sum(x.sum() for x in m))
        if nq < 10 or not tr:
            continue
        s = {r: float(np.mean(np.concatenate([success(w, 'exhaustive', r)[mm] for w, mm in zip(runs, m)]))) for r in RULES}
        per_cls[str(c)] = dict(n_query=nq, n_train=len(tr), n_sig=float(np.mean(tr)),
                               gain_any=s['min'] - s['any'], gain_best=s['min'] - min(s[r] for r in RULES if r != 'min'),
                               success=s)
    out['per_class'] = per_cls
    return out


def main():
    rng = np.random.default_rng(0)
    res = [s for ds in ('TON_IoT', 'UNSW_NB15') for m in ('rf', 'xgb') if (s := summarise(ds, m, rng))]
    # H2 across class x dataset x model cells
    cells = [(v['n_sig'], v['gain_any'], v['gain_best']) for s in res for v in s['per_class'].values()]
    h2 = {}
    if len(cells) >= 4:
        x, ga, gb = map(np.array, zip(*cells))
        h2 = dict(n_cells=len(cells), rho_any=float(spearmanr(x, ga)[0]), p_any=float(spearmanr(x, ga)[1]),
                  rho_best=float(spearmanr(x, gb)[0]), p_best=float(spearmanr(x, gb)[1]))
    json.dump(dict(cells=res, H2=h2), open(Path(__file__).with_name('which_summary.json'), 'w'), indent=1)
    for s in res:
        print(f"\n== {s['dataset']} {s['model']}  seeds {s['seeds']}  n={s['n_query']}  "
              f"n_sig {s['E_diversity']['n_sig']:.2f} single-sig {s['E_diversity']['share_single_sig']:.2f}")
        print('   clean macroF1 ' + ' '.join(f"{r} {s['clean'][r]['macro_f1']:.4f}" for r in ['original'] + RULES))
        print('   k_pick ' + ' '.join(f"{r} {s['k_pick'][r]:.2f}" for r in RULES))
        for a in ATT:
            print(f'   {a:10s} success ' + ' '.join(f"{r} {s['success'][a][r]:.3f}" for r in ['original'] + RULES))
            for ref in ('vs_min', 'vs_any'):
                print(f'      {ref}: ' + '  '.join(f"{r} {d['diff']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}] p{d['p_sign']:.2g}"
                                                 for r, d in s[ref][a].items()))
    print('\nH2', h2)


if __name__ == '__main__':
    main()
