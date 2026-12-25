"""Dose-response analysis of the P5 selection-rule study on TON-IoT (run_p5_which.py --restrict).

The attacker (training-time E(x) and test-time attacks alike) keeps 1, 2 or all 3 feature groups. Per restriction:
mean distinct leaf signatures of E(x), records added per rule, and attacker success (missed OR evaded, paired across
rules) for exhaustive and greedy. The test: does the gain of each non-minimal rule over min grow with the diversity
of E(x) INSIDE one dataset? Spearman over restriction x seed cells, plus a seed-paired comparison of level means.
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, wilcoxon

import sys
DS = sys.argv[1] if len(sys.argv) > 1 else 'TON_IoT'
MODEL = sys.argv[2] if len(sys.argv) > 2 else 'rf'
STEM = 'which' if MODEL == 'rf' else 'which_xgb'
ROOT = Path(__file__).resolve().parent / 'results_guided' / DS
RULES = ['min', 'any', 'worst', 'maxk', 'cov']
TAGS = ['_g0', '_g1', '_g2', '_g01', '_g02', '_g12', '']          # '' = all three groups (stage 1)


def success(w, att, rule):
    det = np.array(w['detected'][rule]); ev = np.array(w['attacks'][att][rule])
    return (~det) | (det & ev)


def main():
    cells = []
    for tag in TAGS:
        for p in sorted(ROOT.glob(f'seed*/{STEM}{tag}.json')):
            w = json.load(open(p))
            recs = w['records']
            c = dict(tag=tag or '_g012', level=len(tag) - 2 if tag else 3, seed=w['seed'],
                     n_sig=float(np.mean([r['n_sig'] for r in recs])) if recs else 0.0,
                     n_E=float(np.mean([r['n_E'] for r in recs])) if recs else 0.0,
                     n_added=w['n_added']['min'])
            for a in ('exhaustive', 'greedy'):
                s = {r: float(success(w, a, r).mean()) for r in ['original'] + RULES}
                c[a] = s
                c[a + '_gain'] = {r: s['min'] - s[r] for r in RULES if r != 'min'}
            cells.append(c)
    out = dict(cells=cells, levels={}, trend={})
    for lv in (1, 2, 3):
        cc = [c for c in cells if c['level'] == lv]
        if not cc:
            continue
        out['levels'][lv] = dict(n_cells=len(cc), n_sig=float(np.mean([c['n_sig'] for c in cc])),
                                 n_added=float(np.mean([c['n_added'] for c in cc])),
                                 **{a: {r: float(np.mean([c[a][r] for c in cc])) for r in ['original'] + RULES}
                                    for a in ('exhaustive', 'greedy')})
    for a in ('exhaustive', 'greedy'):
        for r in RULES[1:]:
            x = [c['n_sig'] for c in cells]; g = [c[a + '_gain'][r] for c in cells]
            rho, p = spearmanr(x, g) if len(cells) > 3 else (np.nan, np.nan)
            # seed-paired: mean gain at level 1 vs level 3 per seed
            seeds = sorted({c['seed'] for c in cells})
            g1 = [np.mean([c[a + '_gain'][r] for c in cells if c['seed'] == s and c['level'] == 1] or [np.nan]) for s in seeds]
            g3 = [np.mean([c[a + '_gain'][r] for c in cells if c['seed'] == s and c['level'] == 3] or [np.nan]) for s in seeds]
            ok = [(u, v) for u, v in zip(g1, g3) if not (np.isnan(u) or np.isnan(v))]
            out['trend'][f'{a}_{r}'] = dict(rho=float(rho), p=float(p), n=len(cells),
                                            gain_l1=float(np.mean([u for u, _ in ok])) if ok else None,
                                            gain_l3=float(np.mean([v for _, v in ok])) if ok else None,
                                            n_seed_up=int(sum(v > u for u, v in ok)), n_seed=len(ok))
    json.dump(out, open(Path(__file__).with_name(('dose_summary.json' if DS == 'TON_IoT' else f'dose_summary_{DS}.json') if MODEL == 'rf' else f'dose_summary_{DS}_xgb.json'), 'w'), indent=1)
    for lv, L in out['levels'].items():
        print(f"level {lv} ({L['n_cells']} cells)  n_sig {L['n_sig']:.1f}  added {L['n_added']:.0f}")
        for a in ('exhaustive', 'greedy'):
            print(f'   {a:10s} ' + ' '.join(f"{r} {L[a][r]:.3f}" for r in ['original'] + RULES))
    for k, t in out['trend'].items():
        print(f"{k:16s} rho {t['rho']:+.2f} p {t['p']:.2g}  gain L1 {t['gain_l1']}  L3 {t['gain_l3']}  seeds up {t['n_seed_up']}/{t['n_seed']}")


if __name__ == '__main__':
    main()
