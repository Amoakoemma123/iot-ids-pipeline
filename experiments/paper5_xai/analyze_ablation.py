"""Pool the TON_IoT ablation (run_xai_guided_ablation.py) over seeds -> results_guided/ablation_summary.json"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent / 'results_guided'
SEEDS = (42, 43, 44)
ATT = ('random', 'greedy', 'interp', 'shap', 'union')
MODELS = ('original', 'cf_random', 'cf_guided', 'at_greedy', 'guided_rec', 'guided_grp')
PAIRS = [('guided_grp', 'cf_guided'), ('guided_grp', 'cf_random'), ('guided_grp', 'at_greedy'), ('guided_grp', 'guided_rec'),
         ('guided_rec', 'cf_random'), ('guided_rec', 'cf_guided'), ('cf_guided', 'cf_random')]


def main(ds='TON_IoT'):
    runs = {s: json.loads((ROOT / ds / f'seed{s}' / 'ablation.json').read_text()) for s in SEEDS}
    out = dict(n_query={s: r['n_query'] for s, r in runs.items()}, n_query_all={s: r['n_query_all'] for s, r in runs.items()},
               n_added={s: r['n_added'] for s, r in runs.items()}, clean={}, evasion={}, pooled_mcnemar={})
    for n in ('guided_rec', 'guided_grp'):
        out['clean'][n] = {k: float(np.mean([runs[s]['clean'][n][k] for s in SEEDS])) for k in ('macro_f1', 'benign_fpr')}
    for a in ATT:
        out['evasion'][a] = {n: dict(mean=float(np.mean([runs[s][a][n]['evasion'] for s in SEEDS])),
                                     per_seed=[runs[s][a][n]['evasion'] for s in SEEDS]) for n in MODELS}
        out['pooled_mcnemar'][a] = {}
        for x, y in PAIRS:
            xo = yo = 0
            for s in SEEDS:
                ex, ey = np.array(runs[s][a][x]['evaded']), np.array(runs[s][a][y]['evaded'])
                xo += int((ex & ~ey).sum()); yo += int((ey & ~ex).sum())
            p = binomtest(xo, xo + yo, 0.5).pvalue if xo + yo else 1.0
            out['pooled_mcnemar'][a][f'{x}_vs_{y}'] = dict(a_only=xo, b_only=yo, p=float(p))
    (ROOT / 'ablation_summary.json').write_text(json.dumps(out, indent=1))
    for a in ATT:
        print(a.ljust(7), '  '.join(f'{n} {out["evasion"][a][n]["mean"]:.3f}' for n in MODELS))
    for a in ATT:
        print(a, {k: (v['a_only'], v['b_only'], f'{v["p"]:.2g}') for k, v in out['pooled_mcnemar'][a].items()})
    print('clean', out['clean'], 'n_query', out['n_query'], out['n_query_all'])


if __name__ == '__main__':
    main()
