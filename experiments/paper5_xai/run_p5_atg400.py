"""P5 JCST revision (2026-12-24, review fix): greedy adversarial training with the SAME donor count as the selection
rules (N_GEN_DONOR = 400 pool-A donors per training record instead of run_xai_guided.N_DONOR_GEN = 50), so that the
baseline gets the same search effort per record. Same budget, pools, query records, donors and attacks as
run_p5_compare.py (outcomes pair with which.json / compare.json).

    python -m experiments.paper5_xai.run_p5_atg400 --dataset TON_IoT [--seeds 42,...]
Output: results_guided/<ds>/seed<s>/compare_atg400.json
"""
import argparse, gc, json, sys, time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.paper5_xai.run_xai_v3 import load_data, load_rf, attacker_groups, Support, N_HARD_GEN
from experiments.paper5_xai.run_xai_v2 import save
from experiments.paper5_xai.run_xai_transfer import attack_greedy
from experiments.paper5_xai.run_xai_guided_controls import attack_exhaustive, N_DONOR_EXH
from experiments.paper5_xai.run_xai_guided import N_DONOR, greedy_cf
from experiments.paper5_xai.run_p5_rsa import AT_FACTOR, N_GEN_DONOR
from experiments.paper5_xai.run_p5_compare import fit_aug

OUT_ROOT = ROOT / 'experiments' / 'paper5_xai' / 'results_guided'


def run(D, ds, seed):
    from sklearn.metrics import f1_score
    t_start = time.time()
    seed_dir = OUT_ROOT / ds / f'seed{seed}'
    ref = json.loads((seed_dir / 'guided.json').read_text())
    which = json.loads((seed_dir / 'which.json').read_text())
    groups = attacker_groups(ds, D['feat'])
    nf, normal, G, K = len(D['feat']), D['normal'], len(groups), len(D['classes'])
    subsets = [c for k in range(1, G + 1) for c in combinations(range(G), k)]
    benign = D['X_tr'][D['y_tr'] == normal]
    rng = np.random.default_rng(seed + 1000)
    perm = rng.permutation(len(benign)); poolA, poolB = benign[perm[::2]], benign[perm[1::2]]
    supA, supB = Support(poolA, seed), Support(poolB, seed + 1)
    base = load_rf(ds, seed)
    cidx = {c: i for i, c in enumerate(D['classes'])}
    budget = {cidx[c]: v for c, v in ref['budget'].items()}
    pred_tr = base.predict(D['X_tr'])
    attack_classes = [ci for ci in range(K) if ci != normal]
    t0 = time.time()
    arng = np.random.default_rng(seed + 7000)
    at_X, at_y, tried = [], [], 0
    for ci in attack_classes:
        pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
        got = 0
        for ti in arng.permutation(pool)[: N_HARD_GEN * AT_FACTOR]:
            if got >= budget[ci]:
                break
            tried += 1
            z = greedy_cf(base, D['X_tr'][ti], groups, poolA[arng.choice(len(poolA), N_GEN_DONOR, replace=False)], supA, normal)
            if z is not None:
                at_X.append(z); at_y.append(ci); got += 1
    m = fit_aug(base, D, [np.array(at_X).reshape(-1, nf)], [np.array(at_y, int)])
    t_gen = time.time() - t0
    common = which['test_idx']
    p = m.predict(D['X_te'])
    clean = dict(macro_f1=float(f1_score(D['y_te'], p, average='macro')),
                 benign_fpr=float((p[D['y_te'] == normal] != normal).mean()),
                 binary_f1=float(f1_score(D['y_te'] != normal, p != normal)))
    det = [bool(p[t] == D['y_te'][t]) for t in common]
    Xc = D['X_te'][common]
    ben_te = D['X_te'][D['y_te'] == normal]
    drng = np.random.default_rng(seed + 4000)
    donors = [ben_te[drng.choice(len(ben_te), N_DONOR, replace=False)] for _ in ref['records']['test_idx']][:len(common)]
    xrng = np.random.default_rng(seed + 4500)
    donors_exh = [np.vstack([d, poolB[xrng.choice(len(poolB), N_DONOR_EXH, replace=False)]]) for d in donors]
    ex = [attack_exhaustive(m, x, groups, d, supB, normal, subsets) for x, d in zip(Xc, donors_exh)]
    gr = [attack_greedy(m, x, groups, d, supB, normal) for x, d in zip(Xc, donors)]
    print(f'  at_greedy400: added {len(at_y)} from {tried} tried ({t_gen:.0f}s); exhaustive '
          f'{np.mean([v for v, d in zip(ex, det) if d]):.3f} FPR {clean["benign_fpr"]:.4f}', flush=True)
    res = dict(dataset=ds, seed=seed, n_donor=N_GEN_DONOR, n_added=len(at_y), tried=tried, clean={'at_greedy400': clean},
               test_idx=[int(t) for t in common], detected={'at_greedy400': det},
               attacks={'exhaustive': {'at_greedy400': [bool(v) for v in ex]}, 'greedy': {'at_greedy400': [bool(v) for v in gr]}},
               _seconds=time.time() - t_start)
    del m, base; gc.collect()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='TON_IoT')
    ap.add_argument('--seeds', default='42,43,44,45,46')
    a = ap.parse_args()
    D = load_data(a.dataset)
    for s in [int(x) for x in a.seeds.split(',')]:
        f = OUT_ROOT / a.dataset / f'seed{s}' / 'compare_atg400.json'
        if f.exists():
            print(f'seed {s}: done'); continue
        print(f'\n===== {a.dataset} seed {s} at_greedy400', flush=True)
        save(run(D, a.dataset, s), f)


if __name__ == '__main__':
    main()
