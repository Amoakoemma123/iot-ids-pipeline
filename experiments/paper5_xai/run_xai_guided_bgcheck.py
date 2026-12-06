"""P5 (JISA review): is the SHAP group order of the hardening (background N_BG = 25 records) stable?

For the scored training candidates of one seed (same candidates as run_xai_guided_controls), recompute the group
attribution mass with two further 25-record backgrounds and one 200-record background (the background of the
explanation-quality analysis) and report how often the top group and the full group order agree with the order used.

    python -m experiments.paper5_xai.run_xai_guided_bgcheck --dataset TON_IoT --seed 42
Output: results_guided/<ds>/seed<s>/bgcheck.json
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.paper5_xai.run_xai_v3 import load_data, load_rf, attacker_groups, Support, cf_search, N_HARD_GEN
from experiments.paper5_xai.run_xai_v2 import save
from experiments.paper5_xai.run_xai_guided import N_CAND, N_BG, tree_shap, reliance

OUT_ROOT = ROOT / 'experiments' / 'paper5_xai' / 'results_guided'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='TON_IoT', choices=['TON_IoT', 'UNSW_NB15'])
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    ds, seed = a.dataset, a.seed
    D = load_data(ds)
    groups = attacker_groups(ds, D['feat'])
    nf, normal = len(D['feat']), D['normal']
    benign = D['X_tr'][D['y_tr'] == normal]
    rng = np.random.default_rng(seed + 1000)                     # = controls: pools, budget search, candidates
    perm = rng.permutation(len(benign)); poolA = benign[perm[::2]]
    supA = Support(poolA, seed)
    attack_classes = [ci for ci in range(len(D['classes'])) if ci != normal]
    rf = load_rf(ds, seed)
    pred_tr = rf.predict(D['X_tr'])
    for ci in attack_classes:
        pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
        for ti in rng.choice(pool, min(N_HARD_GEN, len(pool)), replace=False) if len(pool) else []:
            cf_search(rf.predict_proba, D['X_tr'][ti], normal, groups, poolA, rng, supA)
    cand_idx = []
    for ci in attack_classes:
        pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
        if len(pool):
            cand_idx.extend(rng.choice(pool, min(N_CAND, len(pool)), replace=False))
    Xc = D['X_tr'][np.array(cand_idx)]
    bgs = {'used_25': np.random.default_rng(seed + 5).choice(len(D['X_tr']), N_BG, replace=False),
           'alt1_25': np.random.default_rng(seed + 31).choice(len(D['X_tr']), N_BG, replace=False),
           'alt2_25': np.random.default_rng(seed + 32).choice(len(D['X_tr']), N_BG, replace=False),
           'bg_200': np.random.default_rng(seed + 33).choice(len(D['X_tr']), 200, replace=False)}
    orders, secs = {}, {}
    for name, idx in bgs.items():
        t0 = time.time()
        _, GA = reliance(tree_shap(rf, D['X_tr'][idx], Xc, nf), groups)
        orders[name] = [list(np.argsort(-g, kind='stable')) for g in GA]
        secs[name] = time.time() - t0
        print(f'  {name}: {secs[name]:.0f}s', flush=True)
    ref = orders['used_25']
    res = dict(dataset=ds, seed=seed, n=len(ref), seconds=secs,
               agree={n: dict(top1=float(np.mean([o[0] == r[0] for o, r in zip(v, ref)])),
                              same=float(np.mean([o == r for o, r in zip(v, ref)])))
                      for n, v in orders.items() if n != 'used_25'})
    print(res['agree'], flush=True)
    save(res, OUT_ROOT / ds / f'seed{seed}' / 'bgcheck.json')


if __name__ == '__main__':
    main()
