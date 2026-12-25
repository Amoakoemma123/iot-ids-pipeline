"""P5 stage 2 (2026-12-23): reference file for run_p5_which.py on a dataset that never had the guided study.

run_p5_which.py reads two things from results_guided/<ds>/seed<s>/guided.json: the per-class augmentation budget and
the query records. This script rebuilds both with the same rules as run_xai_guided.py, step 1 and step 7:
  budget  - per attack class, N_HARD_GEN detected training attacks, unguided cf_search on pool A; budget = successes
  queries - per attack class, 2 * N_CF test records the ORIGINAL model detects (run_xai_guided also required every
            guided-study model to detect them; those models do not exist here - run_p5_which filters by detection
            per model anyway)
It also trains the RF seed models if missing (build_rf(seed), same pipeline and SMOTE data as the seed-42 baseline).
The file is written as guided.json with only those keys plus 'source' = this script, so it cannot be mistaken for a
guided-study result.

    python -m experiments.paper5_xai.prep_p5_which_ref --dataset CICIDS2017_P2 --seeds 42,43,44,45,46
"""
import argparse, gc, json, sys, time
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.paper5_xai.run_xai_v3 import (load_data, attacker_groups, Support, cf_search, model_paths,
                                               N_HARD_GEN, N_CF)

OUT_ROOT = ROOT / 'experiments' / 'paper5_xai' / 'results_guided'


def ensure_rf(D, ds, seed):
    from src.models import build_rf
    from sklearn.metrics import f1_score
    p = model_paths(ds, seed)[0]
    if p.exists():
        return joblib.load(p), None
    p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rf = build_rf(seed=seed); rf.fit(D['X_tr_sm'], D['y_tr_sm'])
    joblib.dump(rf, p)
    f1 = float(f1_score(D['y_te'], rf.predict(D['X_te']), average='macro'))
    print(f'  trained RF seed {seed}: macro-F1 {f1:.4f} ({time.time() - t0:.0f}s) -> {p}', flush=True)
    return rf, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--seeds', default='42,43,44,45,46')
    a = ap.parse_args()
    ds = a.dataset
    D = load_data(ds)
    groups = attacker_groups(ds, D['feat'])
    print(f'{ds}: {len(D["feat"])} features, groups ' + ', '.join(f'{g}={len(i)}' for g, i in groups), flush=True)
    normal = D['normal']
    attack_classes = [ci for ci in range(len(D['classes'])) if ci != normal]
    for seed in [int(s) for s in a.seeds.split(',')]:
        f = OUT_ROOT / ds / f'seed{seed}' / 'guided.json'
        rf, f1 = ensure_rf(D, ds, seed)
        if f.exists():
            print(f'seed {seed}: ref exists'); del rf; gc.collect(); continue
        t0 = time.time()
        benign = D['X_tr'][D['y_tr'] == normal]
        rng = np.random.default_rng(seed + 1000)                      # = run_xai_guided: pools, then budget draws
        perm = rng.permutation(len(benign)); poolA = benign[perm[::2]]
        supA = Support(poolA, seed)
        pred_tr = rf.predict(D['X_tr'])
        budget = {}
        for ci in attack_classes:
            pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
            got = 0
            for ti in rng.choice(pool, min(N_HARD_GEN, len(pool)), replace=False) if len(pool) else []:
                got += cf_search(rf.predict_proba, D['X_tr'][ti], normal, groups, poolA, rng, supA)['k'] is not None
            budget[D['classes'][ci]] = int(got)
        p_te = rf.predict(D['X_te'])
        q = []
        for ci in attack_classes:
            pool = np.where((D['y_te'] == ci) & (p_te == ci))[0]
            if len(pool):
                q.extend(int(t) for t in rng.choice(pool, min(2 * N_CF, len(pool)), replace=False))
        res = dict(source='prep_p5_which_ref.py (budget + queries only; no guided study)', dataset=ds, seed=seed,
                   groups=[g for g, _ in groups], budget=budget, rf_macro_f1=f1,
                   records=dict(test_idx=q, cls=[int(D['y_te'][t]) for t in q]), _seconds=time.time() - t0)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(res, indent=1))
        print(f'seed {seed}: budget {sum(budget.values())} {budget}  queries {len(q)}  ({res["_seconds"]:.0f}s)', flush=True)
        del rf; gc.collect()


if __name__ == '__main__':
    main()
