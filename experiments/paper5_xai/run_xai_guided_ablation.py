"""
run_xai_guided_ablation.py - which part of the explanation guidance helps? (Paper 5, TNSM rewrite, 2026-11-30)

cf_guided in run_xai_guided.py uses the attributions twice: (a) detected training attacks are taken in order of
attackable reliance R (highest first), and (b) each record's attacker-controllable groups are tried in its
attribution order. Two ablations, same per-class budget, same candidates, same acceptance rule:
  guided_rec   (a) only: highest-R records first, random group subsets (cf_search without order)
  guided_grp   (b) only: candidates in random order, attribution-ordered groups
The budget, SHAP candidates and query records are rebuilt with the identical random streams of run_xai_guided
(rng seed+1000 is consumed only by the budget, candidate and query draws there), the query list is checked against
the saved guided.json, and the two models are attacked with the same four searches and donors. Records that a
new model does not detect are excluded from all comparisons (the saved outcomes are subset to match).

    python -m experiments.paper5_xai.run_xai_guided_ablation [--dataset TON_IoT] [--seeds 42,43,44]
Output: results_guided/<ds>/seed<s>/ablation.json
"""
import argparse, gc, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import experiments.paper5_xai.run_xai_v3 as X3
from experiments.paper5_xai.run_xai_v3 import load_data, load_rf, attacker_groups, Support, cf_search, N_HARD_GEN, N_CF
from experiments.paper5_xai.run_xai_v2 import save
from experiments.paper5_xai.run_xai_transfer import attack_greedy, attack_interp, mcnemar
from experiments.paper5_xai.run_xai_guided import N_CAND, N_BG, N_DONOR, tree_shap, reliance

OUT_ROOT = ROOT / 'experiments' / 'paper5_xai' / 'results_guided'
ATT = ('random', 'greedy', 'interp', 'shap')


def run(D, seed):
    from sklearn.base import clone
    from sklearn.metrics import f1_score
    t_start = time.time()
    ref = json.loads((OUT_ROOT / D['ds'] / f'seed{seed}' / 'guided.json').read_text())
    groups = attacker_groups(D['ds'], D['feat'])
    G, nf, normal = len(groups), len(D['feat']), D['normal']
    benign = D['X_tr'][D['y_tr'] == normal]
    rng = np.random.default_rng(seed + 1000)
    perm = rng.permutation(len(benign)); poolA, poolB = benign[perm[::2]], benign[perm[1::2]]
    supA, supB = Support(poolA, seed), Support(poolB, seed + 1)
    bg = D['X_tr'][np.random.default_rng(seed + 5).choice(len(D['X_tr']), N_BG, replace=False)]
    attack_classes = [ci for ci in range(len(D['classes'])) if ci != normal]
    rf = load_rf(D['ds'], seed)
    pred_tr = rf.predict(D['X_tr'])

    # budget: identical to run_xai_guided step 1 (consumes rng identically)
    y_r = []
    for ci in attack_classes:
        pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
        for ti in rng.choice(pool, min(N_HARD_GEN, len(pool)), replace=False) if len(pool) else []:
            if cf_search(rf.predict_proba, D['X_tr'][ti], normal, groups, poolA, rng, supA)['k'] is not None:
                y_r.append(ci)
    y_r = np.array(y_r, int); budget = {ci: int((y_r == ci).sum()) for ci in attack_classes}
    assert {D['classes'][c]: v for c, v in budget.items()} == ref['budget'], 'budget not reproduced'

    cand_idx, cand_cls = [], []
    for ci in attack_classes:
        pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
        if len(pool):
            c = rng.choice(pool, min(N_CAND, len(pool)), replace=False); cand_idx.extend(c); cand_cls.extend([ci] * len(c))
    cand_idx, cand_cls = np.array(cand_idx), np.array(cand_cls)
    t0 = time.time()
    R_tr, GA_tr = reliance(tree_shap(rf, bg, D['X_tr'][cand_idx], nf), groups)
    print(f'  budget {sum(budget.values())}, SHAP {time.time() - t0:.0f}s', flush=True)

    arms = {}
    for name, rec_order, grp_order in (('guided_rec', 'R', False), ('guided_grp', 'random', True)):
        grng = np.random.default_rng(seed + 6000)
        prng = np.random.default_rng(seed + 9000)
        X_, y_ = [], []
        for ci in attack_classes:
            m = np.where(cand_cls == ci)[0]
            m = m[np.argsort(-R_tr[m], kind='stable')] if rec_order == 'R' else prng.permutation(m)
            got = 0
            for j in m:
                if got >= budget[ci]:
                    break
                order = list(np.argsort(-GA_tr[j], kind='stable')) if grp_order else None
                r = cf_search(rf.predict_proba, D['X_tr'][cand_idx[j]], normal, groups, poolA, grng, supA, order=order)
                if r['k'] is not None:
                    X_.append(r['x_cf']); y_.append(ci); got += 1
        arms[name] = (np.array(X_).reshape(-1, nf), np.array(y_, int))
        print(f'  {name}: {len(y_)} added', flush=True)

    models = {}
    for name, (Xa, ya) in arms.items():
        m = clone(rf); m.fit(np.vstack([D['X_tr_sm'], Xa]), np.concatenate([D['y_tr_sm'], ya])); models[name] = m
    clean = {}
    for n, m in models.items():
        p = m.predict(D['X_te'])
        clean[n] = dict(macro_f1=float(f1_score(D['y_te'], p, average='macro')),
                        benign_fpr=float((p[D['y_te'] == normal] != normal).mean()))
    common = ref['records']['test_idx']
    det = np.array([all(models[n].predict(D['X_te'][[t]])[0] == D['y_te'][t] for n in models) for t in common])
    keep = [t for t, d in zip(common, det) if d]

    # donors exactly as in run_xai_guided (one draw per common record, in order)
    ben_te = D['X_te'][D['y_te'] == normal]
    drng = np.random.default_rng(seed + 4000)
    donors_all = [ben_te[drng.choice(len(ben_te), N_DONOR, replace=False)] for _ in common]
    Xc = D['X_te'][common]
    out = {a: {} for a in ATT}
    for n, m in models.items():
        t0 = time.time()
        erng = np.random.default_rng(seed + 2000)
        out['random'][n] = [cf_search(m.predict_proba, x, normal, groups, poolB, erng, supB)['k'] is not None for x in Xc]
        out['greedy'][n] = [attack_greedy(m, x, groups, d, supB, normal) for x, d in zip(Xc, donors_all)]
        out['interp'][n] = [attack_interp(m, x, groups, d, supB, normal) for x, d in zip(Xc, donors_all)]
        _, GAm = reliance(tree_shap(m, bg, Xc, nf), groups)
        srng = np.random.default_rng(seed + 8000)
        out['shap'][n] = [cf_search(m.predict_proba, x, normal, groups, poolB, srng, supB,
                                    order=list(np.argsort(-ga, kind='stable')))['k'] is not None for x, ga in zip(Xc, GAm)]
        print(f'    {n:11s} ' + '  '.join(f'{a} {np.mean(out[a][n]):.3f}' for a in ATT) + f'  ({time.time() - t0:.0f}s)', flush=True)
    for n in models:
        out.setdefault('union', {})[n] = list(np.any([out[a][n] for a in ATT], 0))
    for a in list(out):
        for n in ('original', 'cf_random', 'cf_guided', 'at_greedy'):
            out[a][n] = ref[a][n]['evaded']
    res = dict(n_query_all=len(common), n_query=len(keep), detected_mask=[bool(x) for x in det],
               n_added={n: int(len(y)) for n, (X_, y) in arms.items()}, clean=clean)
    for a, per in out.items():
        sub = {n: [v for v, d in zip(vals, det) if d] for n, vals in per.items()}
        res[a] = {n: dict(evasion=float(np.mean(v)), evaded=[bool(x) for x in v]) for n, v in sub.items()}
        res[a]['mcnemar'] = {f'{x}_vs_{y}': dict(zip(('a_only', 'b_only', 'p'), mcnemar(sub[x], sub[y])))
                             for x in ('guided_rec', 'guided_grp') for y in ('cf_random', 'cf_guided')}
    res['_seconds'] = time.time() - t_start
    del models; gc.collect()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='TON_IoT', choices=['TON_IoT', 'UNSW_NB15'])
    ap.add_argument('--seeds', default='42,43,44')
    a = ap.parse_args()
    todo = [int(s) for s in a.seeds.split(',') if not (OUT_ROOT / a.dataset / f'seed{s}' / 'ablation.json').exists()]
    if not todo:
        print('nothing to do'); return
    D = load_data(a.dataset)
    for s in todo:
        print(f'\n===== {a.dataset} seed {s}', flush=True)
        res = run(D, s)
        save(res, OUT_ROOT / a.dataset / f'seed{s}' / 'ablation.json')
        print(f'  done in {res["_seconds"]:.0f}s', flush=True)
        gc.collect()
    X3._RAW.clear()


if __name__ == '__main__':
    main()
