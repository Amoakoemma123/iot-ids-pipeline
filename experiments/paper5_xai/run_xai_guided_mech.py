"""P5 (JISA review, 2026-12-02): mechanism ablation of field-ordered hardening + matched-budget feasible A2PM.

The review asked whether ordered search helps because every counterfactual changes the top-ranked group, or merely
because ordered counterfactuals change more groups (k); whether ANY fixed order helps (random-order null); whether
the feasible A2PM arm lost only through its small size; and how the gain scales with the budget.

Rebuilds budget, candidates and TreeSHAP exactly as run_xai_guided_controls.py (same random streams; asserted), then
adds, at the same per-class budget n_c and with the same acceptance rule (generation pool A, support A):
  ord_random    a random fixed group order per record (prefix search, as every ordered arm)        - order null
  top_rand      the SHAP top group first; further groups drawn at random from the rest            - top group, no order
  cf_kmatch     random group subsets whose k distribution per class equals that of ord_shap       - k, no top group
  all_groups    every controllable group copied from one donor (k = max)                          - largest change
  cf_random_half / ord_shap_half   the first half (per class) of the unguided / SHAP-ordered sets - budget 0.5 n_c
  a2pm_feas_full  A2PM feasible evasions drawn from all detected training attacks until n_c        - matched A2PM
The new models face the five attacks of the controls with the same query records, donors and random streams, so
their outcomes pair with controls.json. UNSW-NB15 (two groups) runs only a2pm_feas_full and the half-budget arms.

--model xgb (2026-12-04): the four mechanism arms (ord_random, top_rand, cf_kmatch, all_groups) for the XGBoost
models of run_xai_guided_controls --model xgb; budget, candidates, SHAP order and query records reproduce
controls_xgb.json (asserted). No half-budget or A2PM arms. Output mech_xgb.json.

    python -m experiments.paper5_xai.run_xai_guided_mech --dataset TON_IoT [--seeds ...] [--smoke] [--model xgb]
Output: results_guided/<ds>/seed<s>/mech.json
"""
import argparse, gc, json, sys, time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.paper5_xai.run_xai_v3 import load_data, load_rf, attacker_groups, Support, cf_search, N_HARD_GEN, CF_TRIES
from experiments.paper5_xai.run_xai_v2 import save
from experiments.paper5_xai.run_xai_transfer import attack_greedy, attack_interp
from experiments.paper5_xai.run_xai_guided import N_CAND, N_BG, N_DONOR, tree_shap, reliance
from experiments.paper5_xai.run_xai_guided_controls import attack_exhaustive, gen_ordered, N_DONOR_EXH
from experiments.paper5_xai.run_xai_guided_a2pm import a2pm_method, A2PM_ITER, A2PM_PATIENCE

OUT_ROOT = ROOT / 'experiments' / 'paper5_xai' / 'results_guided'
SMOKE = False
MODEL = 'rf'        # --model xgb: mechanism arms for the XGBoost controls -> mech_xgb.json
FIXEDK = False      # --fixed-k: only the fixed-k arms (ord_k<k>, rand_k<k>, k < number of groups) -> mech_k.json
ATT =('random', 'greedy', 'interp', 'shap', 'exhaustive')
A2_MAX_FACTOR = 40       # A2PM full: at most 40 x N_HARD_GEN detected training attacks tried per class


def search_fn(x, target, groups, donors, rng, support, fn, choose, ks, tries=CF_TRIES):
    """cf_search with a custom group chooser: for k in ks (ascending), `tries` candidates with groups choose(k, rng)."""
    for k in ks:
        cand = np.repeat(x[None], tries, 0); chosen = []
        for t in range(tries):
            gs = choose(k, rng)
            d = donors[rng.integers(len(donors))]
            for g in gs:
                cand[t, groups[g][1]] = d[groups[g][1]]
            chosen.append(gs)
        hit = (fn(cand).argmax(1) == target) & support.ok(cand)
        if hit.any():
            return k, cand[int(np.argmax(hit))]
    return None, None


def gen_custom(rf, D, cand_idx, cand_cls, budget, attack_classes, groups, poolA, supA, seed, make_choose, ks_of=None, stream=6000):
    """= gen_ordered (random record order, prng seed+9000; search stream grng) with a custom chooser per record.
    ks_of(ci) -> list of admissible k (ascending) for the next record of class ci, or None to skip; called after
    each acceptance through the returned callback."""
    normal, nf, G = D['normal'], len(D['feat']), len(groups)
    grng = np.random.default_rng(seed + stream)
    prng = np.random.default_rng(seed + 9000)
    X_, y_, k_ = [], [], []
    for ci in attack_classes:
        m = prng.permutation(np.where(cand_cls == ci)[0])
        got = 0
        for j in m:
            if got >= budget[ci]:
                break
            ks = ks_of(ci) if ks_of else list(range(1, G + 1))
            if not ks:
                break
            k, z = search_fn(D['X_tr'][cand_idx[j]], normal, groups, poolA, grng, supA, rf.predict_proba, make_choose(j), ks)
            if k is not None:
                X_.append(z); y_.append(ci); k_.append(int(k)); got += 1
                if ks_of:
                    ks_of(ci, used=k)
    return np.array(X_).reshape(-1, nf), np.array(y_, int), k_


def half(arm, attack_classes):
    X, y, k = arm
    keep = np.zeros(len(y), bool)
    for ci in attack_classes:
        idx = np.where(y == ci)[0]
        keep[idx[: len(idx) // 2]] = True
    return X[keep], y[keep], [kk for kk, kp in zip(k, keep) if kp] if k is not None else None


def run(D, ds, seed):
    from sklearn.base import clone
    from sklearn.metrics import f1_score
    t_start = time.time()
    seed_dir = OUT_ROOT / ds / f'seed{seed}'
    XGB = MODEL == 'xgb'
    ctl = json.loads((seed_dir / ('controls_xgb.json' if XGB else 'controls.json')).read_text())
    ref = dict(budget=ctl['budget'], records=dict(test_idx=ctl['test_idx'])) if XGB else json.loads((seed_dir / 'guided.json').read_text())
    groups = attacker_groups(ds, D['feat'])
    nf, normal, G = len(D['feat']), D['normal'], len(groups)
    full = ds == 'TON_IoT'
    benign = D['X_tr'][D['y_tr'] == normal]
    rng = np.random.default_rng(seed + 1000)                       # = controls: pools, budget, candidates
    perm = rng.permutation(len(benign)); poolA, poolB = benign[perm[::2]], benign[perm[1::2]]
    supA, supB = Support(poolA, seed), Support(poolB, seed + 1)
    bg = D['X_tr'][np.random.default_rng(seed + 5).choice(len(D['X_tr']), N_BG, replace=False)]
    attack_classes = [ci for ci in range(len(D['classes'])) if ci != normal]
    if XGB:
        import joblib
        import experiments.paper5_xai.run_xai_v3 as X3
        rf = joblib.load(X3.SEED_MODELS / ds / f'xgb_s{seed}.pkl')     # trained by run_xai_guided_controls --model xgb
    else:
        rf = load_rf(ds, seed)
    pred_tr = rf.predict(D['X_tr'])
    timing = {}

    # ---- budget + candidates + SHAP (= controls) ---------------------------------------------------------------
    t0 = time.time()
    cf_r, y_r, k_r = [], [], []
    for ci in attack_classes:
        pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
        for ti in rng.choice(pool, min(N_HARD_GEN, len(pool)), replace=False) if len(pool) else []:
            r = cf_search(rf.predict_proba, D['X_tr'][ti], normal, groups, poolA, rng, supA)
            if r['k'] is not None:
                cf_r.append(r['x_cf']); y_r.append(ci); k_r.append(int(r['k']))
    y_r = np.array(y_r, int); budget = {ci: int((y_r == ci).sum()) for ci in attack_classes}
    if not SMOKE:
        assert {D['classes'][c]: v for c, v in budget.items()} == ref['budget'], 'budget not reproduced'
        assert k_r == ctl['k']['cf_random'], 'cf_random not reproduced'
    timing['budget'] = time.time() - t0
    cand_idx, cand_cls = [], []
    for ci in attack_classes:
        pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
        if len(pool):
            c = rng.choice(pool, min(N_CAND, len(pool)), replace=False); cand_idx.extend(c); cand_cls.extend([ci] * len(c))
    cand_idx, cand_cls = np.array(cand_idx), np.array(cand_cls)
    arms = {}
    repro = {}
    if True:                                                     # SHAP order needed on both datasets (half arm)
        t0 = time.time()
        _, GA_tr = reliance(tree_shap(rf, bg, D['X_tr'][cand_idx], nf), groups)
        timing['shap_train'] = time.time() - t0
        shap_ord = [list(np.argsort(-GA_tr[j], kind='stable')) for j in range(len(cand_idx))]
        ord_shap = gen_ordered(rf, D, cand_idx, cand_cls, budget, attack_classes, groups, poolA, supA, seed, lambda j: shap_ord[j])
        if not SMOKE:
            repro['ord_shap_k_equal'] = ord_shap[2] == ctl['k']['ord_shap']
            assert repro['ord_shap_k_equal'], 'ord_shap not reproduced'
        print(f'  budget {sum(budget.values())}, reproduced (SHAP {timing["shap_train"]:.0f}s)', flush=True)
        if not FIXEDK and not XGB:
            arms['cf_random_half'] = half((np.array(cf_r).reshape(-1, nf), y_r, k_r), attack_classes)
            arms['ord_shap_half'] = half(ord_shap, attack_classes)

    if FIXEDK:
        # ---- fixed-k ablation: every counterfactual changes exactly k groups; SHAP top-k vs k random groups -------
        # (k = G is 'all_groups' of the mech run). Separate grng streams per arm so arms do not share draws.
        for k in range(1, G):
            t0 = time.time()
            arms[f'ord_k{k}'] = gen_custom(rf, D, cand_idx, cand_cls, budget, attack_classes, groups, poolA, supA, seed,
                                           lambda j, k=k: (lambda kk, r: list(shap_ord[j][:kk])),
                                           ks_of=lambda ci, used=None, k=k: None if used else [k], stream=6100 + k)
            timing[f'gen_ord_k{k}'] = time.time() - t0
            t0 = time.time()
            arms[f'rand_k{k}'] = gen_custom(rf, D, cand_idx, cand_cls, budget, attack_classes, groups, poolA, supA, seed,
                                            lambda j: (lambda kk, r: list(r.choice(G, kk, replace=False))),
                                            ks_of=lambda ci, used=None, k=k: None if used else [k], stream=6200 + k)
            timing[f'gen_rand_k{k}'] = time.time() - t0

    if full and not FIXEDK:
        # ---- mechanism arms ------------------------------------------------------------------------------------
        orng = np.random.default_rng(seed + 9700)
        rand_ord = [list(orng.permutation(G)) for _ in range(len(cand_idx))]
        t0 = time.time()
        arms['ord_random'] = gen_ordered(rf, D, cand_idx, cand_cls, budget, attack_classes, groups, poolA, supA, seed,
                                         lambda j: rand_ord[j])
        timing['gen_ord_random'] = time.time() - t0

        def top_rand(j):
            top, rest = shap_ord[j][0], shap_ord[j][1:]
            return lambda k, r: [top] + list(r.choice(rest, k - 1, replace=False))
        t0 = time.time()
        arms['top_rand'] = gen_custom(rf, D, cand_idx, cand_cls, budget, attack_classes, groups, poolA, supA, seed, top_rand)
        timing['gen_top_rand'] = time.time() - t0

        # k-matched: per class, quotas = the k counts of ord_shap; a record may only use k with quota left
        quota = {ci: {k: int(v) for k, v in zip(*np.unique(ctl['k_by_class']['ord_shap'][D['classes'][ci]], return_counts=True))}
                 for ci in attack_classes}

        def ks_of(ci, used=None):
            if used is not None:
                quota[ci][used] -= 1; return None
            return sorted(k for k, v in quota[ci].items() if v > 0)
        t0 = time.time()
        arms['cf_kmatch'] = gen_custom(rf, D, cand_idx, cand_cls, budget, attack_classes, groups, poolA, supA, seed,
                                       lambda j: (lambda k, r: list(r.choice(G, k, replace=False))), ks_of=ks_of)
        timing['gen_cf_kmatch'] = time.time() - t0
        t0 = time.time()
        arms['all_groups'] = gen_custom(rf, D, cand_idx, cand_cls, budget, attack_classes, groups, poolA, supA, seed,
                                        lambda j: (lambda k, r: list(range(G))), ks_of=lambda ci, used=None: None if used else [G])
        timing['gen_all_groups'] = time.time() - t0

    # ---- A2PM, feasible evasions at the full budget --------------------------------------------------------------
    t0 = time.time()
    method = a2pm_method(D, sorted({i for _, idx in groups for i in idx}), seed + 12000)
    arng = np.random.default_rng(seed + 11500)
    a2X, a2y, a2stats = [], [], {}
    for ci in ([] if (FIXEDK or XGB) else attack_classes):
        pool = arng.permutation(np.where((D['y_tr'] == ci) & (pred_tr == ci))[0])[: N_HARD_GEN * A2_MAX_FACTOR]
        got = tried = pos = 0
        while got < budget[ci] and pos < len(pool):
            b = pool[pos: pos + 200]; pos += len(b); tried += len(b)
            Xa = method.generate(rf, D['X_tr'][b].copy(), y=np.full(len(b), ci), y_target=np.full(len(b), normal),
                                 iterations=A2PM_ITER, patience=A2PM_PATIENCE)
            ok = (rf.predict(Xa) == normal) & supA.ok(Xa)
            for z in Xa[ok][: budget[ci] - got]:
                a2X.append(z); a2y.append(ci); got += 1
        a2stats[D['classes'][ci]] = dict(budget=budget[ci], added=got, tried=tried)
    if not FIXEDK and not XGB:
        arms['a2pm_feas_full'] = (np.array(a2X).reshape(-1, nf), np.array(a2y, int), None)
        timing['gen_a2pm_feas_full'] = time.time() - t0
    for n, a in arms.items():
        print(f'  {n}: {len(a[1])} added' + (f', mean k {np.mean(a[2]):.2f}' if a[2] else ''), flush=True)

    # ---- retrain, query records, attacks (= controls new models) ----------------------------------------------
    models, clean = {}, {}
    for n, (Xa, ya, _) in arms.items():
        m = clone(rf)
        if SMOKE:
            m.set_params(n_estimators=10)
        m.fit(np.vstack([D['X_tr_sm'], Xa]), np.concatenate([D['y_tr_sm'], ya]))
        p = m.predict(D['X_te'])
        clean[n] = dict(macro_f1=float(f1_score(D['y_te'], p, average='macro')), benign_fpr=float((p[D['y_te'] == normal] != normal).mean()))
        models[n] = (m, p)
    common = ref['records']['test_idx'][: 12 if SMOKE else None]
    det = {n: [bool(p[t] == D['y_te'][t]) for t in common] for n, (_, p) in models.items()}
    Xc = D['X_te'][common]
    ben_te = D['X_te'][D['y_te'] == normal]
    drng = np.random.default_rng(seed + 4000)
    donors = [ben_te[drng.choice(len(ben_te), N_DONOR, replace=False)] for _ in ref['records']['test_idx']][:len(common)]
    xrng = np.random.default_rng(seed + 4500)
    donors_exh = [np.vstack([d, poolB[xrng.choice(len(poolB), N_DONOR_EXH, replace=False)]]) for d in donors]
    subsets = [c for k in range(1, G + 1) for c in combinations(range(G), k)]
    out = {a: {} for a in ATT}
    for n, (m, _) in models.items():
        t0 = time.time()
        erng = np.random.default_rng(seed + 2000)
        out['random'][n] = [cf_search(m.predict_proba, x, normal, groups, poolB, erng, supB)['k'] is not None for x in Xc]
        out['greedy'][n] = [attack_greedy(m, x, groups, d, supB, normal) for x, d in zip(Xc, donors)]
        out['interp'][n] = [attack_interp(m, x, groups, d, supB, normal) for x, d in zip(Xc, donors)]
        _, GAm = reliance(tree_shap(m, bg, Xc, nf), groups)
        srng = np.random.default_rng(seed + 8000)
        out['shap'][n] = [cf_search(m.predict_proba, x, normal, groups, poolB, srng, supB,
                                    order=list(np.argsort(-ga, kind='stable')))['k'] is not None for x, ga in zip(Xc, GAm)]
        out['exhaustive'][n] = [attack_exhaustive(m, x, groups, d, supB, normal, subsets) for x, d in zip(Xc, donors_exh)]
        timing[f'att_{n}'] = time.time() - t0
        print(f'    {n:15s} ' + '  '.join(f'{a} {np.mean([v for v, d in zip(out[a][n], det[n]) if d]):.3f}' for a in ATT)
              + f'  ({timing[f"att_{n}"]:.0f}s)', flush=True)
    res = dict(dataset=ds, seed=seed, budget={D['classes'][c]: v for c, v in budget.items()},
               n_added={n: int(len(a[1])) for n, a in arms.items()},
               k={n: a[2] for n, a in arms.items() if a[2] is not None}, a2pm_full=a2stats, repro=repro, clean=clean,
               test_idx=[int(t) for t in common], detected=det,
               attacks={a: {n: [bool(v) for v in vals] for n, vals in per.items()} for a, per in out.items()},
               timing=timing, _seconds=time.time() - t_start)
    del models, rf; gc.collect()
    return res


def main():
    global OUT_ROOT, SMOKE, N_HARD_GEN, N_CAND, N_DONOR, N_DONOR_EXH, FIXEDK, MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='TON_IoT', choices=['TON_IoT', 'UNSW_NB15'])
    ap.add_argument('--seeds', default=None)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--fixed-k', action='store_true', help='fixed-k ablation (SHAP top-k vs k random groups) -> mech_k.json')
    ap.add_argument('--model', default='rf', choices=['rf', 'xgb'])
    a = ap.parse_args()
    seeds = [int(s) for s in (a.seeds or ('42,43,44,45,46' if a.dataset == 'TON_IoT' else '42,43,44')).split(',')]
    out_root = OUT_ROOT
    if a.smoke:
        SMOKE = True
        out_root = OUT_ROOT.parent / 'results_guided_smoke'
        N_HARD_GEN, N_CAND, N_DONOR, N_DONOR_EXH = 8, 20, 5, 5
    FIXEDK, MODEL = a.fixed_k, a.model
    if MODEL == 'xgb' and (FIXEDK or a.dataset != 'TON_IoT'):
        raise SystemExit('--model xgb: TON_IoT mechanism arms only')
    fname = 'mech_k.json' if FIXEDK else ('mech_xgb.json' if MODEL == 'xgb' else 'mech.json')
    D = load_data(a.dataset)
    for s in seeds:
        f = out_root / a.dataset / f'seed{s}' / fname
        if f.exists():
            print(f'seed {s}: done'); continue
        print(f'\n===== {a.dataset} seed {s} {fname}', flush=True)
        save(run(D, a.dataset, s), f)


if __name__ == '__main__':
    main()
