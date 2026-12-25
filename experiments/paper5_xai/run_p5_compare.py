"""P5 JCST revision (2026-12-23): published defences, iterated training, ablation and the leaf-coverage mechanism, on
the query records, donors and pools of run_p5_which.py (outcomes pair with which.json; RF only).

Arms (all at the per-class budget n_c of guided.json):
  cov_min      ablation: coverage restricted to the smallest-change copies of E(x) (same change size as 'min', so any
               gain over 'min' is due to leaf coverage, not to larger changes)
  r2_<rule>    two rounds at the same total budget (ceil(n_c/2) + floor(n_c/2)); round 2 regenerated against the
               round-1 model of the same rule, from records not used in round 1; rules min, any, worst, cov
  at_greedy    adversarial training with a score-guided greedy attack's first in-support evasion (Apruzzese et al. 2020
               style; run_xai_guided.greedy_cf, 50 pool-A donors)
  a2pm         A2PM as published (Vitorino et al. 2022; a2pm package): first n_c generated examples per class
  groot        GROOT robust random forest (Vos & Verwer 2021), benign vs attack, attacker features free
Mechanism: for the one-round picks of every rule (which.json rules + cov_min), the number of distinct (tree, leaf) pairs
of the base model that the picks reach, per added copy, and the mean pairwise leaf overlap of picks within a class.

    python -m experiments.paper5_xai.run_p5_compare --dataset TON_IoT [--seeds 42,...] [--smoke] [--no-groot]
Output: results_guided/<ds>/seed<s>/compare.json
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
from experiments.paper5_xai.run_xai_guided import N_DONOR, greedy_cf, N_DONOR_GEN
from experiments.paper5_xai.run_xai_guided_a2pm import a2pm_method, A2PM_ITER, A2PM_PATIENCE, MAX_TRY_FACTOR
from experiments.paper5_xai.run_p5_rsa import evasion_set, AT_FACTOR, N_GEN_DONOR, BinaryAsMulti, GROOT_PARAMS
from experiments.paper5_xai.run_p5_which import leaves

OUT_ROOT = ROOT / 'experiments' / 'paper5_xai' / 'results_guided'
SMOKE = False
RULES1 = ('min', 'any', 'worst', 'maxk', 'cov', 'cov_min')     # one-round picks (first five = which.json)
RULES2 = ('min', 'any', 'worst', 'cov')                         # two-round arms


def pick(rule, C, sid, ksz, pb, codes, seen, rrng):
    small = np.where(ksz[sid] == ksz[sid].min())[0]
    if rule == 'min':
        return int(small[rrng.integers(len(small))])
    if rule == 'any':
        return int(rrng.integers(len(C)))
    if rule == 'worst':
        return int(np.argmax(pb))
    if rule == 'maxk':
        large = np.where(ksz[sid] == ksz[sid].max())[0]
        return int(large[rrng.integers(len(large))])
    cand = small if rule == 'cov_min' else np.arange(len(C))
    new = (~np.isin(codes[cand], seen)).sum(1)
    best = cand[np.flatnonzero(new == new.max())]
    return int(best[rrng.integers(len(best))])


def generate(models, D, groups, subsets, poolA, supA, budget, seed, rules, used=None, rnd=1, seen=None):
    """One round. models: rule -> model (the same object for every rule in round 1, so E(x) is shared and the
    random stream reproduces run_p5_which.generate for min/any/worst/maxk/cov). Returns picks, records used and the
    base-model-free leaf codes of the picks under each rule's own model."""
    normal, nf = D['normal'], len(D['feat'])
    ksz = np.array([len(s) for s in subsets])
    shared = len({id(m) for m in models.values()}) == 1
    order_rng = np.random.default_rng(seed + 31000 + (0 if rnd == 1 else 1000 * rnd))
    picks = {r: ([], []) for r in rules}
    seen = seen if seen is not None else {r: np.zeros(0, np.int64) for r in rules}
    used_now = {r: set() for r in rules}
    preds = {id(m): m.predict(D['X_tr']) for m in {id(m): m for m in models.values()}.values()}
    for ci, b in budget.items():
        groups_of_rules = [tuple(rules)] if shared else [(r,) for r in rules]
        for rs in groups_of_rules:
            m = models[rs[0]]
            pred_tr = preds[id(m)]
            pool = order_rng.permutation(np.where((D['y_tr'] == ci) & (pred_tr == ci))[0])[: N_HARD_GEN * AT_FACTOR] \
                if shared else np.random.default_rng([seed, 31500, rnd, ci]).permutation(
                    np.where((D['y_tr'] == ci) & (pred_tr == ci))[0])[: N_HARD_GEN * AT_FACTOR]
            got = 0
            for ti in pool:
                if got >= b:
                    break
                if used is not None and int(ti) in used[rs[0]]:
                    continue
                rrng = np.random.default_rng([seed, 32000, int(ti)] + ([] if rnd == 1 else [rnd]))
                donors = poolA[rrng.choice(len(poolA), N_GEN_DONOR, replace=False)]
                C, sid = evasion_set(m, D['X_tr'][ti], groups, donors, supA, normal, subsets)
                if not len(C):
                    continue
                got += 1
                pb = m.predict_proba(C)[:, normal]
                L = leaves(m, C)
                codes = L + np.arange(L.shape[1], dtype=np.int64)[None] * (1 << 32)
                order = [r for r in ('min', 'any', 'worst', 'maxk', 'cov', 'cov_min') if r in rs]
                for r in order:
                    i = pick(r, C, sid, ksz, pb, codes, seen[r], rrng)
                    if r in ('cov', 'cov_min'):
                        seen[r] = np.union1d(seen[r], codes[i])
                    picks[r][0].append(C[i]); picks[r][1].append(ci); used_now[r].add(int(ti))
    return {r: (np.array(x).reshape(-1, nf), np.array(y, int)) for r, (x, y) in picks.items()}, used_now, seen


def fit_aug(base, D, Xa, ya):
    from sklearn.base import clone
    m = clone(base)
    if SMOKE:
        m.set_params(n_estimators=10)
    m.fit(np.vstack([D['X_tr_sm']] + [x for x in Xa]), np.concatenate([D['y_tr_sm']] + [y for y in ya]))
    return m


def leaf_stats(base, X, y):
    """distinct (tree, leaf) pairs of the base model reached by the picks, per pick; mean within-class Jaccard of
    the leaf sets of pick pairs (sampled)."""
    if not len(X):
        return dict(distinct_per_pick=None, within_class_overlap=None)
    L = leaves(base, X)
    codes = L + np.arange(L.shape[1], dtype=np.int64)[None] * (1 << 32)
    distinct = len(np.unique(codes))
    rng = np.random.default_rng(0)
    ov = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) < 2:
            continue
        for _ in range(min(200, len(idx) * (len(idx) - 1) // 2)):
            i, j = rng.choice(idx, 2, replace=False)
            ov.append(float(np.mean(L[i] == L[j])))     # share of trees in which the two picks share a leaf
    return dict(distinct_per_pick=distinct / len(X), within_class_overlap=float(np.mean(ov)) if ov else None)


def run(D, ds, seed, use_groot):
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
    budget = {cidx[c]: (min(v, 4) if SMOKE else v) for c, v in ref['budget'].items()}
    timing, info, models = {}, {}, {}

    # ---- one round: all rules on shared E(x) (reproduces which.json picks) + ablation cov_min + leaf stats -------
    t0 = time.time()
    sets1, _, _ = generate({r: base for r in RULES1}, D, groups, subsets, poolA, supA, budget, seed, RULES1)
    timing['gen_r1'] = time.time() - t0
    info['n_added_r1'] = {r: int(len(s[1])) for r, s in sets1.items()}
    if not SMOKE:
        assert info['n_added_r1']['min'] == which['n_added']['min'], 'one-round generation does not reproduce which.json'
    info['leaf'] = {r: leaf_stats(base, *sets1[r]) for r in RULES1}
    print('  leaf stats ' + '  '.join(f"{r} {v['distinct_per_pick']:.1f}/{v['within_class_overlap']:.3f}" for r, v in info['leaf'].items()), flush=True)
    models['cov_min'] = fit_aug(base, D, [sets1['cov_min'][0]], [sets1['cov_min'][1]])
    del sets1; gc.collect()

    # ---- two rounds at the same total budget ----------------------------------------------------------------------
    t0 = time.time()
    b1 = {c: (v + 1) // 2 for c, v in budget.items()}; b2 = {c: v - b1[c] for c, v in budget.items()}
    r1, used1, seen1 = generate({r: base for r in RULES2}, D, groups, subsets, poolA, supA, b1, seed, RULES2)
    m1 = {r: fit_aug(base, D, [r1[r][0]], [r1[r][1]]) for r in RULES2}
    r2, _, _ = generate(m1, D, groups, subsets, poolA, supA, b2, seed, RULES2, used=used1, rnd=2, seen=seen1)
    for r in RULES2:
        models[f'r2_{r}'] = fit_aug(base, D, [r1[r][0], r2[r][0]], [r1[r][1], r2[r][1]])
    info['n_added_r2'] = {r: int(len(r1[r][1]) + len(r2[r][1])) for r in RULES2}
    del m1, r1, r2; gc.collect()
    timing['two_rounds'] = time.time() - t0
    print(f"  two rounds ({timing['two_rounds']:.0f}s) added {info['n_added_r2']}", flush=True)

    # ---- published defences ---------------------------------------------------------------------------------------
    t0 = time.time()
    pred_tr = base.predict(D['X_tr'])
    attack_classes = [ci for ci in range(K) if ci != normal]
    arng = np.random.default_rng(seed + 7000)
    at_X, at_y = [], []
    for ci in attack_classes:
        pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
        got = 0
        for ti in arng.permutation(pool)[: N_HARD_GEN * AT_FACTOR]:
            if got >= budget[ci]:
                break
            z = greedy_cf(base, D['X_tr'][ti], groups, poolA[arng.choice(len(poolA), N_DONOR_GEN, replace=False)], supA, normal)
            if z is not None:
                at_X.append(z); at_y.append(ci); got += 1
    models['at_greedy'] = fit_aug(base, D, [np.array(at_X).reshape(-1, nf)], [np.array(at_y, int)])
    timing['at_greedy'] = time.time() - t0
    t0 = time.time()
    ctrl_idx = sorted({i for _, idx in groups for i in idx})
    method = a2pm_method(D, ctrl_idx, seed + 12000)
    a_rng = np.random.default_rng(seed + 11000)
    a_X, a_y = [], []
    for ci in attack_classes:
        pool = a_rng.permutation(np.where((D['y_tr'] == ci) & (pred_tr == ci))[0])[: N_HARD_GEN * MAX_TRY_FACTOR]
        need = budget[ci]
        if need and len(pool):
            Xa = method.generate(base, D['X_tr'][pool[:need]].copy(), y=np.full(min(need, len(pool)), ci),
                                 y_target=np.full(min(need, len(pool)), normal), iterations=A2PM_ITER, patience=A2PM_PATIENCE)
            a_X.append(Xa); a_y.extend([ci] * len(Xa))
    models['a2pm'] = fit_aug(base, D, [np.vstack(a_X) if a_X else np.zeros((0, nf))], [np.array(a_y, int)])
    timing['a2pm'] = time.time() - t0
    info['n_added_pub'] = dict(at_greedy=len(at_y), a2pm=len(a_y))
    if use_groot:
        from groot.model import GrootRandomForestClassifier
        t0 = time.time()
        am = ['<>' if j in set(ctrl_idx) else 0 for j in range(nf)]
        params = dict(GROOT_PARAMS, n_estimators=5 if SMOKE else GROOT_PARAMS['n_estimators'])
        gm = GrootRandomForestClassifier(attack_model=am, one_adversarial_class=True, n_jobs=2, random_state=seed, **params)
        Xg, yg = D['X_tr_sm'], (D['y_tr_sm'] != normal).astype(int)
        if SMOKE:
            sub = np.random.default_rng(seed).choice(len(Xg), 3000, replace=False); Xg, yg = Xg[sub], yg[sub]
        gm.fit(Xg, yg)
        models['groot'] = BinaryAsMulti(gm, K, normal)
        timing['groot'] = time.time() - t0
    print(f"  published defences: at_greedy {len(at_y)}, a2pm {len(a_y)} added ({timing['at_greedy'] + timing['a2pm']:.0f}s)", flush=True)

    # ---- clean metrics and attacks (query records, donors, streams = run_p5_which) --------------------------------
    clean, det = {}, {}
    common = which['test_idx'][: 12 if SMOKE else None]
    for n, m in models.items():
        p = m.predict(D['X_te'])
        if n == 'groot':
            yb, pbin = D['y_te'] != normal, p != normal
            clean[n] = dict(binary_f1=float(f1_score(yb, pbin)), benign_fpr=float(pbin[~yb].mean()), macro_f1=None)
            det[n] = [bool(p[t] != normal) for t in common]
        else:
            clean[n] = dict(macro_f1=float(f1_score(D['y_te'], p, average='macro')),
                            benign_fpr=float((p[D['y_te'] == normal] != normal).mean()),
                            binary_f1=float(f1_score(D['y_te'] != normal, p != normal)))
            det[n] = [bool(p[t] == D['y_te'][t]) for t in common]
    Xc = D['X_te'][common]
    ben_te = D['X_te'][D['y_te'] == normal]
    drng = np.random.default_rng(seed + 4000)
    donors = [ben_te[drng.choice(len(ben_te), N_DONOR, replace=False)] for _ in ref['records']['test_idx']][:len(common)]
    xrng = np.random.default_rng(seed + 4500)
    donors_exh = [np.vstack([d, poolB[xrng.choice(len(poolB), N_DONOR_EXH, replace=False)]]) for d in donors]
    out = {'exhaustive': {}, 'greedy': {}}
    for n, m in models.items():
        t0 = time.time()
        out['exhaustive'][n] = [attack_exhaustive(m, x, groups, d, supB, normal, subsets) for x, d in zip(Xc, donors_exh)]
        out['greedy'][n] = [attack_greedy(m, x, groups, d, supB, normal) for x, d in zip(Xc, donors)]
        timing[f'att_{n}'] = time.time() - t0
        print(f'    {n:10s} ' + '  '.join(f'{a} {np.mean([v for v, d in zip(out[a][n], det[n]) if d]):.3f}' for a in out)
              + f"  F1 {clean[n]['macro_f1']}  FPR {clean[n]['benign_fpr']:.4f}  ({timing[f'att_{n}']:.0f}s)", flush=True)
    res = dict(dataset=ds, seed=seed, budget=ref['budget'], info=info, clean=clean, test_idx=[int(t) for t in common],
               detected=det, attacks={a: {n: [bool(v) for v in vals] for n, vals in per.items()} for a, per in out.items()},
               groot_params=GROOT_PARAMS if use_groot else None, timing=timing, _seconds=time.time() - t_start)
    del models, base; gc.collect()
    return res


def main():
    global SMOKE, N_HARD_GEN
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='TON_IoT')
    ap.add_argument('--seeds', default='42,43,44,45,46')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--no-groot', action='store_true')
    a = ap.parse_args()
    out_root = OUT_ROOT
    if a.smoke:
        SMOKE = True
        out_root = OUT_ROOT.parent / 'results_guided_smoke'
    D = load_data(a.dataset)
    for s in [int(x) for x in a.seeds.split(',')]:
        f = out_root / a.dataset / f'seed{s}' / 'compare.json'
        if f.exists():
            print(f'seed {s}: done'); continue
        print(f'\n===== {a.dataset} seed {s} compare', flush=True)
        save(run(D, a.dataset, s, not a.no_groot), f)


if __name__ == '__main__':
    main()
