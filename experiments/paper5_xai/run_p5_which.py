"""P5 reframe (2026-12-21): WHICH evasions should a tree intrusion detector be adversarially trained on?

The RSA study (run_p5_rsa.py) found that training on a uniform draw from the attacker's evasion set E(x) hardened a
random forest on TON-IoT far more than training on its smallest-change (boundary) evasion, and that a random
exhaustive-attack evasion did as well. This script tests the selection rule itself, with everything else fixed:
for each detected training attack x the donors are drawn from a per-record stream, so E(x) is IDENTICAL in every arm
and only the pick differs.

Selection rules (one evasion per record, one round, per-class budget = guided.json budget):
  min     uniform among the smallest subsets of E(x)                  (boundary / minimal change)
  any     uniform over E(x)                                           (= RSA)
  worst   the copy the model is most confident is benign              (worst case for the model, the Madry analogue)
  maxk    uniform among the largest subsets of E(x)                   (largest change)
  cov     the copy whose leaves (model.apply) are least covered by the picks so far   (decision-region coverage)
Per training record it also stores |E(x)|, the subsets present, and the number of distinct leaf signatures in E(x)
(the diversity of the evasion set as the model sees it).

Attacks on every model (same query records, donors and streams as run_p5_rsa.py, so outcomes pair with rsa.json):
  exhaustive (every subset x 400 donors), random copy search, greedy, partial moves (interp) - all inside the training
  threat model - and A2PM's interval-perturbation attack, OUTSIDE it (per-feature moves instead of group copies).

    python -m experiments.paper5_xai.run_p5_which --dataset TON_IoT [--seeds 42,...] [--model rf|xgb] [--smoke]
Output: results_guided/<ds>/seed<s>/which[_xgb].json
"""
import argparse, gc, json, sys, time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.paper5_xai.run_xai_v3 import load_data, attacker_groups, Support, cf_search, N_HARD_GEN
from experiments.paper5_xai.run_xai_v2 import save
from experiments.paper5_xai.run_xai_transfer import attack_greedy, attack_interp
from experiments.paper5_xai.run_xai_guided_controls import attack_exhaustive, N_DONOR_EXH
from experiments.paper5_xai import run_xai_guided_controls as CTL
from experiments.paper5_xai.run_xai_guided import N_DONOR
from experiments.paper5_xai.run_xai_guided_a2pm import a2pm_method, a2pm_attack
from experiments.paper5_xai.run_p5_rsa import evasion_set, AT_FACTOR, N_GEN_DONOR

OUT_ROOT = ROOT / 'experiments' / 'paper5_xai' / 'results_guided'
SMOKE = False
RESTRICT = None        # dose-response: indices of the attacker groups kept, e.g. (0, 2)
ATTACKS = None         # subset of ATT + ('a2pm',) to run; None = all
RULES = ('min', 'any', 'worst', 'maxk', 'cov')
ATT = ('exhaustive', 'random', 'greedy', 'interp')


def leaves(model, X):
    """Leaf index of every tree, as one integer matrix (n, n_trees)."""
    L = model.apply(X)
    return np.asarray(L).reshape(len(X), -1).astype(np.int64)


def generate(model, D, groups, subsets, poolA, supA, budget, seed):
    """One round for all five rules. Records come in one fixed random order per class; each record's donors come from
    its own stream, so E(x) is the same for every rule. A record whose E(x) is empty is skipped by all rules."""
    normal = D['normal']
    ksz = np.array([len(s) for s in subsets])
    pred_tr = model.predict(D['X_tr'])
    order_rng = np.random.default_rng(seed + 31000)
    picks = {r: ([], []) for r in RULES}
    seen = np.zeros(0, np.int64)                              # (tree, leaf) codes covered by the cov picks
    stats, tried = [], {}
    for ci, b in budget.items():
        pool = order_rng.permutation(np.where((D['y_tr'] == ci) & (pred_tr == ci))[0])[: N_HARD_GEN * AT_FACTOR]
        got, n = 0, 0
        for ti in pool:
            if got >= b:
                break
            n += 1
            rrng = np.random.default_rng([seed, 32000, int(ti)])
            donors = poolA[rrng.choice(len(poolA), N_GEN_DONOR, replace=False)]
            C, sid = evasion_set(model, D['X_tr'][ti], groups, donors, supA, normal, subsets)
            if not len(C):
                continue
            got += 1
            pb = model.predict_proba(C)[:, normal]
            L = leaves(model, C)
            sig = np.unique(L, axis=0)
            stats.append(dict(cls=int(ci), n_E=int(len(C)), subsets=sorted({int(s) for s in np.unique(sid)}),
                              n_sig=int(len(sig)), k_min=int(ksz[sid].min()), k_max=int(ksz[sid].max()),
                              pb_mean=float(pb.mean()), pb_max=float(pb.max())))
            small = np.where(ksz[sid] == ksz[sid].min())[0]
            large = np.where(ksz[sid] == ksz[sid].max())[0]
            codes = L + np.arange(L.shape[1], dtype=np.int64)[None] * (1 << 32)
            new = (~np.isin(codes, seen)).sum(1)
            best = np.flatnonzero(new == new.max())
            choice = dict(min=int(small[rrng.integers(len(small))]),
                          any=int(rrng.integers(len(C))),
                          worst=int(np.argmax(pb)),
                          maxk=int(large[rrng.integers(len(large))]),
                          cov=int(best[rrng.integers(len(best))]))
            seen = np.union1d(seen, codes[choice['cov']])
            for r, i in choice.items():
                picks[r][0].append(C[i]); picks[r][1].append(ci)
            stats[-1]['k_pick'] = {r: int(ksz[sid[i]]) for r, i in choice.items()}
            stats[-1]['pb_pick'] = {r: float(pb[i]) for r, i in choice.items()}
        tried[D['classes'][ci]] = n
    nf = len(D['feat'])
    return {r: (np.array(x).reshape(-1, nf), np.array(y, int)) for r, (x, y) in picks.items()}, stats, tried


def fit_aug(base, D, Xa, ya):
    from sklearn.base import clone
    m = clone(base)
    if SMOKE:
        m.set_params(n_estimators=10)
    m.fit(np.vstack([D['X_tr_sm'], Xa]), np.concatenate([D['y_tr_sm'], ya]))
    return m


def run(D, ds, seed, model_kind):
    from sklearn.metrics import f1_score
    t_start = time.time()
    seed_dir = OUT_ROOT / ds / f'seed{seed}'
    ref = json.loads((seed_dir / 'guided.json').read_text())
    groups = attacker_groups(ds, D['feat'])
    if RESTRICT is not None:                                       # dose-response: same pools/streams, fewer groups
        groups = [groups[i] for i in RESTRICT]
    nf, normal, G, K = len(D['feat']), D['normal'], len(groups), len(D['classes'])
    subsets = [c for k in range(1, G + 1) for c in combinations(range(G), k)]
    benign = D['X_tr'][D['y_tr'] == normal]
    rng = np.random.default_rng(seed + 1000)                       # = controls / rsa: pools
    perm = rng.permutation(len(benign)); poolA, poolB = benign[perm[::2]], benign[perm[1::2]]
    supA, supB = Support(poolA, seed), Support(poolB, seed + 1)
    CTL.MODEL, CTL.SMOKE = model_kind, SMOKE
    base = CTL.load_model(D, ds, seed)
    cidx = {c: i for i, c in enumerate(D['classes'])}
    budget = {cidx[c]: (min(v, 4) if SMOKE else v) for c, v in ref['budget'].items()}
    timing = {}

    t0 = time.time()
    sets, stats, tried = generate(base, D, groups, subsets, poolA, supA, budget, seed)
    timing['gen'] = time.time() - t0
    print(f'  generated {len(stats)} records x {len(RULES)} rules ({timing["gen"]:.0f}s)', flush=True)
    models = {'original': base}
    for r, (Xa, ya) in sets.items():
        t0 = time.time(); models[r] = fit_aug(base, D, Xa, ya); timing[f'fit_{r}'] = time.time() - t0

    clean, det = {}, {}
    common = ref['records']['test_idx'][: 12 if SMOKE else None]
    for n, m in models.items():
        p = m.predict(D['X_te'])
        clean[n] = dict(macro_f1=float(f1_score(D['y_te'], p, average='macro')),
                        benign_fpr=float((p[D['y_te'] == normal] != normal).mean()),
                        binary_f1=float(f1_score(D['y_te'] != normal, p != normal)))
        det[n] = [bool(p[t] == D['y_te'][t]) for t in common]
    Xc = D['X_te'][common]
    yq = D['y_te'][common]
    ben_te = D['X_te'][D['y_te'] == normal]
    drng = np.random.default_rng(seed + 4000)                      # = rsa: donors per query record
    donors = [ben_te[drng.choice(len(ben_te), N_DONOR, replace=False)] for _ in ref['records']['test_idx']][:len(common)]
    xrng = np.random.default_rng(seed + 4500)
    donors_exh = [np.vstack([d, poolB[xrng.choice(len(poolB), N_DONOR_EXH, replace=False)]]) for d in donors]
    ctrl_idx = sorted({i for _, idx in groups for i in idx})
    out = {a: {} for a in (ATTACKS or ATT + ('a2pm',))}
    for n, m in models.items():
        t0 = time.time()
        if 'exhaustive' in out: out['exhaustive'][n] = [attack_exhaustive(m, x, groups, d, supB, normal, subsets) for x, d in zip(Xc, donors_exh)]
        erng = np.random.default_rng(seed + 2000)
        if 'random' in out: out['random'][n] = [cf_search(m.predict_proba, x, normal, groups, poolB, erng, supB)['k'] is not None for x in Xc]
        if 'greedy' in out: out['greedy'][n] = [attack_greedy(m, x, groups, d, supB, normal) for x, d in zip(Xc, donors)]
        if 'interp' in out: out['interp'][n] = [attack_interp(m, x, groups, d, supB, normal) for x, d in zip(Xc, donors)]
        meth = a2pm_method(D, ctrl_idx, seed + 13000) if 'a2pm' in out else None
        if 'a2pm' in out: out['a2pm'][n] = [bool(v) for v in a2pm_attack(meth, m, Xc, yq, normal, supB)[1]]
        timing[f'att_{n}'] = time.time() - t0
        print(f'    {n:9s} ' + '  '.join(f'{a} {np.mean([v for v, d in zip(out[a][n], det[n]) if d]):.3f}' for a in out)
              + f'  F1 {clean[n]["macro_f1"]:.4f}  ({timing[f"att_{n}"]:.0f}s)', flush=True)
    res = dict(dataset=ds, seed=seed, model=model_kind, rules=RULES, budget=ref['budget'], tried=tried,
               n_added={r: int(len(s[1])) for r, s in sets.items()}, records=stats, clean=clean,
               test_idx=[int(t) for t in common], detected=det,
               attacks={a: {n: [bool(v) for v in vals] for n, vals in per.items()} for a, per in out.items()},
               groups=[g for g, _ in groups], restrict=None if RESTRICT is None else list(RESTRICT), timing=timing, _seconds=time.time() - t_start)
    del models, base; gc.collect()
    return res


def main():
    global OUT_ROOT, SMOKE, RESTRICT, ATTACKS, N_HARD_GEN, N_DONOR, N_DONOR_EXH, N_GEN_DONOR
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='TON_IoT')
    ap.add_argument('--seeds', default='42,43,44,45,46')
    ap.add_argument('--model', default='rf', choices=('rf', 'xgb'))
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--restrict', default='', help='dose-response: e.g. "0;1;2;01;02;12" (group indices kept)')
    ap.add_argument('--attacks', default='', help='comma list, default all')
    a = ap.parse_args()
    out_root = OUT_ROOT
    if a.smoke:
        SMOKE = True
        out_root = OUT_ROOT.parent / 'results_guided_smoke'
        N_HARD_GEN, N_DONOR, N_DONOR_EXH, N_GEN_DONOR = 8, 5, 5, 10
    if a.attacks:
        ATTACKS = tuple(a.attacks.split(','))
    D = load_data(a.dataset)
    restricts = [tuple(int(c) for c in r) for r in a.restrict.split(';')] if a.restrict else [None]
    for s in [int(x) for x in a.seeds.split(',')]:
        for R in restricts:
            RESTRICT = R
            tag = '' if R is None else '_g' + ''.join(map(str, R))
            f = out_root / a.dataset / f'seed{s}' / (('which' if a.model == 'rf' else 'which_xgb') + tag + '.json')
            if f.exists():
                print(f'seed {s}{tag}: done'); continue
            print(f'\n===== {a.dataset} seed {s} {a.model} {f.name}', flush=True)
            save(run(D, a.dataset, s, a.model), f)


if __name__ == '__main__':
    main()
