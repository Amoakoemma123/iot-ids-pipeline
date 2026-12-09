"""P5 rework (2026-12-09): reachable-set augmentation (RSA), an explainer-free hardening method, vs a published robust
tree ensemble (GROOT, Vos & Verwer, ICML 2021).

Finding it builds on (mech2, TON-IoT RF): hardening gained from LARGER counterfactuals, not from attribution order;
adversarial training on a RANDOM exhaustive-attack evasion per record hardened best, the SMALLEST one no better than
unguided search. RSA turns that into a method: for a detected training attack x, enumerate the attacker's reachable
set (every non-empty subset of attacker-controllable groups x N_GEN_DONOR benign pool-A donors), keep the copies that
are benign for the current model and inside the pool-A support (the evasion set E(x)), and add samples drawn ACROSS
E(x) rather than at its smallest-change boundary. Only model queries are needed (no explainer, no gradients).

Arms (same per-class budget n_c, pools, support and query records as run_xai_guided_controls; attacks pair with
controls.json / mech2.json / a2pm.json):
  original     the undefended RF (re-attacked; outcomes asserted equal to controls.json)
  rsa          1 round, one uniform draw from E(x) per record
  rsa_min      1 round, one draw among the smallest subsets of E(x)            (ablation: boundary sampling)
  rsa_m3       1 round, up to 3 draws per record from distinct subsets           (ablation: several per record)
  rsa_r2       2 rounds of n_c/2: round 2 regenerated against the round-1 model (ablation: iteration)
  rsa_r3       3 rounds of n_c/3
  groot        GROOT random forest (groot-trees 0.0.17), benign-vs-attack, attacker-controllable features may move
               anywhere ('<>'), others fixed; only attacks are adversarial (one_adversarial_class). Binary model, so
               "detected" = predicted as any attack class (the RF arms: predicted as the true class).
Attacks: random, greedy, interp, shap (sklearn RF arms only: TreeSHAP needs a supported model) and exhaustive, with
the query records, donors and streams of the controls.

    python -m experiments.paper5_xai.run_p5_rsa --dataset TON_IoT [--seeds 42,...] [--smoke] [--no-groot]
Output: results_guided/<ds>/seed<s>/rsa.json
"""
import argparse, gc, json, sys, time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.paper5_xai.run_xai_v3 import load_data, load_rf, attacker_groups, Support, cf_search, N_HARD_GEN
from experiments.paper5_xai.run_xai_v2 import save
from experiments.paper5_xai.run_xai_transfer import attack_greedy, attack_interp
from experiments.paper5_xai.run_xai_guided import N_BG, N_DONOR, tree_shap, reliance
from experiments.paper5_xai.run_xai_guided_controls import attack_exhaustive, N_DONOR_EXH

OUT_ROOT = ROOT / 'experiments' / 'paper5_xai' / 'results_guided'
SMOKE = False
ATT = ('random', 'greedy', 'interp', 'shap', 'exhaustive')
AT_FACTOR = 3          # at most 3 x N_HARD_GEN detected training attacks per class and round (= at_greedy, mech2)
N_GEN_DONOR = 400      # pool-A donors per training record (= mech2 at_exh: N_DONOR + N_DONOR_EXH)
M_PER_REC = 3
GROOT_PARAMS = dict(n_estimators=100, max_depth=None, max_features='sqrt', min_samples_leaf=1, max_samples=None)


class BinaryAsMulti:
    """Wrap a benign-vs-attack model so that predict_proba has the K columns the attacks expect."""
    def __init__(self, m, K, normal):
        self.m, self.K, self.normal = m, K, normal
        self.other = 0 if normal != 0 else 1

    def predict_proba(self, X):
        p = self.m.predict_proba(X)            # columns: classes_ = [0 benign, 1 attack]
        out = np.zeros((len(X), self.K)); out[:, self.normal] = p[:, 0]; out[:, self.other] = p[:, 1]
        return out

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


def evasion_set(model, x, groups, donors, sup, normal, subsets):
    """E(x): every (subset, donor) copy of x that is benign for the model and inside the support; with subset ids."""
    nd = len(donors)
    cand = np.repeat(x[None], len(subsets) * nd, 0)
    sid = np.repeat(np.arange(len(subsets)), nd)
    for i, s in enumerate(subsets):
        cols = np.concatenate([groups[g][1] for g in s])
        cand[i * nd:(i + 1) * nd][:, cols] = donors[:, cols]
    ok = sup.ok(cand)
    if not ok.any():
        return cand[:0], sid[:0]
    idx = np.where(ok)[0]
    idx = idx[model.predict_proba(cand[idx]).argmax(1) == normal]
    return cand[idx], sid[idx]


def rsa_generate(model, D, groups, subsets, poolA, supA, budget, rng, rule, used):
    """One round: per class, records in random order until the class budget is filled. rule: any | min | m3."""
    nf, normal = len(D['feat']), D['normal']
    ksz = np.array([len(s) for s in subsets])
    pred_tr = model.predict(D['X_tr'])
    X_, y_, k_, tried = [], [], [], {}
    for ci, b in budget.items():
        pool = [t for t in rng.permutation(np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]) if t not in used]
        pool = pool[: N_HARD_GEN * AT_FACTOR]
        got, n = 0, 0
        for ti in pool:
            if got >= b:
                break
            n += 1
            donors = poolA[rng.choice(len(poolA), N_GEN_DONOR, replace=False)]
            C, sid = evasion_set(model, D['X_tr'][ti], groups, donors, supA, normal, subsets)
            if not len(C):
                continue
            used.add(int(ti))
            if rule == 'any':
                pick = [int(rng.integers(len(C)))]
            elif rule == 'min':
                small = np.where(ksz[sid] == ksz[sid].min())[0]; pick = [int(small[rng.integers(len(small))])]
            else:                                           # m3: distinct subsets, uniform within each
                pick = []
                for s in rng.permutation(np.unique(sid))[:min(M_PER_REC, b - got)]:
                    cand = np.where(sid == s)[0]; pick.append(int(cand[rng.integers(len(cand))]))
            for i in pick:
                X_.append(C[i]); y_.append(ci); k_.append(int(ksz[sid[i]]))
            got += len(pick)
        tried[D['classes'][ci]] = n
    return np.array(X_).reshape(-1, nf), np.array(y_, int), k_, tried


def fit_aug(rf, D, Xa, ya, seed):
    from sklearn.base import clone
    m = clone(rf)
    if SMOKE:
        m.set_params(n_estimators=10)
    m.fit(np.vstack([D['X_tr_sm'], Xa]), np.concatenate([D['y_tr_sm'], ya]))
    return m


def split_budget(budget, R):
    """R per-round budgets that add up to the class budget."""
    return [{ci: b // R + (1 if r < b % R else 0) for ci, b in budget.items()} for r in range(R)]


def rsa_arms(D, ds, seed, rf, pred_tr, rng, groups, subsets, poolA, supA, attack_classes, ref, ctl, arms, models, timing):
    """budget (= unguided counterfactual count per class, reproduced) and the five RSA arms; fills arms/models."""
    normal = D['normal']
    t0 = time.time()
    y_r, k_r = [], []
    for ci in attack_classes:
        pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
        for ti in rng.choice(pool, min(N_HARD_GEN, len(pool)), replace=False) if len(pool) else []:
            r = cf_search(rf.predict_proba, D['X_tr'][ti], normal, groups, poolA, rng, supA)
            if r['k'] is not None:
                y_r.append(ci); k_r.append(int(r['k']))
    y_r = np.array(y_r, int); budget = {ci: int((y_r == ci).sum()) for ci in attack_classes}
    if not SMOKE:
        assert {D['classes'][c]: v for c, v in budget.items()} == ref['budget'], 'budget not reproduced'
        assert k_r == ctl['k']['cf_random'], 'cf_random not reproduced'
    timing['budget'] = time.time() - t0
    print(f'  budget {sum(budget.values())} (reproduced)', flush=True)

    # ---- RSA arms ---------------------------------------------------------------------------------------------------
    for name, rule, R, off in (('rsa', 'any', 1, 0), ('rsa_min', 'min', 1, 0), ('rsa_m3', 'm3', 1, 100),
                               ('rsa_r2', 'any', 2, 200), ('rsa_r3', 'any', 3, 300)):
        t0 = time.time()
        grng = np.random.default_rng(seed + 21000 + off)          # rsa and rsa_min share records and donors
        cur, used, parts, tried = rf, set(), [], []
        for r, b in enumerate(split_budget(budget, R)):
            Xa, ya, ka, tr = rsa_generate(cur, D, groups, subsets, poolA, supA, b, grng, rule, used)
            parts.append((Xa, ya, ka)); tried.append(tr)
            Xall = np.vstack([p[0] for p in parts]); yall = np.concatenate([p[1] for p in parts])
            cur = fit_aug(rf, D, Xall, yall, seed)
            print(f'  {name} round {r + 1}/{R}: +{len(ya)} ({time.time() - t0:.0f}s)', flush=True)
        arms[name] = dict(n_added=int(len(yall)), k=[k for p in parts for k in p[2]],
                          per_round=[int(len(p[1])) for p in parts], tried=tried)
        models[name] = cur
        timing[f'gen_{name}'] = time.time() - t0

    return budget


def run(D, ds, seed, use_groot, groot_only=False):
    from sklearn.metrics import f1_score
    t_start = time.time()
    seed_dir = OUT_ROOT / ds / f'seed{seed}'
    ref = json.loads((seed_dir / 'guided.json').read_text())
    ctl = json.loads((seed_dir / 'controls.json').read_text())
    groups = attacker_groups(ds, D['feat'])
    nf, normal, G, K = len(D['feat']), D['normal'], len(groups), len(D['classes'])
    subsets = [c for k in range(1, G + 1) for c in combinations(range(G), k)]
    benign = D['X_tr'][D['y_tr'] == normal]
    rng = np.random.default_rng(seed + 1000)                       # = controls: pools, budget
    perm = rng.permutation(len(benign)); poolA, poolB = benign[perm[::2]], benign[perm[1::2]]
    supA, supB = Support(poolA, seed), Support(poolB, seed + 1)
    bg = D['X_tr'][np.random.default_rng(seed + 5).choice(len(D['X_tr']), N_BG, replace=False)]
    attack_classes = [ci for ci in range(K) if ci != normal]
    rf = load_rf(ds, seed)
    pred_tr = rf.predict(D['X_tr'])
    timing, info = {}, {}
    arms, models = {}, ({} if groot_only else {'original': rf})
    if groot_only:
        use_groot, budget = True, {}

    # ---- per-class budget = number of unguided counterfactuals (reproduces controls) --------------------------------
    if not groot_only:
        budget = rsa_arms(D, ds, seed, rf, pred_tr, rng, groups, subsets, poolA, supA, attack_classes, ref, ctl,
                          arms, models, timing)

    # ---- GROOT robust forest ----------------------------------------------------------------------------------------
    if use_groot:
        from groot.model import GrootRandomForestClassifier
        t0 = time.time()
        ctrl = {j for _, idx in groups for j in idx}
        am = ['<>' if j in ctrl else 0 for j in range(nf)]
        params = dict(GROOT_PARAMS, n_estimators=5 if SMOKE else GROOT_PARAMS['n_estimators'])
        gm = GrootRandomForestClassifier(attack_model=am, one_adversarial_class=True, n_jobs=2, random_state=seed, **params)
        Xg, yg = D['X_tr_sm'], (D['y_tr_sm'] != normal).astype(int)
        if SMOKE:
            sub = np.random.default_rng(seed).choice(len(Xg), 3000, replace=False); Xg, yg = Xg[sub], yg[sub]
        gm.fit(Xg, yg)
        models['groot'] = BinaryAsMulti(gm, K, normal)
        timing['fit_groot'] = time.time() - t0
        print(f'  groot fitted ({timing["fit_groot"]:.0f}s)', flush=True)

    # ---- clean metrics, query records, attacks (= controls streams) -------------------------------------------------
    clean, det = {}, {}
    common = ref['records']['test_idx'][: 12 if SMOKE else None]
    for n, m in models.items():
        p = m.predict(D['X_te'])
        if n == 'groot':
            yb, pb = D['y_te'] != normal, p != normal
            clean[n] = dict(binary_f1=float(f1_score(yb, pb)), benign_fpr=float(pb[~yb].mean()), attack_recall=float(pb[yb].mean()))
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
    out = {a: {} for a in ATT}
    for n, m in models.items():
        t0 = time.time()
        erng = np.random.default_rng(seed + 2000)
        out['random'][n] = [cf_search(m.predict_proba, x, normal, groups, poolB, erng, supB)['k'] is not None for x in Xc]
        out['greedy'][n] = [attack_greedy(m, x, groups, d, supB, normal) for x, d in zip(Xc, donors)]
        out['interp'][n] = [attack_interp(m, x, groups, d, supB, normal) for x, d in zip(Xc, donors)]
        if n != 'groot':
            _, GAm = reliance(tree_shap(m, bg, Xc, nf), groups)
            s2 = np.random.default_rng(seed + 8000)
            out['shap'][n] = [cf_search(m.predict_proba, x, normal, groups, poolB, s2, supB,
                                        order=list(np.argsort(-ga, kind='stable')))['k'] is not None for x, ga in zip(Xc, GAm)]
        out['exhaustive'][n] = [attack_exhaustive(m, x, groups, d, supB, normal, subsets) for x, d in zip(Xc, donors_exh)]
        timing[f'att_{n}'] = time.time() - t0
        print(f'    {n:10s} ' + '  '.join(f'{a} {np.mean([v for v, d in zip(out[a][n], det[n]) if d]):.3f}'
                                         for a in ATT if n in out[a]) + f'  ({timing[f"att_{n}"]:.0f}s)', flush=True)
    if not SMOKE and not groot_only:   # the undefended model must match the controls run (stored on its all-models-detected mask)
        mask = ctl['detected_mask']
        info['repro_original'] = {a: [v for v, d in zip(out[a]['original'], mask) if d] == ctl[a]['original']['evaded']
                                  for a in ATT}
        print(f'  reproduction of the undefended model: {info["repro_original"]}', flush=True)
        assert info['repro_original']['exhaustive'], 'original/exhaustive not reproduced'
    res = dict(dataset=ds, seed=seed, budget={D['classes'][c]: v for c, v in budget.items()}, arms=arms, info=info,
               clean=clean, test_idx=[int(t) for t in common], detected=det,
               attacks={a: {n: [bool(v) for v in vals] for n, vals in per.items()} for a, per in out.items()},
               groot_params=GROOT_PARAMS if use_groot else None, timing=timing, _seconds=time.time() - t_start)
    del models, rf; gc.collect()
    return res


def main():
    global OUT_ROOT, SMOKE, N_HARD_GEN, N_DONOR, N_DONOR_EXH, N_GEN_DONOR
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='TON_IoT')
    ap.add_argument('--seeds', default='42,43,44,45,46')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--no-groot', action='store_true')
    ap.add_argument('--groot-only', action='store_true', help='only the GROOT forest -> groot.json')
    a = ap.parse_args()
    out_root = OUT_ROOT
    if a.smoke:
        SMOKE = True
        out_root = OUT_ROOT.parent / 'results_guided_smoke'
        N_HARD_GEN, N_DONOR, N_DONOR_EXH, N_GEN_DONOR = 8, 5, 5, 10
    D = load_data(a.dataset)
    for s in [int(x) for x in a.seeds.split(',')]:
        f = out_root / a.dataset / f'seed{s}' / ('groot.json' if a.groot_only else 'rsa.json')
        if f.exists():
            print(f'seed {s}: done'); continue
        print(f'\n===== {a.dataset} seed {s} {f.name}', flush=True)
        save(run(D, a.dataset, s, not a.no_groot and not a.groot_only, a.groot_only), f)


if __name__ == '__main__':
    main()
