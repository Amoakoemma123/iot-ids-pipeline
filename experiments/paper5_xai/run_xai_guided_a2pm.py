"""P5 (JISA): published adversarial-training baseline A2PM at the matched per-class budget.

A2PM = Adaptative Perturbation Pattern Method (Vitorino, Oliveira & Praca, Future Internet 2022; package a2pm 1.2.0).
For each seed:
  * per-class budget n_c = the saved budget of the main experiment (guided.json);
  * A2PM with one interval pattern on the attacker-controllable features (ratio 0.1-0.3 of each feature's range,
    probability 0.6, momentum 0.99: the configuration of the package README), fitted per class on the training set;
  * generation: detected training attacks of each class in random order, in batches; A2PM's targeted attack
    (target = benign, 10 iterations, patience 2) against the deployed RF; an example is kept if the RF predicts benign
    AND it is inside the benign support of the generation pool (the threat model of every other arm), until n_c;
  * the RF is retrained (clone, same settings) on the SMOTE training set + the kept examples;
  * attacks: the same query records, donors and random streams as the new models of run_xai_guided_controls.py
    (random copy, greedy, partial moves, SHAP-ordered, exhaustive), plus A2PM's own targeted attack (support-checked,
    attack pool) against the deployed RF and the A2PM-trained RF, reported separately.
Outcomes are stored for every query record with this model's detection mask, so they pair with controls.json.

    python -m experiments.paper5_xai.run_xai_guided_a2pm --dataset TON_IoT [--seeds 42,43,44,45,46] [--smoke]
Output: results_guided/<ds>/seed<s>/a2pm.json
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
A2PM_CFG = dict(type='interval', ratio=0.1, max_ratio=0.3, probability=0.6, momentum=0.99)
A2PM_ITER, A2PM_PATIENCE = 10, 2
MAX_TRY_FACTOR = 3          # at most 3 x N_HARD_GEN training attacks tried per class (as the greedy adversarial training)
ATT = ('random', 'greedy', 'interp', 'shap', 'exhaustive')


def a2pm_method(D, ctrl_idx, seed):
    from a2pm import A2PMethod
    m = A2PMethod(pattern=dict(A2PM_CFG, features=list(ctrl_idx)), seed=seed)
    return m.fit(D['X_tr'], D['y_tr'])


def a2pm_attack(method, model, X, cls, normal, sup):
    """A2PM targeted attack (target benign); True where the final example is benign for the model and supported."""
    Xa = method.generate(model, np.array(X, copy=True), y=np.full(len(X), cls) if np.isscalar(cls) else cls,
                         y_target=np.full(len(X), normal), iterations=A2PM_ITER, patience=A2PM_PATIENCE)
    return Xa, (model.predict(Xa) == normal) & sup.ok(Xa)


def run(D, ds, seed):
    from sklearn.base import clone
    from sklearn.metrics import f1_score
    t_start = time.time()
    ref = json.loads((OUT_ROOT / ds / f'seed{seed}' / 'guided.json').read_text())
    groups = attacker_groups(ds, D['feat'])
    ctrl_idx = sorted({i for _, idx in groups for i in idx})
    nf, normal = len(D['feat']), D['normal']
    benign = D['X_tr'][D['y_tr'] == normal]
    rng = np.random.default_rng(seed + 1000)                     # = run_xai_guided / controls: donor pools
    perm = rng.permutation(len(benign)); poolA, poolB = benign[perm[::2]], benign[perm[1::2]]
    supA, supB = Support(poolA, seed), Support(poolB, seed + 1)
    bg = D['X_tr'][np.random.default_rng(seed + 5).choice(len(D['X_tr']), N_BG, replace=False)]
    attack_classes = [ci for ci in range(len(D['classes'])) if ci != normal]
    cname = {ci: D['classes'][ci] for ci in attack_classes}
    budget = {ci: int(ref['budget'][cname[ci]]) for ci in attack_classes}
    if SMOKE:
        budget = {ci: min(v, 3) for ci, v in budget.items()}
    rf = load_rf(ds, seed)
    pred_tr = rf.predict(D['X_tr'])

    # ---- A2PM generation -----------------------------------------------------------------------------------
    t0 = time.time()
    method = a2pm_method(D, ctrl_idx, seed + 12000)
    arng = np.random.default_rng(seed + 11000)
    # two arms: 'a2pm' = as published (the first n_c generated examples of each class, kept whether or not they evade,
    # no support check); 'a2pm_feas' = our threat model (only evasions inside the benign support, up to n_c)
    sets = {'a2pm': ([], []), 'a2pm_feas': ([], [])}
    stats = {}
    for ci in attack_classes:
        pool = arng.permutation(np.where((D['y_tr'] == ci) & (pred_tr == ci))[0])[: N_HARD_GEN * MAX_TRY_FACTOR]
        got = tried = evaded = evaded_supp = n_pub = 0
        pos = 0
        while (got < budget[ci] or n_pub < budget[ci]) and pos < len(pool):
            b = pool[pos: pos + max(20, 2 * (budget[ci] - got))]; pos += len(b); tried += len(b)
            Xa = method.generate(rf, D['X_tr'][b].copy(), y=np.full(len(b), ci), y_target=np.full(len(b), normal),
                                 iterations=A2PM_ITER, patience=A2PM_PATIENCE)
            for z in Xa[: budget[ci] - n_pub]:
                sets['a2pm'][0].append(z); sets['a2pm'][1].append(ci); n_pub += 1
            ev_ = rf.predict(Xa) == normal
            ok = ev_ & supA.ok(Xa)
            evaded += int(ev_.sum()); evaded_supp += int(ok.sum())
            for z in Xa[ok][: budget[ci] - got]:
                sets['a2pm_feas'][0].append(z); sets['a2pm_feas'][1].append(ci); got += 1
        stats[cname[ci]] = dict(budget=budget[ci], added_feas=got, added_pub=n_pub, tried=tried, evaded=evaded, evaded_in_support=evaded_supp)
    t_gen = time.time() - t0
    n_ev, n_es = sum(s['evaded'] for s in stats.values()), sum(s['evaded_in_support'] for s in stats.values())
    print(f'  A2PM generation ({t_gen:.0f}s): tried {sum(s["tried"] for s in stats.values())}, evaded {n_ev}, '
          f'of which in support {n_es}; added as published {len(sets["a2pm"][1])}, feasible {len(sets["a2pm_feas"][1])} '
          f'of budget {sum(budget.values())}', flush=True)
    models, clean = {}, {}
    for name, (Xs, ys) in sets.items():
        mm = clone(rf)
        if SMOKE:
            mm.set_params(n_estimators=10)
        mm.fit(np.vstack([D['X_tr_sm'], np.array(Xs).reshape(-1, nf)]), np.concatenate([D['y_tr_sm'], np.array(ys, int)]))
        p = mm.predict(D['X_te'])
        clean[name] = dict(macro_f1=float(f1_score(D['y_te'], p, average='macro')), benign_fpr=float((p[D['y_te'] == normal] != normal).mean()))
        models[name] = (mm, p)
        print(f'  {name} clean: {clean[name]}', flush=True)

    # ---- query records, donors, attacks (= controls, new models) -------------------------------------------
    common = ref['records']['test_idx']
    if SMOKE:
        common = common[:12]
    det = {name: [bool(p[t] == D['y_te'][t]) for t in common] for name, (_, p) in models.items()}
    Xc = D['X_te'][common]
    ben_te = D['X_te'][D['y_te'] == normal]
    drng = np.random.default_rng(seed + 4000)
    donors = [ben_te[drng.choice(len(ben_te), N_DONOR, replace=False)] for _ in ref['records']['test_idx']][:len(common)]
    xrng = np.random.default_rng(seed + 4500)
    donors_exh = [np.vstack([d, poolB[xrng.choice(len(poolB), N_DONOR_EXH, replace=False)]]) for d in donors]
    subsets = [c for k in range(1, len(groups) + 1) for c in combinations(range(len(groups)), k)]
    out = {a: {} for a in ATT}
    t_att = {}
    for name, (m, _) in models.items():
        t0 = time.time()
        erng = np.random.default_rng(seed + 2000)
        out['random'][name] = [cf_search(m.predict_proba, x, normal, groups, poolB, erng, supB)['k'] is not None for x in Xc]
        out['greedy'][name] = [attack_greedy(m, x, groups, d, supB, normal) for x, d in zip(Xc, donors)]
        out['interp'][name] = [attack_interp(m, x, groups, d, supB, normal) for x, d in zip(Xc, donors)]
        _, GAm = reliance(tree_shap(m, bg, Xc, nf), groups)
        srng = np.random.default_rng(seed + 8000)
        out['shap'][name] = [cf_search(m.predict_proba, x, normal, groups, poolB, srng, supB,
                                       order=list(np.argsort(-ga, kind='stable')))['k'] is not None for x, ga in zip(Xc, GAm)]
        out['exhaustive'][name] = [attack_exhaustive(m, x, groups, d, supB, normal, subsets) for x, d in zip(Xc, donors_exh)]
        t_att[name] = time.time() - t0
        print(f'    {name:12s} ' + '  '.join(f'{a} {np.mean([v for v, d in zip(out[a][name], det[name]) if d]):.3f}' for a in ATT)
              + f'  ({t_att[name]:.0f}s)', flush=True)
    # A2PM's own targeted attack (attack-pool support) against the deployed RF and both A2PM-trained RFs
    yq = D['y_te'][common]
    a2_att = {}
    for name, model in [('original', rf)] + [(n, mm) for n, (mm, _) in models.items()]:
        meth = a2pm_method(D, ctrl_idx, seed + 13000)
        _, ok = a2pm_attack(meth, model, Xc, yq, normal, supB)
        a2_att[name] = [bool(v) for v in ok]
    print('    A2PM attack: ' + '  '.join(f'{n} {np.mean(v):.3f}' for n, v in a2_att.items()), flush=True)
    res = dict(dataset=ds, seed=seed, config=dict(A2PM_CFG, iterations=A2PM_ITER, patience=A2PM_PATIENCE,
                                                  n_ctrl_features=len(ctrl_idx), max_try_factor=MAX_TRY_FACTOR),
               budget={cname[c]: v for c, v in budget.items()},
               n_added={n: int(len(s[1])) for n, s in sets.items()}, per_class=stats, clean=clean,
               test_idx=[int(t) for t in common], detected=det,
               attacks={a: {n: [bool(v) for v in vals] for n, vals in per.items()} for a, per in out.items()}, a2pm_attack=a2_att,
               timing=dict(gen=t_gen, attacks=t_att), _seconds=time.time() - t_start)
    del models, rf; gc.collect()
    return res


def main():
    global OUT_ROOT, SMOKE
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='TON_IoT', choices=['TON_IoT', 'UNSW_NB15'])
    ap.add_argument('--seeds', default=None)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    seeds = [int(s) for s in (a.seeds or ('42,43,44,45,46' if a.dataset == 'TON_IoT' else '42,43,44')).split(',')]
    out_root = OUT_ROOT
    if a.smoke:
        SMOKE = True
        out_root = OUT_ROOT.parent / 'results_guided_smoke'
    D = load_data(a.dataset)
    for s in seeds:
        f = out_root / a.dataset / f'seed{s}' / 'a2pm.json'
        if f.exists():
            print(f'seed {s}: done'); continue
        print(f'\n===== {a.dataset} seed {s} a2pm.json', flush=True)
        save(run(D, a.dataset, s), f)


if __name__ == '__main__':
    main()
