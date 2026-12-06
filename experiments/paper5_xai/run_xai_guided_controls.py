"""
run_xai_guided_controls.py - controls asked by the TNSM pre-submission review (2026-11-30), TON-IoT.

The ablation (run_xai_guided_ablation.py) showed that the gain of the guided counterfactuals comes from trying each
record's attacker-controllable groups in attribution order. The review asked whether an order that needs NO
explainer does as well, whether the "adaptive" attack is too close to the generator, and whether the guided
counterfactuals simply change more groups. This script answers that.

Full mode (default). Same budget, scored candidates, donors, acceptance rule and random streams as
run_xai_guided / the ablation. Training attacks are taken in random order (prng seed+9000, as guided_grp), and the
groups are tried in a fixed order per record (cf_search order=):
  ord_shap     the record's TreeSHAP group order (= guided_grp of the ablation, reproduced)
  ord_occl     per-record occlusion order: mean drop of the predicted-class probability when the group alone is
               replaced by benign donor values (N_OCC pool-A donors) - model queries only, no explainer
  ord_global   one order for every record: RF impurity importance summed per group - no explainer, no per-record info
  ord_reverse  the record's TreeSHAP order reversed
The main-experiment models original, cf_random, cf_guided and at_greedy are regenerated with their streams (clean
macro-F1 asserted equal to guided.json) so that they can face the new attack.
Every arm records k, the number of groups changed by each added counterfactual.

Attacks: the four of run_xai_guided (same streams) on the ord_* arms; on EVERY model the exhaustive attack: every
non-empty subset of controllable groups x 400 donors (the 100 benign test donors of greedy/interp + 300 pool-B
donors), accepted if benign and inside the pool-B support. It dominates every copying search over those donors.

Restricted mode (--restrict): TON-IoT with two controllable groups (the group with the lowest mean attribution over
the scored training candidates is dropped; rule fixed before the run). Fresh experiment: original, cf_random,
cf_guided, ord_shap, at_greedy; all five attacks. Tests the "two groups leave the order no room" explanation.

--train-only trains the RFs of seeds that have none (seeds 45, 46), as stage_train_seeds does.

--model xgb (JISA review, 2026-12-02): the same order controls for a second tree ensemble, XGBoost (trained here per
seed on the same SMOTE training set; saved next to the seed RFs). There is no main experiment for it, so the budget
and query records are built fresh with the streams of the restricted mode. Output controls_xgb.json.

    python -m experiments.paper5_xai.run_xai_guided_controls [--seeds 42,43,44,45,46] [--restrict] [--train-only]
Output: results_guided/TON_IoT/seed<s>/controls.json  or  controls_2grp.json
"""
import argparse, gc, json, sys, time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import experiments.paper5_xai.run_xai_v3 as X3
from experiments.paper5_xai.run_xai_v3 import load_data, load_rf, attacker_groups, Support, cf_search, N_HARD_GEN, N_CF, model_paths
from experiments.paper5_xai.run_xai_v2 import save
from experiments.paper5_xai.run_xai_transfer import attack_greedy, attack_interp
from experiments.paper5_xai.run_xai_guided import N_CAND, N_BG, N_DONOR, N_DONOR_GEN, tree_shap, reliance, greedy_cf

OUT_ROOT = ROOT / 'experiments' / 'paper5_xai' / 'results_guided'
REF_ROOT = OUT_ROOT
DS = 'TON_IoT'
SMOKE = False
MODEL = 'rf'
XGB_PARAMS = dict(n_estimators=200, max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                  tree_method='hist', n_jobs=2, eval_metric='mlogloss', base_score=0.5)
N_OCC = 10            # pool-A donors per group for the occlusion order
N_DONOR_EXH = 300     # extra pool-B donors for the exhaustive attack (plus the N_DONOR test donors): 400 x 7 subsets
ATT4 = ('random', 'greedy', 'interp', 'shap')


def attack_exhaustive(model, x, groups, donors, sup, normal, subsets):
    """True if any (subset, donor) copy is benign for the model and inside the support."""
    nd = len(donors)
    cand = np.repeat(x[None], len(subsets) * nd, 0)
    for i, s in enumerate(subsets):
        cols = np.concatenate([groups[g][1] for g in s])
        blk = cand[i * nd:(i + 1) * nd]
        blk[:, cols] = donors[:, cols]
    ok = sup.ok(cand)
    if not ok.any():
        return False
    return bool((model.predict_proba(cand[ok]).argmax(1) == normal).any())


def load_model(D, ds, seed):
    if MODEL == 'rf':
        return load_rf(ds, seed)
    import joblib
    from xgboost import XGBClassifier
    p = X3.SEED_MODELS / ds / f'xgb_s{seed}.pkl'
    if p.exists() and not SMOKE:
        return joblib.load(p)
    m = XGBClassifier(**dict(XGB_PARAMS, random_state=seed, n_estimators=20 if SMOKE else XGB_PARAMS['n_estimators']))
    t0 = time.time(); m.fit(D['X_tr_sm'], D['y_tr_sm'])
    print(f'  trained XGBoost seed {seed} ({time.time() - t0:.0f}s)', flush=True)
    if not SMOKE:
        p.parent.mkdir(parents=True, exist_ok=True); joblib.dump(m, p)
    return m


def gen_ordered(rf, D, cand_idx, cand_cls, budget, attack_classes, groups, poolA, supA, seed, order_of, by_R=None):
    """counterfactual generation at the per-class budget; by_R = R scores (highest first) or None (random order)."""
    normal, nf = D['normal'], len(D['feat'])
    grng = np.random.default_rng(seed + 6000)
    prng = np.random.default_rng(seed + 9000)
    X_, y_, k_ = [], [], []
    for ci in attack_classes:
        m = np.where(cand_cls == ci)[0]
        m = m[np.argsort(-by_R[m], kind='stable')] if by_R is not None else prng.permutation(m)
        got = 0
        for j in m:
            if got >= budget[ci]:
                break
            r = cf_search(rf.predict_proba, D['X_tr'][cand_idx[j]], normal, groups, poolA, grng, supA, order=order_of(j))
            if r['k'] is not None:
                X_.append(r['x_cf']); y_.append(ci); k_.append(int(r['k'])); got += 1
    return np.array(X_).reshape(-1, nf), np.array(y_, int), k_


def run(D, seed, restrict):
    from sklearn.base import clone
    from sklearn.metrics import f1_score
    t_start = time.time()
    tag = 'controls_2grp' if restrict else ('controls_xgb' if MODEL == 'xgb' else 'controls')
    ref = None if (restrict or SMOKE or MODEL == 'xgb') else json.loads((OUT_ROOT / DS / f'seed{seed}' / 'guided.json').read_text())
    groups_all = attacker_groups(DS, D['feat'])
    nf, normal = len(D['feat']), D['normal']
    benign = D['X_tr'][D['y_tr'] == normal]
    rng = np.random.default_rng(seed + 1000)
    perm = rng.permutation(len(benign)); poolA, poolB = benign[perm[::2]], benign[perm[1::2]]
    supA, supB = Support(poolA, seed), Support(poolB, seed + 1)
    bg = D['X_tr'][np.random.default_rng(seed + 5).choice(len(D['X_tr']), N_BG, replace=False)]
    attack_classes = [ci for ci in range(len(D['classes'])) if ci != normal]
    rf = load_model(D, DS, seed)
    pred_tr = rf.predict(D['X_tr'])
    groups = groups_all
    dropped = None
    if restrict:
        # rule fixed in advance: drop the group with the lowest mean attribution over the scored candidates of the
        # main experiment (guided.json mean_group_attr; same candidates and SHAP as here)
        mga = json.loads((REF_ROOT / DS / f'seed{seed}' / 'guided.json').read_text())['mean_group_attr']
        dropped = groups_all[int(np.argmin(mga))][0]
        groups = [g for g in groups_all if g[0] != dropped]
        print(f'  restricted: dropped {dropped}, groups {[g[0] for g in groups]}', flush=True)
    G = len(groups)
    subsets = [c for k in range(1, G + 1) for c in combinations(range(G), k)]
    timing = {}

    # ---- budget (= run_xai_guided step 1) ---------------------------------------------------------------------
    t0 = time.time()
    cf_r, y_r, k_r = [], [], []
    for ci in attack_classes:
        pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
        for ti in rng.choice(pool, min(N_HARD_GEN, len(pool)), replace=False) if len(pool) else []:
            r = cf_search(rf.predict_proba, D['X_tr'][ti], normal, groups, poolA, rng, supA)
            if r['k'] is not None:
                cf_r.append(r['x_cf']); y_r.append(ci); k_r.append(int(r['k']))
    y_r = np.array(y_r, int); budget = {ci: int((y_r == ci).sum()) for ci in attack_classes}
    if ref:
        assert {D['classes'][c]: v for c, v in budget.items()} == ref['budget'], 'budget not reproduced'
    timing['cf_random'] = time.time() - t0

    # ---- candidates + TreeSHAP (= step 2) ---------------------------------------------------------------------
    cand_idx, cand_cls = [], []
    for ci in attack_classes:
        pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
        if len(pool):
            c = rng.choice(pool, min(N_CAND, len(pool)), replace=False); cand_idx.extend(c); cand_cls.extend([ci] * len(c))
    cand_idx, cand_cls = np.array(cand_idx), np.array(cand_cls)
    t0 = time.time()
    R_tr, GA_tr = reliance(tree_shap(rf, bg, D['X_tr'][cand_idx], nf), groups)
    timing['shap_train'] = time.time() - t0
    print(f'  budget {sum(budget.values())}, SHAP {timing["shap_train"]:.0f}s', flush=True)

    # ---- orders ---------------------------------------------------------------------------------------------
    shap_ord = [list(np.argsort(-GA_tr[j], kind='stable')) for j in range(len(cand_idx))]
    t0 = time.time()
    orng = np.random.default_rng(seed + 9500)
    occ_ord = []
    for j in range(len(cand_idx)):
        x = D['X_tr'][cand_idx[j]]
        dn = poolA[orng.choice(len(poolA), N_OCC, replace=False)]
        cand = np.repeat(x[None], G * N_OCC, 0)
        for g in range(G):
            blk = cand[g * N_OCC:(g + 1) * N_OCC]; blk[:, groups[g][1]] = dn[:, groups[g][1]]
        p = rf.predict_proba(np.vstack([x[None], cand]))
        c0 = int(p[0].argmax())
        drop = p[0, c0] - p[1:, c0].reshape(G, N_OCC).mean(1)
        occ_ord.append(list(np.argsort(-drop, kind='stable')))
    timing['occl_order'] = time.time() - t0
    imp = np.array([rf.feature_importances_[idx].sum() for _, idx in groups])
    glob_ord = list(np.argsort(-imp, kind='stable'))
    agree = dict(occl_vs_shap_top1=float(np.mean([o[0] == s[0] for o, s in zip(occ_ord, shap_ord)])),
                 occl_vs_shap_same=float(np.mean([o == s for o, s in zip(occ_ord, shap_ord)])),
                 global_vs_shap_top1=float(np.mean([glob_ord[0] == s[0] for s in shap_ord])),
                 global_order=[groups[g][0] for g in glob_ord])
    print(f'  orders: {agree}', flush=True)

    # ---- arms -------------------------------------------------------------------------------------------------
    arms = {'cf_random': (np.array(cf_r).reshape(-1, nf), y_r, k_r)}
    t0 = time.time()
    arms['cf_guided'] = gen_ordered(rf, D, cand_idx, cand_cls, budget, attack_classes, groups, poolA, supA, seed,
                                    lambda j: shap_ord[j], by_R=R_tr)
    timing['gen_cf_guided'] = time.time() - t0
    specs = [('ord_shap', lambda j: shap_ord[j])] + ([] if restrict else [
        ('ord_occl', lambda j: occ_ord[j]), ('ord_global', lambda j: glob_ord), ('ord_reverse', lambda j: shap_ord[j][::-1])])
    for name, fn in specs:
        t0 = time.time()
        arms[name] = gen_ordered(rf, D, cand_idx, cand_cls, budget, attack_classes, groups, poolA, supA, seed, fn)
        timing[f'gen_{name}'] = time.time() - t0
        print(f'  {name}: {len(arms[name][1])} added, mean k {np.mean(arms[name][2]):.2f} ({timing[f"gen_{name}"]:.0f}s)', flush=True)
    t0 = time.time()
    arng = np.random.default_rng(seed + 7000)
    at_X, at_y = [], []
    for ci in attack_classes:                                    # = run_xai_guided step 5
        pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
        got = 0
        for ti in arng.permutation(pool)[: (N_HARD_GEN * 3)]:
            if got >= budget[ci]:
                break
            z = greedy_cf(rf, D['X_tr'][ti], groups, poolA[arng.choice(len(poolA), N_DONOR_GEN, replace=False)], supA, normal)
            if z is not None:
                at_X.append(z); at_y.append(ci); got += 1
    arms['at_greedy'] = (np.array(at_X).reshape(-1, nf), np.array(at_y, int), None)
    timing['gen_at_greedy'] = time.time() - t0

    models = {'original': rf}
    for name, (Xa, ya, _) in arms.items():
        m = clone(rf); m.fit(np.vstack([D['X_tr_sm'], Xa]), np.concatenate([D['y_tr_sm'], ya])); models[name] = m
    preds = {n: m.predict(D['X_te']) for n, m in models.items()}
    clean = {n: dict(macro_f1=float(f1_score(D['y_te'], p, average='macro')),
                     benign_fpr=float((p[D['y_te'] == normal] != normal).mean())) for n, p in preds.items()}
    repro = {}
    if ref:
        for n in ('cf_random', 'cf_guided', 'at_greedy'):
            repro[n] = dict(f1_equal=clean[n]['macro_f1'] == ref['clean'][n]['macro_f1'],
                            n_added_equal=len(arms[n][1]) == ref['n_added'][n])
        ab = OUT_ROOT / DS / f'seed{seed}' / 'ablation.json'
        if ab.exists():
            A = json.loads(ab.read_text())
            repro['ord_shap_vs_guided_grp'] = dict(f1_equal=clean['ord_shap']['macro_f1'] == A['clean']['guided_grp']['macro_f1'],
                                                   n_added_equal=len(arms['ord_shap'][1]) == A['n_added']['guided_grp'])
        print(f'  reproduction: {repro}', flush=True)

    # ---- query set --------------------------------------------------------------------------------------------
    if ref:
        common = ref['records']['test_idx']
    else:                                                        # = run_xai_guided step 7 (rng continues)
        q = []
        for ci in attack_classes:
            pool = np.where((D['y_te'] == ci) & (preds['original'] == ci))[0]
            if len(pool):
                q.extend(rng.choice(pool, min(2 * N_CF, len(pool)), replace=False))
        common = [int(t) for t in q]
    det = np.array([all(preds[n][t] == D['y_te'][t] for n in models) for t in common])
    Xc = D['X_te'][common]
    ben_te = D['X_te'][D['y_te'] == normal]
    drng = np.random.default_rng(seed + 4000)
    donors = [ben_te[drng.choice(len(ben_te), N_DONOR, replace=False)] for _ in common]
    xrng = np.random.default_rng(seed + 4500)
    donors_exh = [np.vstack([d, poolB[xrng.choice(len(poolB), N_DONOR_EXH, replace=False)]]) for d in donors]

    # ---- attacks ----------------------------------------------------------------------------------------------
    out = {a: {} for a in ATT4 + ('exhaustive',)}
    four_from_ref = set(('original', 'cf_random', 'cf_guided', 'at_greedy')) if ref else set()
    for n, m in models.items():
        t0 = time.time()
        if n in four_from_ref:
            for a in ATT4:
                out[a][n] = ref[a][n]['evaded']
        else:
            erng = np.random.default_rng(seed + 2000)
            out['random'][n] = [cf_search(m.predict_proba, x, normal, groups, poolB, erng, supB)['k'] is not None for x in Xc]
            out['greedy'][n] = [attack_greedy(m, x, groups, d, supB, normal) for x, d in zip(Xc, donors)]
            out['interp'][n] = [attack_interp(m, x, groups, d, supB, normal) for x, d in zip(Xc, donors)]
            _, GAm = reliance(tree_shap(m, bg, Xc, nf), groups)
            srng = np.random.default_rng(seed + 8000)
            out['shap'][n] = [cf_search(m.predict_proba, x, normal, groups, poolB, srng, supB,
                                        order=list(np.argsort(-ga, kind='stable')))['k'] is not None for x, ga in zip(Xc, GAm)]
        out['exhaustive'][n] = [attack_exhaustive(m, x, groups, d, supB, normal, subsets) for x, d in zip(Xc, donors_exh)]
        print(f'    {n:12s} ' + '  '.join(f'{a} {np.mean(out[a][n]):.3f}' for a in out) + f'  ({time.time() - t0:.0f}s)', flush=True)
    for n in models:
        out.setdefault('union4', {})[n] = list(np.any([out[a][n] for a in ATT4], 0))
        out.setdefault('union5', {})[n] = list(np.any([out[a][n] for a in ATT4 + ('exhaustive',)], 0))

    res = dict(mode=tag, groups=[g[0] for g in groups], dropped=dropped, n_query_all=len(common), n_query=int(det.sum()),
               detected_mask=[bool(x) for x in det], test_idx=[int(t) for t in common],
               budget={D['classes'][c]: v for c, v in budget.items()},
               n_added={n: int(len(a[1])) for n, a in arms.items()},
               k={n: a[2] for n, a in arms.items() if a[2] is not None},
               k_by_class={n: {D['classes'][c]: [k for k, y in zip(a[2], a[1]) if y == c] for c in attack_classes}
                           for n, a in arms.items() if a[2] is not None},
               orders=agree, clean=clean, repro=repro, timing=timing)
    for a, per in out.items():
        sub = {n: [bool(v) for v, d in zip(vals, det) if d] for n, vals in per.items()}
        res[a] = {n: dict(evasion=float(np.mean(v)) if v else None, evaded=v) for n, v in sub.items()}
    res['_seconds'] = time.time() - t_start
    del models; gc.collect()
    return res


def train_missing(D, seeds):
    import joblib
    from sklearn.metrics import f1_score
    from src.models import build_rf
    for s in seeds:
        p = model_paths(DS, s)[0]
        if p.exists():
            print(f'  rf seed {s} exists'); continue
        p.parent.mkdir(parents=True, exist_ok=True)
        rf = build_rf(seed=s); rf.fit(D['X_tr_sm'], D['y_tr_sm']); joblib.dump(rf, p)
        print(f'  rf seed {s}: macro-F1 {f1_score(D["y_te"], rf.predict(D["X_te"]), average="macro"):.4f}', flush=True)
        del rf; gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='42,43,44,45,46')
    ap.add_argument('--dataset', default='TON_IoT', choices=['TON_IoT', 'UNSW_NB15'])
    ap.add_argument('--restrict', action='store_true')
    ap.add_argument('--train-only', action='store_true')
    ap.add_argument('--model', default='rf', choices=['rf', 'xgb'])
    ap.add_argument('--smoke', action='store_true', help='tiny constants, output to results_guided_smoke, no reproduction asserts')
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(',')]
    global OUT_ROOT, SMOKE, N_HARD_GEN, N_CAND, N_DONOR, N_DONOR_EXH, N_DONOR_GEN, N_CF, DS, MODEL
    DS = a.dataset
    MODEL = a.model
    if a.restrict and DS != 'TON_IoT':
        raise SystemExit('--restrict is defined for TON_IoT only')
    if a.smoke:
        SMOKE = True
        OUT_ROOT = OUT_ROOT.parent / 'results_guided_smoke'
        N_HARD_GEN, N_CAND, N_DONOR, N_DONOR_EXH, N_DONOR_GEN, N_CF = 6, 12, 5, 5, 5, 2
    D = load_data(DS)
    if a.train_only:
        train_missing(D, seeds); return
    fname = 'controls_2grp.json' if a.restrict else ('controls_xgb.json' if MODEL == 'xgb' else 'controls.json')
    for s in seeds:
        if (OUT_ROOT / DS / f'seed{s}' / fname).exists():
            print(f'seed {s}: done'); continue
        print(f'\n===== {DS} seed {s} {fname}', flush=True)
        res = run(D, s, a.restrict)
        save(res, OUT_ROOT / DS / f'seed{s}' / fname)
        print(f'  done in {res["_seconds"]:.0f}s', flush=True)
        gc.collect()


if __name__ == '__main__':
    main()
