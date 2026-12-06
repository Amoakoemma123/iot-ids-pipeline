"""
run_xai_guided.py - Paper 5 after the ESWA desk rejection (2026-11-28): explanation-GUIDED hardening.

The editor's points: (1) limited method novelty, (2) attributions did not guide the retraining, (3) gains over
existing defences not shown. Here the audit's attributions drive the hardening, and the result is compared with
existing defences at a matched augmentation budget, under four attacks including an explanation-guided one.

Attackable reliance of a detected attack x: R(x) = share of |TreeSHAP| (predicted class) that falls on the
attacker-controllable features (ATTACKER_SPEC). Hypothesis: detections that rest on attacker-controllable
evidence are the evadable ones, so R both predicts evasion and tells the defender where to spend augmentation.

RF models (same template, same SMOTE training set; each augmented model gets the same number of added records per
attack class, n_c = the number of counterfactuals the unguided search finds from N_HARD_GEN random detections):
  original      the deployed RF
  cf_random     P5 v3 method: random detected training attacks, random attacker-group subsets copied from one
                benign donor, accepted if benign + inside benign support (= adversarial training with a
                black-box, decision-based search)
  cf_guided     NEW: detected training attacks ranked by R (highest first), groups tried in the record's
                attribution order (cf_search order=), same acceptance rule
  copy          control: random records, random groups (k as cf_random), benign values copied, no model query
  copy_guided   NEW, query-free: highest-R records, the top-k attributed attacker groups copied from a benign
                donor inside support; no evasion criterion, no model query (explanations replace the attack search)
  at_greedy     adversarial training with the score-guided greedy attack (Apruzzese et al. style) on random
                detected training attacks, donors from pool A
  remove_shap   feature removal guided by global SHAP: retrain without the attacker group with the largest mean
                |SHAP| over detected training attacks
  remove_all    feature removal: retrain without every attacker-controllable feature (Apruzzese et al., 2020)

Attacks on the common detected test queries (benign support of pool B; donors never used for generation):
  random   cf_search, random group subsets, pool-B donors (the P5 search)
  greedy   score-guided greedy copying, benign TEST donors
  interp   partial moves on every group subset, benign TEST donors
  shap     adaptive, explanation-guided: the attacked model's own TreeSHAP orders the groups (cf_search order=)
  union    evaded by any of the four
Output: results_guided/<ds>/seed<s>/guided.json (rates, CIs, per-record outcomes, McNemar tests, R analysis).

    python -m experiments.paper5_xai.run_xai_guided [--dataset all] [--seeds 42,43,44] [--smoke]
"""
import argparse, gc, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import experiments.paper5_xai.run_xai_v3 as X3
from experiments.paper5_xai.run_xai_v3 import load_data, load_rf, attacker_groups, Support, cf_search, N_HARD_GEN, N_CF
from experiments.paper5_xai.run_xai_v2 import boot_ci, save
from experiments.paper5_xai.run_xai_transfer import attack_greedy, attack_interp, mcnemar

OUT_ROOT = ROOT / 'experiments' / 'paper5_xai' / 'results_guided'
N_CAND = 300          # detected training attacks per class scored by SHAP for the guided methods
N_BG = 25             # SHAP background records (R rank vs 100: Spearman 0.97 on 40 UNSW records, 4x faster)
N_DONOR = 100         # benign test donors per query (greedy, interp)
N_DONOR_GEN = 50      # pool-A donors per training record for at_greedy generation
SMOKE = False


class Sliced:
    """RF trained on a column subset, called on full feature vectors."""
    def __init__(self, model, keep):
        self.m, self.keep = model, np.asarray(keep)
        self.classes_ = model.classes_

    def predict_proba(self, X):
        return self.m.predict_proba(np.asarray(X)[:, self.keep])

    def predict(self, X):
        return self.m.predict(np.asarray(X)[:, self.keep])


def _patch_shap_xgb():
    """let shap's XGBoost loader read a per-class base score vector whose entries are all equal."""
    import builtins
    import shap.explainers._tree as T

    def _float(v):
        if isinstance(v, str) and v.startswith('['):
            vals = [builtins.float(t) for t in v.strip('[]').split(',')]
            assert max(vals) - min(vals) < 1e-12, 'per-class XGBoost base scores differ; train with base_score=0.5'
            return vals[0]
        return builtins.float(v)
    T.float = _float


def tree_shap(model, bg, X, nf):
    """interventional TreeSHAP of the predicted class, mapped back to all nf features: (n, nf)."""
    import shap
    m, keep = (model.m, model.keep) if isinstance(model, Sliced) else (model, np.arange(nf))
    out_kind = 'probability'
    if type(m).__name__ == 'XGBClassifier':
        # XGBoost (JISA review): SHAP 0.49 supports only raw (log-odds) output for multi-class XGBoost, and cannot
        # parse the per-class base score of xgboost 3.x; models are trained with base_score=0.5 (all classes equal)
        _patch_shap_xgb()
        out_kind = 'raw'
    ex = shap.TreeExplainer(m, bg[:, keep], model_output=out_kind, feature_perturbation='interventional')
    sv = ex.shap_values(X[:, keep], check_additivity=False)
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv
    pred = m.predict_proba(X[:, keep]).argmax(1)
    out = np.zeros((len(X), nf))
    out[:, keep] = sv[np.arange(len(X)), :, pred]
    return out


def reliance(sv, groups):
    """attackable reliance R and per-group attribution mass (n, G)."""
    a = np.abs(sv)
    ga = np.stack([a[:, idx].sum(1) for _, idx in groups], 1)
    return ga.sum(1) / np.maximum(a.sum(1), 1e-12), ga


def greedy_cf(model, x, groups, donors, sup, normal):
    """at_greedy generation: like attack_greedy but returns the first evading, in-support record (or None)."""
    cur = np.repeat(x[None], len(donors), 0)
    left = [set(range(len(groups))) for _ in donors]
    alive = np.ones(len(donors), bool)
    for _ in range(len(groups)):
        idx = np.where(alive)[0]
        if not len(idx):
            break
        cand, owner, grp = [], [], []
        for i in idx:
            for g in left[i]:
                z = cur[i].copy(); z[groups[g][1]] = donors[i, groups[g][1]]
                cand.append(z); owner.append(i); grp.append(g)
        cand = np.array(cand); owner = np.array(owner); grp = np.array(grp)
        pr = model.predict_proba(cand)
        win = (pr.argmax(1) == normal) & sup.ok(cand)
        if win.any():
            return cand[int(np.argmax(win))]
        p_att = 1 - pr[:, normal]
        for i in idx:
            m = np.where(owner == i)[0]
            j = m[np.argmin(p_att[m])]
            cur[i] = cand[j]; left[i].discard(int(grp[j]))
            if not left[i]:
                alive[i] = False
    return None


def auc(score, label):
    from sklearn.metrics import roc_auc_score
    label = np.asarray(label, bool)
    return float(roc_auc_score(label, score)) if 0 < label.sum() < len(label) else None


def run(D, seed):
    from sklearn.base import clone
    from sklearn.metrics import f1_score
    t_start = time.time()
    groups = attacker_groups(D['ds'], D['feat'])
    G, nf, normal = len(groups), len(D['feat']), D['normal']
    gcols = np.concatenate([idx for _, idx in groups])
    benign = D['X_tr'][D['y_tr'] == normal]
    rng = np.random.default_rng(seed + 1000)
    perm = rng.permutation(len(benign)); poolA, poolB = benign[perm[::2]], benign[perm[1::2]]
    supA, supB = Support(poolA, seed), Support(poolB, seed + 1)
    bg = D['X_tr'][np.random.default_rng(seed + 5).choice(len(D['X_tr']), N_BG, replace=False)]
    attack_classes = [ci for ci in range(len(D['classes'])) if ci != normal]
    n_gen = 4 if SMOKE else N_HARD_GEN
    n_cand = 12 if SMOKE else N_CAND

    rf = load_rf(D['ds'], seed)
    pred_tr = rf.predict(D['X_tr'])
    timing = {}

    # ---- 1. unguided counterfactuals (sets the per-class budget n_c) --------------------------------------------
    t0 = time.time()
    cf_r, y_r, k_r = [], [], []
    for ci in attack_classes:
        pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
        for ti in rng.choice(pool, min(n_gen, len(pool)), replace=False) if len(pool) else []:
            r = cf_search(rf.predict_proba, D['X_tr'][ti], normal, groups, poolA, rng, supA)
            if r['k'] is not None:
                cf_r.append(r['x_cf']); y_r.append(ci); k_r.append(r['k'])
    y_r = np.array(y_r, int); budget = {ci: int((y_r == ci).sum()) for ci in attack_classes}
    timing['cf_random'] = time.time() - t0
    print(f'  budget {sum(budget.values())} ({timing["cf_random"]:.0f}s)', flush=True)

    # ---- 2. audit of detected training attacks: TreeSHAP -> R, group order -----------------------------------
    t0 = time.time()
    cand_idx, cand_cls = [], []
    for ci in attack_classes:
        pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
        if len(pool):
            c = rng.choice(pool, min(n_cand, len(pool)), replace=False); cand_idx.extend(c); cand_cls.extend([ci] * len(c))
    cand_idx, cand_cls = np.array(cand_idx), np.array(cand_cls)
    sv_tr = tree_shap(rf, bg, D['X_tr'][cand_idx], nf)
    R_tr, GA_tr = reliance(sv_tr, groups)
    timing['shap_train'] = time.time() - t0
    print(f'  train SHAP on {len(cand_idx)} records ({timing["shap_train"]:.0f}s)', flush=True)

    # ---- 3. guided counterfactuals: highest R first, attribution-ordered groups -------------------------------
    t0 = time.time()
    grng = np.random.default_rng(seed + 6000)
    cf_g, y_g, tried_g, R_tried, succ_tried = [], [], {}, [], []
    for ci in attack_classes:
        m = np.where(cand_cls == ci)[0]
        m = m[np.argsort(-R_tr[m], kind='stable')]
        got = 0; n_try = 0
        for j in m:
            if got >= budget[ci]:
                break
            order = list(np.argsort(-GA_tr[j], kind='stable'))
            r = cf_search(rf.predict_proba, D['X_tr'][cand_idx[j]], normal, groups, poolA, grng, supA, order=order)
            n_try += 1; R_tried.append(float(R_tr[j])); succ_tried.append(r['k'] is not None)
            if r['k'] is not None:
                cf_g.append(r['x_cf']); y_g.append(ci); got += 1
        tried_g[D['classes'][ci]] = dict(tried=n_try, found=got, budget=budget[ci])
    y_g = np.array(y_g, int)
    timing['cf_guided'] = time.time() - t0 + timing['shap_train']
    # R vs search success on ALL scored training candidates would need a search each; report on the tried ones
    print(f'  guided cf {len(y_g)} ({timing["cf_guided"]:.0f}s)', flush=True)

    # ---- 4. copy control (random) and query-free guided copy ---------------------------------------------------
    t0 = time.time()
    crng = np.random.default_rng(seed + 3000)

    def copy_into(z, gs, prng):
        for _ in range(50):
            zz = z.copy(); d = poolA[prng.integers(len(poolA))]
            for g in gs:
                zz[groups[g][1]] = d[groups[g][1]]
            if supA.ok(zz[None])[0]:
                return zz
        return zz

    cp_r = []
    for ci, k in zip(y_r, k_r):
        pool = np.where(D['y_tr'] == ci)[0]
        z = D['X_tr'][crng.choice(pool)]
        cp_r.append(copy_into(z, list(crng.choice(G, min(k, G), replace=False)), crng))
    timing['copy'] = time.time() - t0
    t0 = time.time()
    cp_g, y_cg = [], []
    k_by_cls = {ci: [k for c, k in zip(y_r, k_r) if c == ci] for ci in attack_classes}
    for ci in attack_classes:
        m = np.where(cand_cls == ci)[0]
        m = m[np.argsort(-R_tr[m], kind='stable')][:budget[ci]]
        ks = k_by_cls[ci]
        for i, j in enumerate(m):
            k = ks[i % len(ks)] if ks else 1
            cp_g.append(copy_into(D['X_tr'][cand_idx[j]], list(np.argsort(-GA_tr[j], kind='stable')[:k]), crng)); y_cg.append(ci)
        while sum(1 for c in y_cg if c == ci) < budget[ci]:          # fewer candidates than budget: cycle
            j = m[len(y_cg) % len(m)]
            cp_g.append(copy_into(D['X_tr'][cand_idx[j]], list(np.argsort(-GA_tr[j], kind='stable')[:1]), crng)); y_cg.append(ci)
    y_cg = np.array(y_cg, int)
    timing['copy_guided'] = time.time() - t0 + timing['shap_train']

    # ---- 5. adversarial training with the greedy attack ------------------------------------------------------
    t0 = time.time()
    arng = np.random.default_rng(seed + 7000)
    at_X, at_y, at_tried = [], [], 0
    for ci in attack_classes:
        pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
        got = 0
        for ti in arng.permutation(pool)[: (n_gen * 3)]:
            if got >= budget[ci]:
                break
            at_tried += 1
            z = greedy_cf(rf, D['X_tr'][ti], groups, poolA[arng.choice(len(poolA), N_DONOR_GEN, replace=False)], supA, normal)
            if z is not None:
                at_X.append(z); at_y.append(ci); got += 1
    at_y = np.array(at_y, int)
    timing['at_greedy'] = time.time() - t0
    print(f'  at_greedy {len(at_y)} from {at_tried} ({timing["at_greedy"]:.0f}s)', flush=True)

    # ---- 6. train the models ---------------------------------------------------------------------------------
    template = clone(rf)
    if SMOKE:
        template.set_params(n_estimators=5)
    Xs, ys = D['X_tr_sm'], D['y_tr_sm']
    models = {'original': rf}
    for name, Xa, ya in (('cf_random', cf_r, y_r), ('cf_guided', cf_g, y_g), ('copy', cp_r, y_r),
                         ('copy_guided', cp_g, y_cg), ('at_greedy', at_X, at_y)):
        m = clone(template); t0 = time.time()
        m.fit(np.vstack([Xs, np.array(Xa).reshape(-1, nf)]), np.concatenate([ys, ya]))
        models[name] = m; timing[f'fit_{name}'] = time.time() - t0
    mean_ga = GA_tr.mean(0)
    top_g = int(np.argmax(mean_ga))
    for name, drop in (('remove_shap', groups[top_g][1]), ('remove_all', gcols)):
        keep = np.setdiff1d(np.arange(nf), drop)
        m = clone(template); m.fit(Xs[:, keep], ys)
        models[name] = Sliced(m, keep)
    print('  models trained', flush=True)

    # ---- 7. clean performance + query set ---------------------------------------------------------------------
    preds = {n: m.predict(D['X_te']) for n, m in models.items()}
    clean = {n: dict(macro_f1=float(f1_score(D['y_te'], p, average='macro')),
                     benign_fpr=float((p[D['y_te'] == normal] != normal).mean()),
                     attack_recall=float((p[D['y_te'] != normal] == D['y_te'][D['y_te'] != normal]).mean()))
             for n, p in preds.items()}
    p_orig = preds['original']
    q = []
    n_q = 3 if SMOKE else 2 * N_CF
    for ci in attack_classes:
        pool = np.where((D['y_te'] == ci) & (p_orig == ci))[0]
        if len(pool):
            q.extend(rng.choice(pool, min(n_q, len(pool)), replace=False))
    common = [int(t) for t in q if all(preds[n][t] == D['y_te'][t] for n in models)]
    Xq = D['X_te'][common]

    # ---- 8. attacks --------------------------------------------------------------------------------------------
    ben_te = D['X_te'][D['y_te'] == normal]
    drng = np.random.default_rng(seed + 4000)
    n_don = 5 if SMOKE else N_DONOR
    donors = [ben_te[drng.choice(len(ben_te), n_don, replace=False)] for _ in common]
    out_att = {a: {} for a in ('random', 'greedy', 'interp', 'shap')}
    R_q = {}
    for n, m in models.items():
        t0 = time.time()
        erng = np.random.default_rng(seed + 2000)
        out_att['random'][n] = [cf_search(m.predict_proba, x, normal, groups, poolB, erng, supB)['k'] is not None for x in Xq]
        out_att['greedy'][n] = [attack_greedy(m, x, groups, d, supB, normal) for x, d in zip(Xq, donors)]
        out_att['interp'][n] = [attack_interp(m, x, groups, d, supB, normal) for x, d in zip(Xq, donors)]
        sv = tree_shap(m, bg, Xq, nf)
        Rm, GAm = reliance(sv, groups)
        R_q[n] = Rm
        srng = np.random.default_rng(seed + 8000)
        out_att['shap'][n] = [cf_search(m.predict_proba, x, normal, groups, poolB, srng, supB,
                                        order=list(np.argsort(-ga, kind='stable')))['k'] is not None
                              for x, ga in zip(Xq, GAm)]
        print(f'    {n:12s} ' + '  '.join(f'{a} {np.mean(out_att[a][n]):.3f}' for a in out_att) +
              f'  ({time.time() - t0:.0f}s)', flush=True)
    out_att['union'] = {n: list(np.any([out_att[a][n] for a in ('random', 'greedy', 'interp', 'shap')], 0))
                        for n in models}

    # ---- 9. does R predict evasion? (original model) --------------------------------------------------------
    link = {}
    for a in out_att:
        ev = np.array(out_att[a]['original'], bool)
        link[a] = dict(auc_R=auc(R_q['original'], ev))
    terc = np.quantile(R_q['original'], [1 / 3, 2 / 3])
    bins = np.digitize(R_q['original'], terc)
    ev_u = np.array(out_att['union']['original'], bool)
    link['union_by_R_tercile'] = [dict(n=int((bins == b).sum()), evasion=float(ev_u[bins == b].mean()) if (bins == b).any() else None)
                                  for b in range(3)]
    link['train_tried'] = dict(auc_R_success=auc(np.array(R_tried), np.array(succ_tried)), n=len(R_tried),
                               success=float(np.mean(succ_tried)) if succ_tried else None)

    pairs = [(a, b) for a in ('cf_guided', 'copy_guided') for b in ('cf_random', 'copy', 'at_greedy', 'original')] + \
            [('cf_random', 'original'), ('at_greedy', 'original'), ('cf_random', 'copy'), ('remove_shap', 'cf_guided')]
    res = dict(groups=[g[0] for g in groups], removed_group=groups[top_g][0], mean_group_attr=mean_ga.tolist(),
               budget={D['classes'][c]: v for c, v in budget.items()}, guided_tried=tried_g,
               n_added={'cf_random': len(y_r), 'cf_guided': len(y_g), 'copy': len(y_r), 'copy_guided': len(y_cg), 'at_greedy': len(at_y)},
               n_query=len(common), clean=clean, timing=timing, link=link,
               records=dict(test_idx=common, cls=[int(D['y_te'][t]) for t in common],
                            R={n: [float(v) for v in r] for n, r in R_q.items()}))
    for a, per in out_att.items():
        res[a] = {n: dict(evasion=float(np.mean(v)), evasion_ci=boot_ci(np.array(v, float)), evaded=[bool(x) for x in v])
                  for n, v in per.items()}
        res[a]['mcnemar'] = {f'{x}_vs_{y}': dict(zip(('a_only', 'b_only', 'p'), mcnemar(per[x], per[y]))) for x, y in pairs}
    res['_seconds'] = time.time() - t_start
    del models; gc.collect()
    return res


def main():
    global SMOKE, OUT_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='all', choices=['TON_IoT', 'UNSW_NB15', 'all'])
    ap.add_argument('--seeds', default='42,43,44')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    SMOKE = a.smoke
    if SMOKE:
        OUT_ROOT = OUT_ROOT.parent / 'results_guided_smoke'
    for ds in ('TON_IoT', 'UNSW_NB15'):
        if a.dataset not in ('all', ds):
            continue
        todo = [int(s) for s in a.seeds.split(',') if not (OUT_ROOT / ds / f'seed{s}' / 'guided.json').exists()]
        if not todo:
            print(f'{ds}: nothing to do'); continue
        D = load_data(ds)
        for s in todo:
            print(f'\n===== {ds} seed {s}', flush=True)
            res = run(D, s)
            save(res, OUT_ROOT / ds / f'seed{s}' / 'guided.json')
            print(f'  done in {res["_seconds"]:.0f}s', flush=True)
            gc.collect()
        X3._RAW.clear(); del D; gc.collect()


if __name__ == '__main__':
    main()
