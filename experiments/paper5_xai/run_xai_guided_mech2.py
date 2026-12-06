"""P5 (JISA internal review, 2026-12-05): second mechanism round, TON-IoT RF.

The review raised three confounds/baselines. At the same per-class budget n_c and acceptance rule (generation pool A,
support A) as run_xai_guided_controls / _mech, this adds:
  ord_k1f, rand_k1f, ord_k2f, rand_k2f   exactly-k arms of mech_k.json, now FILLED to n_c: candidates are drawn from all
                                         detected training attacks of the class (up to FILL_FACTOR x N_HARD_GEN), not
                                         only the N_CAND scored candidates (SHAP computed lazily for the extra ones)
  at_exh, at_exh_min                     adversarial training on EXHAUSTIVE-attack evasions of detected training attacks
                                         (every group subset x N_DONOR + N_DONOR_EXH pool-A donors): one accepted
                                         candidate per record, drawn at random (at_exh) or among the smallest subsets
                                         (at_exh_min); both arms use the same records and candidate sets
  ord_random_same, ord_shap_same         the random / SHAP-ordered search applied to exactly the training attacks for
                                         which the unguided search found its counterfactuals (same records, no refill)
and reports the overlap of the training-attack sets of cf_random, ord_shap and ord_random (reproduced, asserted).
The new models face the five attacks with the query records, donors and streams of the controls, so outcomes pair
with controls.json.

    python -m experiments.paper5_xai.run_xai_guided_mech2 [--seeds 42,43,44,45,46] [--smoke]
Output: results_guided/TON_IoT/seed<s>/mech2.json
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
from experiments.paper5_xai.run_xai_guided_controls import attack_exhaustive, N_DONOR_EXH
from experiments.paper5_xai.run_xai_guided_mech import search_fn

OUT_ROOT = ROOT / 'experiments' / 'paper5_xai' / 'results_guided'
DS = 'TON_IoT'
SMOKE = False
ATT = ('random', 'greedy', 'interp', 'shap', 'exhaustive')
FILL_FACTOR = 20       # exactly-k filled arms: at most 20 x N_HARD_GEN detected training attacks per class
AT_FACTOR = 3          # exhaustive AT: at most 3 x N_HARD_GEN training attacks per class (= at_greedy)


def gen_ordered_src(rf, D, cand_idx, cand_cls, budget, attack_classes, groups, poolA, supA, seed, order_of):
    """= run_xai_guided_controls.gen_ordered (random record order), also returning the source training indices."""
    normal, nf = D['normal'], len(D['feat'])
    grng = np.random.default_rng(seed + 6000)
    prng = np.random.default_rng(seed + 9000)
    X_, y_, k_, src = [], [], [], []
    for ci in attack_classes:
        m = prng.permutation(np.where(cand_cls == ci)[0])
        got = 0
        for j in m:
            if got >= budget[ci]:
                break
            r = cf_search(rf.predict_proba, D['X_tr'][cand_idx[j]], normal, groups, poolA, grng, supA, order=order_of(j))
            if r['k'] is not None:
                X_.append(r['x_cf']); y_.append(ci); k_.append(int(r['k'])); src.append(int(cand_idx[j])); got += 1
    return np.array(X_).reshape(-1, nf), np.array(y_, int), k_, src


def exh_candidates(rf, x, groups, donors, sup, normal, subsets):
    """all (subset, donor) copies of x that are benign for rf and inside the support: (candidates, k of each)."""
    nd = len(donors)
    cand = np.repeat(x[None], len(subsets) * nd, 0)
    ks = np.repeat([len(s) for s in subsets], nd)
    for i, s in enumerate(subsets):
        cols = np.concatenate([groups[g][1] for g in s])
        blk = cand[i * nd:(i + 1) * nd]
        blk[:, cols] = donors[:, cols]
    ok = sup.ok(cand)
    if ok.any():
        idx = np.where(ok)[0]
        hit = rf.predict_proba(cand[idx]).argmax(1) == normal
        idx = idx[hit]
        return cand[idx], ks[idx]
    return cand[:0], ks[:0]


def run(D, seed):
    from sklearn.base import clone
    from sklearn.metrics import f1_score
    t_start = time.time()
    seed_dir = OUT_ROOT / DS / f'seed{seed}'
    ref = json.loads((seed_dir / 'guided.json').read_text())
    ctl = json.loads((seed_dir / 'controls.json').read_text())
    mech = json.loads((seed_dir / 'mech.json').read_text())
    groups = attacker_groups(DS, D['feat'])
    nf, normal, G = len(D['feat']), D['normal'], len(groups)
    subsets = [c for k in range(1, G + 1) for c in combinations(range(G), k)]
    benign = D['X_tr'][D['y_tr'] == normal]
    rng = np.random.default_rng(seed + 1000)                       # = controls: pools, budget, candidates
    perm = rng.permutation(len(benign)); poolA, poolB = benign[perm[::2]], benign[perm[1::2]]
    supA, supB = Support(poolA, seed), Support(poolB, seed + 1)
    bg = D['X_tr'][np.random.default_rng(seed + 5).choice(len(D['X_tr']), N_BG, replace=False)]
    attack_classes = [ci for ci in range(len(D['classes'])) if ci != normal]
    rf = load_rf(DS, seed)
    pred_tr = rf.predict(D['X_tr'])
    timing, info = {}, {}

    # ---- budget (unguided search, with source records) + candidates + SHAP (= controls) --------------------------
    t0 = time.time()
    cf_r, y_r, k_r, src_r = [], [], [], []
    for ci in attack_classes:
        pool = np.where((D['y_tr'] == ci) & (pred_tr == ci))[0]
        for ti in rng.choice(pool, min(N_HARD_GEN, len(pool)), replace=False) if len(pool) else []:
            r = cf_search(rf.predict_proba, D['X_tr'][ti], normal, groups, poolA, rng, supA)
            if r['k'] is not None:
                cf_r.append(r['x_cf']); y_r.append(ci); k_r.append(int(r['k'])); src_r.append(int(ti))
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
    t0 = time.time()
    _, GA_tr = reliance(tree_shap(rf, bg, D['X_tr'][cand_idx], nf), groups)
    timing['shap_train'] = time.time() - t0
    shap_ord = [list(np.argsort(-GA_tr[j], kind='stable')) for j in range(len(cand_idx))]
    shap_of = {int(t): o for t, o in zip(cand_idx, shap_ord)}          # SHAP order by training index (lazy cache)

    def shap_order(idx):
        miss = [int(t) for t in idx if int(t) not in shap_of]
        for b in range(0, len(miss), 400):
            part = miss[b:b + 400]
            _, ga = reliance(tree_shap(rf, bg, D['X_tr'][part], nf), groups)
            for t, g in zip(part, ga):
                shap_of[t] = list(np.argsort(-g, kind='stable'))
        return [shap_of[int(t)] for t in idx]

    # reproduce ord_shap and ord_random with their source records (overlap with the unguided search)
    t0 = time.time()
    ord_shap = gen_ordered_src(rf, D, cand_idx, cand_cls, budget, attack_classes, groups, poolA, supA, seed, lambda j: shap_ord[j])
    orng = np.random.default_rng(seed + 9700)
    rand_ord = [list(orng.permutation(G)) for _ in range(len(cand_idx))]
    ord_random = gen_ordered_src(rf, D, cand_idx, cand_cls, budget, attack_classes, groups, poolA, supA, seed, lambda j: rand_ord[j])
    if not SMOKE:
        assert ord_shap[2] == ctl['k']['ord_shap'], 'ord_shap not reproduced'
        assert ord_random[2] == mech['k']['ord_random'], 'ord_random not reproduced'
    timing['repro'] = time.time() - t0
    S = {'cf_random': set(src_r), 'ord_shap': set(ord_shap[3]), 'ord_random': set(ord_random[3])}
    info['overlap'] = {f'{a}__{b}': dict(n_a=len(S[a]), n_b=len(S[b]), common=len(S[a] & S[b]),
                                         jaccard=len(S[a] & S[b]) / max(1, len(S[a] | S[b])))
                       for a, b in (('cf_random', 'ord_shap'), ('cf_random', 'ord_random'), ('ord_shap', 'ord_random'))}
    # chance overlap: unguided records come from a random N_HARD_GEN subset, ordered ones from a random N_CAND subset
    info['pool_sizes'] = {D['classes'][ci]: int(((D['y_tr'] == ci) & (pred_tr == ci)).sum()) for ci in attack_classes}
    print(f'  budget {sum(budget.values())}, reproduced; overlap {info["overlap"]}', flush=True)

    arms = {}
    # ---- same records: ordered searches on exactly the unguided search's training attacks ------------------------
    t0 = time.time()
    srng = np.random.default_rng(seed + 13100)
    same_ord = {'ord_random_same': [list(srng.permutation(G)) for _ in src_r], 'ord_shap_same': shap_order(src_r)}
    for n, ords in same_ord.items():
        grng = np.random.default_rng(seed + 13200)
        X_, y_, k_ = [], [], []
        for ti, ci, o in zip(src_r, y_r, ords):
            r = cf_search(rf.predict_proba, D['X_tr'][ti], normal, groups, poolA, grng, supA, order=o)
            if r['k'] is not None:
                X_.append(r['x_cf']); y_.append(int(ci)); k_.append(int(r['k']))
        arms[n] = (np.array(X_).reshape(-1, nf), np.array(y_, int), k_)
    timing['gen_same'] = time.time() - t0

    # ---- exactly-k arms filled to the budget ----------------------------------------------------------------------
    frng = np.random.default_rng(seed + 13300)
    fill_pool = {ci: frng.permutation(np.where((D['y_tr'] == ci) & (pred_tr == ci))[0])[: N_HARD_GEN * FILL_FACTOR]
                 for ci in attack_classes}
    info['fill_tried'] = {}
    for k in range(1, G):
        for kind in ('ord', 'rand'):
            n = f'{kind}_k{k}f'
            t0 = time.time()
            grng = np.random.default_rng(seed + 13400 + 10 * k + (kind == 'rand'))
            X_, y_, k_, tried = [], [], [], {}
            for ci in attack_classes:
                pool, got, pos = fill_pool[ci], 0, 0
                while got < budget[ci] and pos < len(pool):
                    blk = pool[pos: pos + 200]; pos += len(blk)
                    ords = shap_order(blk) if kind == 'ord' else [None] * len(blk)
                    for ti, o in zip(blk, ords):
                        if got >= budget[ci]:
                            break
                        choose = (lambda kk, r, o=o: list(o[:kk])) if kind == 'ord' else (lambda kk, r: list(r.choice(G, kk, replace=False)))
                        kk, z = search_fn(D['X_tr'][ti], normal, groups, poolA, grng, supA, rf.predict_proba, choose, [k])
                        if kk is not None:
                            X_.append(z); y_.append(ci); k_.append(int(kk)); got += 1
                tried[D['classes'][ci]] = int(pos)
            arms[n] = (np.array(X_).reshape(-1, nf), np.array(y_, int), k_)
            info['fill_tried'][n] = tried
            timing[f'gen_{n}'] = time.time() - t0
            print(f'  {n}: {len(y_)} added ({timing[f"gen_{n}"]:.0f}s)', flush=True)

    # ---- adversarial training on exhaustive-attack evasions ---------------------------------------------------------
    t0 = time.time()
    arng = np.random.default_rng(seed + 13500)
    ax = {'at_exh': ([], [], []), 'at_exh_min': ([], [], [])}
    info['at_exh_tried'] = {}
    for ci in attack_classes:
        pool = arng.permutation(np.where((D['y_tr'] == ci) & (pred_tr == ci))[0])[: N_HARD_GEN * AT_FACTOR]
        got, tried = 0, 0
        for ti in pool:
            if got >= budget[ci]:
                break
            tried += 1
            donors = poolA[arng.choice(len(poolA), N_DONOR + N_DONOR_EXH, replace=False)]
            C, ks = exh_candidates(rf, D['X_tr'][ti], groups, donors, supA, normal, subsets)
            if len(C):
                i_any = int(arng.integers(len(C)))
                small = np.where(ks == ks.min())[0]; i_min = int(small[arng.integers(len(small))])
                for n, i in (('at_exh', i_any), ('at_exh_min', i_min)):
                    ax[n][0].append(C[i]); ax[n][1].append(ci); ax[n][2].append(int(ks[i]))
                got += 1
        info['at_exh_tried'][D['classes'][ci]] = tried
    for n, (X_, y_, k_) in ax.items():
        arms[n] = (np.array(X_).reshape(-1, nf), np.array(y_, int), k_)
    timing['gen_at_exh'] = time.time() - t0
    for n, a in arms.items():
        print(f'  {n}: {len(a[1])} added' + (f', mean k {np.mean(a[2]):.2f}' if a[2] else ''), flush=True)

    # ---- retrain, query records, attacks (= mech) ----------------------------------------------------------------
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
    out = {a: {} for a in ATT}
    for n, (m, _) in models.items():
        t0 = time.time()
        erng = np.random.default_rng(seed + 2000)
        out['random'][n] = [cf_search(m.predict_proba, x, normal, groups, poolB, erng, supB)['k'] is not None for x in Xc]
        out['greedy'][n] = [attack_greedy(m, x, groups, d, supB, normal) for x, d in zip(Xc, donors)]
        out['interp'][n] = [attack_interp(m, x, groups, d, supB, normal) for x, d in zip(Xc, donors)]
        _, GAm = reliance(tree_shap(m, bg, Xc, nf), groups)
        s2 = np.random.default_rng(seed + 8000)
        out['shap'][n] = [cf_search(m.predict_proba, x, normal, groups, poolB, s2, supB,
                                    order=list(np.argsort(-ga, kind='stable')))['k'] is not None for x, ga in zip(Xc, GAm)]
        out['exhaustive'][n] = [attack_exhaustive(m, x, groups, d, supB, normal, subsets) for x, d in zip(Xc, donors_exh)]
        timing[f'att_{n}'] = time.time() - t0
        print(f'    {n:16s} ' + '  '.join(f'{a} {np.mean([v for v, d in zip(out[a][n], det[n]) if d]):.3f}' for a in ATT)
              + f'  ({timing[f"att_{n}"]:.0f}s)', flush=True)
    res = dict(dataset=DS, seed=seed, budget={D['classes'][c]: v for c, v in budget.items()},
               n_added={n: int(len(a[1])) for n, a in arms.items()},
               k={n: a[2] for n, a in arms.items() if a[2] is not None}, info=info, clean=clean,
               test_idx=[int(t) for t in common], detected=det,
               attacks={a: {n: [bool(v) for v in vals] for n, vals in per.items()} for a, per in out.items()},
               timing=timing, _seconds=time.time() - t_start)
    del models, rf; gc.collect()
    return res


def main():
    global OUT_ROOT, SMOKE, N_HARD_GEN, N_CAND, N_DONOR, N_DONOR_EXH
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='42,43,44,45,46')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    out_root = OUT_ROOT
    if a.smoke:
        SMOKE = True
        out_root = OUT_ROOT.parent / 'results_guided_smoke'
        N_HARD_GEN, N_CAND, N_DONOR, N_DONOR_EXH = 8, 20, 5, 5
    D = load_data(DS)
    for s in [int(x) for x in a.seeds.split(',')]:
        f = out_root / DS / f'seed{s}' / 'mech2.json'
        if f.exists():
            print(f'seed {s}: done'); continue
        print(f'\n===== {DS} seed {s} mech2.json', flush=True)
        save(run(D, s), f)


if __name__ == '__main__':
    main()
