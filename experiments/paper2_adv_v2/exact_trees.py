"""Paper 2 prototype: exact problem-space evasion of tree ensembles (RF, HistGBDT) by branch-and-bound over the action box.

For one detected attack flow with budget box [0, cap]^k (beta = 0.5), decide whether SOME action vector makes the
deployed model predict benign:
  * the action -> feature map must be monotone non-decreasing in every action for every selected feature (checked per
    flow on random actions; true on TON-IoT); then over any sub-box the exact range of every feature is
    [f(lower corner), f(upper corner)];
  * per tree, the leaves reachable from those feature intervals give, for every attack class c, an upper bound on the
    margin  score_benign - score_c  (score = sum of per-tree leaf contributions, RF = mean of leaf class fractions,
    GBDT = raw scores per class); if some class has bound < 0, no point of the sub-box is classified benign (CERTIFIED);
  * otherwise the deployed model is queried at the sub-box centre and corners; a benign prediction is a real evasion
    (WITNESS, checked with the deployed model itself); otherwise the sub-box is split along its widest (cap-relative)
    dimension.
A flow is 'evaded' (witness found), 'safe' (every sub-box certified) or 'unknown' (box budget exhausted).
Sound: 'safe' is a proof for the selected model (all inputs are mapped onto the pipeline's float32 feature grid,
Space.grid, as the deployed models see them; fix of 2026-11-26, before: RF float32 cast only, GBDT float64).
Complete in the limit; the 'unknown' share measures what the box budget left open.
Self-checks: the reconstructed ensemble reproduces the model's predictions; every search-based evasion of the v3 strongest
attack must be found as 'evaded' (a flow the search evaded but B&B certified safe is an error and stops the run).
Run from `Papers pipeline/`:
  python -m experiments.paper2_adv_v2.exact_trees --dataset TON_IoT --tag rf_none --seed 0 --n 200
"""
import argparse, itertools, json, sys, time
from pathlib import Path

import numpy as np
import numba as nb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.paper6_multimodal import run_p6_v2 as P6   # noqa: E402
from experiments.paper2_adv_v2 import run_adv_v3 as V3       # noqa: E402
from experiments.paper2_adv_v2.run_adv_r2 import unpack     # noqa: E402

OUT = V3.HERE / 'results_exact'


# ── flatten the ensemble: every tree contributes a C-vector at its reached leaf; score = base + sum ────────────────

def flatten(obj, n_classes_model):
    feats, thrs, lefts, rights, vals, roots, tcls = [], [], [], [], [], [], []
    off = 0
    if hasattr(obj, 'estimators_'):                          # random forest
        T = len(obj.estimators_)
        for est in obj.estimators_:
            t = est.tree_
            v = t.value[:, 0, :].astype(np.float64)
            v = v / np.maximum(v.sum(1, keepdims=True), 1e-300) / T
            leaf = t.children_left == -1
            feats.append(np.where(leaf, -1, t.feature)); thrs.append(t.threshold.astype(np.float64))
            lefts.append(np.where(leaf, -1, t.children_left + off)); rights.append(np.where(leaf, -1, t.children_right + off))
            vals.append(np.where(leaf[:, None], v, 0.0)); roots.append(off); tcls.append(-1); off += t.node_count
        base = np.zeros(n_classes_model)
        f32 = True
    else:                                                    # HistGradientBoostingClassifier
        K = len(obj._predictors[0])
        base = np.asarray(obj._baseline_prediction, np.float64).reshape(-1)
        if K == 1:
            raise SystemExit('binary HistGBDT not supported in the prototype')
        for it in obj._predictors:
            for k, pr in enumerate(it):
                nd = pr.nodes
                leaf = nd['is_leaf'].astype(bool)
                v = np.zeros((len(nd), K)); v[leaf, k] = nd['value'][leaf]
                feats.append(np.where(leaf, -1, nd['feature_idx'].astype(np.int64)))
                thrs.append(nd['num_threshold'].astype(np.float64))
                lefts.append(np.where(leaf, -1, nd['left'].astype(np.int64) + off))
                rights.append(np.where(leaf, -1, nd['right'].astype(np.int64) + off))
                vals.append(v); roots.append(off); tcls.append(k); off += len(nd)
        f32 = False
    return dict(feat=np.concatenate(feats).astype(np.int64), thr=np.concatenate(thrs), left=np.concatenate(lefts).astype(np.int64),
                right=np.concatenate(rights).astype(np.int64), val=np.vstack(vals), root=np.array(roots, np.int64),
                base=base, f32=f32, tcls=np.array(tcls, np.int64))


@nb.njit(cache=True)
def _score_points(X, feat, thr, left, right, val, root, base):
    n, C = X.shape[0], val.shape[1]
    out = np.empty((n, C))
    for i in range(n):
        s = base.copy()
        for r in root:
            j = r
            while feat[j] >= 0:
                j = left[j] if X[i, feat[j]] <= thr[j] else right[j]
            s += val[j]
        out[i] = s
    return out


@nb.njit(parallel=True, cache=True)
def _margin_bounds(LO, HI, feat, thr, left, right, val, root, base, b):
    """upper bound of score_b - score_c over the feature boxes [LO_i, HI_i], for every class c (inf for c = b)"""
    n, C = LO.shape[0], val.shape[1]
    out = np.empty((n, C))
    for i in nb.prange(n):
        U = np.empty(C)
        for c in range(C):
            U[c] = base[b] - base[c]
        stack = np.empty(4096, np.int64)
        best = np.empty(C)
        for r in root:
            for c in range(C):
                best[c] = -1e300
            sp = 0
            stack[0] = r; sp = 1
            while sp > 0:
                sp -= 1
                j = stack[sp]
                if feat[j] < 0:
                    for c in range(C):
                        m = val[j, b] - val[j, c]
                        if m > best[c]:
                            best[c] = m
                    continue
                f = feat[j]
                if LO[i, f] <= thr[j]:
                    stack[sp] = left[j]; sp += 1
                if HI[i, f] > thr[j]:
                    stack[sp] = right[j]; sp += 1
            for c in range(C):
                U[c] += best[c]
        U[b] = np.inf
        out[i] = U
    return out


# ── branch and bound for a batch of flows ─────────────────────────────────────────────────────────────────────────

def features(sp, R, A):
    return sp.minmax(sp.selected(R, A))


def check_monotone(sp, R, cap, rng, n=64):
    """every selected feature non-decreasing in every action on random pairs a <= a' (per flow)"""
    k = cap.shape[1]
    ok = np.ones(len(R), bool)
    for _ in range(n):
        a = rng.uniform(0, 1, (len(R), k)) * cap
        d = rng.uniform(0, 1, (len(R), k)) * cap * (rng.uniform(0, 1, (len(R), k)) < 0.5)
        F1, F2 = features(sp, R, a), features(sp, R, np.minimum(a + d, cap))
        ok &= (F2 >= F1 - 1e-9).all(1)
    return ok


def bnb(sp, model, E, R, cap, b_model, normal, max_boxes, batch=4096, split='strong', n_rand=8, seed=0):
    """b_model: benign column of the flattened ensemble (model.classes_ order); normal: benign column of model.proba
    (dataset class order). Returns status per flow: 1 evaded, 0 safe, -1 unknown; boxes used; witness actions.
    split='mid': bisect the widest (cap-relative) dimension. split='strong': bound both halves for every dimension and
    keep the dimension whose worse half has the lowest bound (children certified by that bound are closed at once).
    Witnesses: centre, both corners and n_rand random points per open box are screened with the flattened ensemble and
    every hit is confirmed with the deployed model (only confirmed hits count)."""
    n, k = cap.shape
    status = np.full(n, -2, int)
    used = np.zeros(n, int)
    wit = np.full((n, k), np.nan)
    rng = np.random.default_rng(seed + 991)
    fl = np.arange(n); lo = np.zeros((n, k)); hi = cap.copy()
    rnd32 = lambda X: X.astype(np.float32).astype(np.float64)   # float32 fix: features() is already on the pipeline grid (monotone); models take float32
    args = (E['feat'], E['thr'], E['left'], E['right'], E['val'], E['root'], E['base'])

    def bound(Rb, l_, h_):
        return _margin_bounds(rnd32(features(sp, Rb, l_)), rnd32(features(sp, Rb, h_)), *args, b_model).min(1)

    first = True
    while len(fl):
        out_fl, out_lo, out_hi = [], [], []
        for s in range(0, len(fl), batch):
            f_, l_, h_ = fl[s:s + batch], lo[s:s + batch], hi[s:s + batch]
            live = status[f_] == -2
            f_, l_, h_ = f_[live], l_[live], h_[live]
            if not len(f_):
                continue
            Rb = R[f_]
            if first:                                   # root boxes: bound them (children arrive pre-bounded)
                cand = ~(bound(Rb, l_, h_) < 0)
                np.add.at(used, f_, 1)
            else:
                cand = np.ones(len(f_), bool)
            ev = np.zeros(len(f_), bool); wa = np.full((len(f_), k), np.nan)
            if cand.any():
                ci = np.where(cand)[0]
                pts = [0.5 * (l_[ci] + h_[ci]), h_[ci], l_[ci]]
                pts += [l_[ci] + rng.uniform(0, 1, (len(ci), k)) * (h_[ci] - l_[ci]) for _ in range(n_rand)]
                for pt in pts:
                    todo = ~ev[ci]
                    if not todo.any():
                        break
                    jj, p = ci[todo], pt[todo]
                    X = features(sp, Rb[jj], p)
                    S = _score_points(rnd32(X), *args)
                    hit = S.argmax(1) == b_model
                    if hit.any():
                        conf = model.proba(X[hit]).argmax(1) == normal
                        ok = jj[hit][conf]
                        ev[ok] = True; wa[ok] = p[hit][conf]
            for i in np.where(ev)[0]:
                if status[f_[i]] == -2:
                    status[f_[i]] = 1; wit[f_[i]] = wa[i]
            sp_ = cand & ~ev & (status[f_] == -2)
            over = sp_ & (used[f_] >= max_boxes)
            status[f_[over]] = -1
            sp_ &= ~over
            if not sp_.any():
                continue
            ff, ll, hh, Rs = f_[sp_], l_[sp_], h_[sp_], Rb[sp_]
            m = len(ff); ar = np.arange(m)
            if split == 'mid':
                dims = [((hh - ll) / np.maximum(cap[ff], 1e-12)).argmax(1)]
            else:
                dims = [np.full(m, d) for d in range(k)]
            kids = []
            for d in dims:
                mid = 0.5 * (ll[ar, d] + hh[ar, d])
                h1 = hh.copy(); h1[ar, d] = mid
                l2 = ll.copy(); l2[ar, d] = mid
                kids.append((ll, h1, l2, hh))
            if split == 'mid':
                best = np.zeros(m, int)
                b1 = bound(Rs, kids[0][0], kids[0][1]); b2 = bound(Rs, kids[0][2], kids[0][3])
                B1, B2 = b1[:, None], b2[:, None]
            else:
                B1 = np.stack([bound(Rs, a, b) for a, b, _, _ in kids], 1)
                B2 = np.stack([bound(Rs, c, d) for _, _, c, d in kids], 1)
                worse = np.maximum(B1, B2); better = np.minimum(B1, B2)
                # lowest worse-half bound; ties broken by the better half (prefer closing one child)
                key = worse + 1e-9 * better
                wide = (hh - ll) > 1e-12 * np.maximum(cap[ff], 1)
                key = np.where(wide, key, np.inf)
                best = key.argmin(1)
            np.add.at(used, ff, 2)
            for half, Bh in ((0, B1), (1, B2)):
                bb = Bh[ar, best]
                open_ = ~(bb < 0)
                if open_.any():
                    L = np.stack([kids[j][2 * half] for j in range(len(kids))], 1)[ar, best]
                    H = np.stack([kids[j][2 * half + 1] for j in range(len(kids))], 1)[ar, best]
                    out_fl.append(ff[open_]); out_lo.append(L[open_]); out_hi.append(H[open_])
        first = False
        if out_fl:
            fl, lo, hi = np.concatenate(out_fl), np.vstack(out_lo), np.vstack(out_hi)
            keep = status[fl] == -2
            fl, lo, hi = fl[keep], lo[keep], hi[keep]
        else:
            fl = np.zeros(0, int)
    status[status == -2] = 0          # every remaining box certified
    return status, used, wit


@nb.njit(parallel=True, cache=True)
def _pick_split(LO, HI, cs, feat, thr, left, right, root, tcls, b):
    """per box: the feature straddled by the most reachable nodes of the trees that score classes b and cs[i]
    (all trees for RF), and the median of its straddled thresholds; f = -1 if no node is straddled"""
    n, nf = LO.shape
    fo = np.full(n, -1, np.int64)
    to = np.zeros(n)
    for i in nb.prange(n):
        cnt = np.zeros(nf, np.int64)
        stack = np.empty(4096, np.int64)
        c = cs[i]
        for ti in range(root.shape[0]):
            tc = tcls[ti]
            if tc >= 0 and tc != b and tc != c:
                continue
            stack[0] = root[ti]
            sp = 1
            while sp > 0:
                sp -= 1
                j = stack[sp]
                f = feat[j]
                if f < 0:
                    continue
                gl = LO[i, f] <= thr[j]
                gr = HI[i, f] > thr[j]
                if gl and gr:
                    cnt[f] += 1
                if gl:
                    stack[sp] = left[j]
                    sp += 1
                if gr:
                    stack[sp] = right[j]
                    sp += 1
        fb = np.argmax(cnt)
        if cnt[fb] == 0:
            continue
        buf = np.empty(cnt[fb])
        q = 0
        for ti in range(root.shape[0]):
            tc = tcls[ti]
            if tc >= 0 and tc != b and tc != c:
                continue
            stack[0] = root[ti]
            sp = 1
            while sp > 0:
                sp -= 1
                j = stack[sp]
                f = feat[j]
                if f < 0:
                    continue
                gl = LO[i, f] <= thr[j]
                gr = HI[i, f] > thr[j]
                if gl and gr and f == fb:
                    buf[q] = thr[j]
                    q += 1
                if gl:
                    stack[sp] = left[j]
                    sp += 1
                if gr:
                    stack[sp] = right[j]
                    sp += 1
        buf = np.sort(buf[:q])
        fo[i] = fb
        to[i] = buf[q // 2]
    return fo, to


def root_boxes(sp, R, cap):
    """Split each flow's budget box where the map can change direction, so that inside every root box every selected
    feature is monotone (non-increasing or non-decreasing) in every action (derivation in the docstring of bnb_feat):
      * added packets at 1 - p and 2 - p (p = source packets): the delay only acts once the flow has >= 2 packets
        (duration and rates jump there), and the UNSW-NB15 mean packet size divides by max(p', 1);
      * UNSW-NB15, padding bytes at h*p - b (h = header bytes per added packet): d smean / d a_p has the sign of
        h*p - b - a_b, so it flips there.
    Boxes are closed; the left part of a split at s ends at the float below s, so every action lies in some box.
    Returns (owner flow, lo, hi)."""
    n, k = cap.shape
    rr = sp.raw
    p = R[:, rr['p']]
    cuts = [[] for _ in range(k)]
    cuts_p = np.stack([1 - p, 2 - p], 1)
    cut_b = None
    if not sp.cic and sp.ds != 'TON_IoT':
        b = R[:, rr['b']]
        h = np.where(p > 0, np.minimum(np.maximum(b / np.maximum(p, 1.0), 28.0), 40.0), 40.0)
        cut_b = h * p - b
    own, LO, HI = [], [], []
    for i in range(n):
        per_dim = []
        for d in range(k):
            pts = []
            if d == 1:
                pts = sorted({float(c) for c in cuts_p[i] if 0 < c < cap[i, 1]})
            if d == 0 and cut_b is not None and 0 < cut_b[i] < cap[i, 0]:
                pts = [float(cut_b[i])]
            edges = [0.0] + pts + [float(cap[i, d])]
            per_dim.append([(edges[j] if j == 0 else edges[j], np.nextafter(edges[j + 1], -np.inf)
                             if j + 1 < len(edges) - 1 else edges[j + 1]) for j in range(len(edges) - 1)])
        for combo in itertools.product(*per_dim):
            own.append(i)
            LO.append([c[0] for c in combo])
            HI.append([c[1] for c in combo])
    return np.array(own, int), np.array(LO, np.float64), np.array(HI, np.float64)


def _corner_bits(k):
    return np.array(list(itertools.product((0, 1), repeat=k)), bool)


def bnb_feat(sp, model, E, R, cap, b_model, normal, max_boxes, batch=2048, n_rand=8, seed=0, chunk=25, iters=40):
    """Branch and bound with feature-threshold case splits (combined-trees bound), for maps that are monotone in every
    action inside every root box (root_boxes), in either direction.
    A node is (action box [lo, hi], feature clamps [CL, CH]) and stands for the actions a in the box whose features lie
    in the clamps. Because each feature is monotone in each action on the box, its exact range over the box is spanned
    by the 2^k box corners; the node's feature box is that range intersected with the clamps, and the per-tree
    reachable-leaf bound over it is as in bnb. An undecided node is split on the feature threshold (f, t) straddled by
    most trees of the benign class and of the binding class: child 1 adds F_f <= t, child 2 adds F_f > t, so trees that
    share a threshold can no longer take opposite branches. Each child's action box is shrunk soundly: along action d,
    g(x) = min (child 1) or max (child 2) of F_f over the corners of the other actions is monotone in x, so the actions
    that can satisfy the case form an interval of x; bisection keeps the bracket end that contains it. Nodes with no
    straddled threshold are bisected in action space. Witnesses: centre, both corners and n_rand random actions per open
    node, screened with the flattened ensemble and confirmed with the deployed model. Rows of R are (virtual) flows."""
    n, k = cap.shape
    nf = features(sp, R[:1], np.zeros((1, k))).shape[1]
    status = np.full(n, -2, int)
    used = np.zeros(n, int)
    wit = np.full((n, k), np.nan)
    rng = np.random.default_rng(seed + 997)
    rnd32 = lambda X: X.astype(np.float32).astype(np.float64)   # float32 fix: features() is already on the pipeline grid (monotone); models take float32
    args = (E['feat'], E['thr'], E['left'], E['right'], E['val'], E['root'], E['base'])
    BITS = _corner_bits(k)

    def F(Rb, A):
        return rnd32(features(sp, Rb, A))

    def frange(Rb, lo, hi):
        m = len(lo)
        P = np.where(BITS[:, None, :], hi[None], lo[None]).reshape(-1, k)
        V = F(np.tile(Rb, (len(BITS), 1)), P).reshape(len(BITS), m, -1)
        return V.min(0), V.max(0)

    def tighten(Rb, lo, hi, f, t, side):
        m = len(lo)
        ar = np.arange(m)
        lo, hi = lo.copy(), hi.copy()
        ok = (lambda v: v <= t) if side == 0 else (lambda v: v > t)
        for d in range(k):
            a, z = lo[:, d].copy(), hi[:, d].copy()
            if not (z > a).any():
                continue
            oth = [e for e in range(k) if e != d]
            bits = _corner_bits(k - 1)
            Rt = np.tile(Rb, (len(bits), 1))

            def g(x):
                P = np.empty((len(bits), m, k))
                for ci, bb in enumerate(bits):
                    for j, e in enumerate(oth):
                        P[ci, :, e] = hi[:, e] if bb[j] else lo[:, e]
                    P[ci, :, d] = x
                V = F(Rt, P.reshape(-1, k)).reshape(len(bits), m, -1)[:, ar, f]
                return V.min(0) if side == 0 else V.max(0)
            oa, oz = ok(g(a)), ok(g(z))
            inc = (z > a) & oa & ~oz              # feasible x lie in [a, x*]: shrink hi
            dec = (z > a) & ~oa & oz              # feasible x lie in [x*, z]: shrink lo
            act = inc | dec
            for _ in range(iters):
                if not act.any():
                    break
                mid = 0.5 * (a + z)
                om = ok(g(mid))
                a = np.where(act & ((inc & om) | (dec & ~om)), mid, a)
                z = np.where(act & ((inc & ~om) | (dec & om)), mid, z)
            hi[:, d] = np.where(inc, z, hi[:, d])
            lo[:, d] = np.where(dec, a, lo[:, d])
        return lo, hi

    own, LO0, HI0 = root_boxes(sp, R, cap)
    for c0 in range(0, n, chunk):
        ids = np.arange(c0, min(n, c0 + chunk))
        sel = np.isin(own, ids)
        fl, lo, hi = own[sel], LO0[sel], HI0[sel]
        CL = np.full((len(fl), nf), -np.inf)
        CH = np.full((len(fl), nf), np.inf)
        while len(fl):
            nxt = [[], [], [], [], []]
            for s in range(0, len(fl), batch):
                f_, l_, h_, cl, ch = fl[s:s + batch], lo[s:s + batch], hi[s:s + batch], CL[s:s + batch], CH[s:s + batch]
                live = status[f_] == -2
                f_, l_, h_, cl, ch = f_[live], l_[live], h_[live], cl[live], ch[live]
                if not len(f_):
                    continue
                Rb = R[f_]
                FLO, FHI = frange(Rb, l_, h_)
                FLO, FHI = np.maximum(FLO, cl), np.minimum(FHI, ch)
                empty = (FLO > FHI).any(1)
                U = _margin_bounds(FLO, FHI, *args, b_model)
                cand = ~(empty | (U.min(1) < 0))
                np.add.at(used, f_, 1)
                ev = np.zeros(len(f_), bool)
                wa = np.full((len(f_), k), np.nan)
                if cand.any():
                    ci = np.where(cand)[0]
                    pts = [0.5 * (l_[ci] + h_[ci]), h_[ci], l_[ci]]
                    pts += [l_[ci] + rng.uniform(0, 1, (len(ci), k)) * (h_[ci] - l_[ci]) for _ in range(n_rand)]
                    for pt in pts:
                        todo = ~ev[ci]
                        if not todo.any():
                            break
                        jj, p = ci[todo], pt[todo]
                        X = features(sp, Rb[jj], p)
                        hit = _score_points(rnd32(X), *args).argmax(1) == b_model
                        if hit.any():
                            conf = model.proba(X[hit]).argmax(1) == normal
                            okk = jj[hit][conf]
                            ev[okk] = True
                            wa[okk] = p[hit][conf]
                for i in np.where(ev)[0]:
                    if status[f_[i]] == -2:
                        status[f_[i]] = 1
                        wit[f_[i]] = wa[i]
                spl = cand & ~ev & (status[f_] == -2)
                over = spl & (used[f_] >= max_boxes)
                status[f_[over]] = -1
                spl &= ~over
                if not spl.any():
                    continue
                ff, ll, hh, cl, ch, Rs = f_[spl], l_[spl], h_[spl], cl[spl], ch[spl], Rb[spl]
                Us = U[spl].copy()
                Us[:, b_model] = np.inf
                cs = Us.argmin(1).astype(np.int64)
                fo, to = _pick_split(FLO[spl], FHI[spl], cs, E['feat'], E['thr'], E['left'], E['right'], E['root'],
                                     E['tcls'], b_model)
                fs = fo >= 0
                if fs.any():                              # feature-threshold case split
                    ar = np.where(fs)[0]
                    r = np.arange(len(ar))
                    fsel, tsel = fo[ar], to[ar]
                    for side in (0, 1):
                        L, H = tighten(Rs[ar], ll[ar], hh[ar], fsel, tsel, side)
                        cL, cH = cl[ar].copy(), ch[ar].copy()
                        if side == 0:
                            cH[r, fsel] = np.minimum(cH[r, fsel], tsel)
                        else:
                            cL[r, fsel] = np.maximum(cL[r, fsel], np.nextafter(tsel, np.inf))
                        for lst, v in zip(nxt, (ff[ar], L, H, cL, cH)):
                            lst.append(v)
                if (~fs).any():                           # no straddled threshold: bisect the widest action
                    ar = np.where(~fs)[0]
                    r = np.arange(len(ar))
                    l0, h0 = ll[ar], hh[ar]
                    d = ((h0 - l0) / np.maximum(cap[ff[ar]], 1e-12)).argmax(1)
                    mid = 0.5 * (l0[r, d] + h0[r, d])
                    h1 = h0.copy()
                    h1[r, d] = mid
                    l2 = l0.copy()
                    l2[r, d] = mid
                    for L, H in ((l0, h1), (l2, h0)):
                        for lst, v in zip(nxt, (ff[ar], L, H, cl[ar], ch[ar])):
                            lst.append(v)
            if nxt[0]:
                fl, lo, hi, CL, CH = (np.concatenate(nxt[0]), np.vstack(nxt[1]), np.vstack(nxt[2]),
                                      np.vstack(nxt[3]), np.vstack(nxt[4]))
                keep = status[fl] == -2
                fl, lo, hi, CL, CH = fl[keep], lo[keep], hi[keep], CL[keep], CH[keep]
            else:
                fl = np.zeros(0, int)
        print(f'  rows {ids[0]}-{ids[-1]}: evaded {int((status[ids] == 1).sum())}, '
              f'unknown {int((status[ids] == -1).sum())}', flush=True)
    status[status == -2] = 0
    return status, used, wit


def check_monotone_boxes(sp, R, cap, rng, n=64):
    """sampled check of the root-box guarantee: inside each root box, no (feature, action) pair changes direction"""
    own, LO, HI = root_boxes(sp, R, cap)
    Rb = R[own]
    k = cap.shape[1]
    nf = features(sp, Rb[:1], np.zeros((1, k))).shape[1]
    pos = np.zeros((len(own), nf, k), bool)
    neg = np.zeros((len(own), nf, k), bool)
    for _ in range(n):
        A = LO + rng.uniform(0, 1, LO.shape) * (HI - LO)
        face = rng.uniform(0, 1, LO.shape) < 0.25
        A = np.where(face, np.where(rng.uniform(0, 1, LO.shape) < 0.5, LO, HI), A)
        F0 = features(sp, Rb, A)
        for d in range(k):
            B = A.copy()
            B[:, d] = A[:, d] + rng.uniform(0, 1, len(A)) * (HI[:, d] - A[:, d])
            dF = features(sp, Rb, B) - F0
            mv = (B[:, d] > A[:, d])[:, None]
            pos[:, :, d] |= mv & (dF > 1e-12)
            neg[:, :, d] |= mv & (dF < -1e-12)
    bad = (pos & neg).any((1, 2))
    ok = np.ones(len(R), bool)
    ok[own[bad]] = False
    return ok, len(own)


def ttl_classes(sp, E, R, f32):
    """Exact grouping of TTL 1-255 per flow (UNSW-NB15): a TTL choice only sets sttl and ct_state_ttl, so two TTLs give
    the same ensemble output for every action iff, on both columns, the same number of ensemble thresholds lies below
    the (min-max scaled) value. Returns per flow a dict key -> representative TTL, and the key function."""
    fi, fc = sp.out['ttl'], sp.out['cst']
    th = {f: np.sort(E['thr'][E['feat'] == f]) for f in (fi, fc)}
    sc = lambda v, f: sp.grid_raw(np.reshape(np.asarray(v, np.float64), (-1, 1)), [f]).reshape(np.shape(v))   # float32 fix: pipeline grid

    def key(t, cst):
        return np.stack([np.searchsorted(th[fi], sc(t, fi), 'left'), np.searchsorted(th[fc], sc(cst, fc), 'left')], 1)
    reps = [dict() for _ in range(len(R))]
    for t in range(1, 256):
        tt, cc = sp.ttl_columns(R, float(t))
        K = key(tt, cc)
        for i in range(len(R)):
            reps[i].setdefault(tuple(K[i]), float(t))
    return reps, key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='TON_IoT')
    ap.add_argument('--tag', default='rf_none')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n', type=int, default=200, help='detected attack flows (first n of the v3 attack set order); 0 = all')
    ap.add_argument('--beta', type=float, default=0.5)
    ap.add_argument('--max-boxes', type=int, default=20000)
    ap.add_argument('--split', default='strong', choices=('strong', 'mid', 'feat'))
    ap.add_argument('--n-rand', type=int, default=8)
    ap.add_argument('--batch', type=int, default=4096)
    ap.add_argument('--out-suffix', default='')
    ap.add_argument('--reuse', action='store_true', help='reuse the candidate-TTL status of an earlier run with the same output name')
    ap.add_argument('--shard', type=int, default=0, help='run only flows shard, shard+nshards, ... of the --n selection')
    ap.add_argument('--nshards', type=int, default=1, help='>1: split the flows over parallel processes; merge with merge_exact_shards.py')
    a = ap.parse_args()
    t0 = time.time()
    D = P6.load(a.dataset, keep_raw=True)
    sp = V3.Space(D)
    kind = a.tag.split('_')[0]
    model = V3.load_model(kind, V3.MOD / a.dataset / a.tag / f'seed{a.seed}', sp, len(D['classes']))
    meta = json.loads((V3.OUT / a.dataset / 'attack_set.json').read_text())
    idx = np.array(meta['idx'])
    res = json.loads((V3.OUT / a.dataset / a.tag / f'seed{a.seed}.json').read_text())
    R = D['raw']['Rte'][idx].astype(np.float64)
    normal = D['normal']
    MM0 = features(sp, R, np.zeros((len(R), sp.k)))
    det = model.proba(MM0).argmax(1) != normal
    assert det.sum() == res['n_detected'], (det.sum(), res['n_detected'])
    Rd = R[det]
    ev_search = unpack(res['ev_strongest_b0.5'], len(Rd))
    take = np.arange(len(Rd)) if a.n == 0 else np.arange(min(a.n, len(Rd)))
    if a.nshards > 1:                     # interleaved split: shard i takes flows i, i+k, i+2k, ... of the selection
        take = take[a.shard::a.nshards]
    Rd, ev_search = Rd[take], ev_search[take]
    cap = sp.caps(Rd, a.beta)
    # flatten and self-check the reconstruction against the model on clean and random perturbed points
    obj = model.obj
    E = flatten(obj, len(obj.classes_))
    cls = np.asarray(obj.classes_)
    b_model = int(np.where(cls == normal)[0][0])
    rng = np.random.default_rng(0)
    Xc = np.vstack([MM0[:2000], features(sp, Rd, rng.uniform(0, 1, cap.shape) * cap)])
    Xr = Xc.astype(np.float32).astype(np.float64)
    S = _score_points(Xr, E['feat'], E['thr'], E['left'], E['right'], E['val'], E['root'], E['base'])
    agree = (cls[S.argmax(1)] == model.proba(Xc).argmax(1)).mean()
    print(f'reconstruction agrees with the model on {agree:.5f} of {len(Xc)} points', flush=True)
    assert agree > 0.999, 'ensemble reconstruction does not match the model'
    if a.split == 'feat':
        mono, nbox = check_monotone_boxes(sp, Rd, cap, rng)
        print(f'map monotone in every action inside the {nbox} root boxes on {mono.mean():.4f} of flows', flush=True)
        assert mono.all(), 'map changes direction inside a root box: the corner range is not exact here'
        # discrete TTL choices (UNSW-NB15): one virtual flow per choice, with sttl / ct_state_ttl written into the record
        ttl_list = [None] + (list(sp.ttl_cands) if sp.has_ttl else [])
        Rv = []
        for ch in ttl_list:
            Rc = Rd.copy()
            if ch is not None:
                t, cst = sp.ttl_columns(Rd, ch)
                Rc[:, sp.raw['ttl']], Rc[:, sp.raw['cst']] = t, cst
            Rv.append(Rc)
        T = len(ttl_list)
        Rv, capv = np.vstack(Rv), np.tile(cap, (T, 1))
        if T > 1:        # the virtual records must reproduce the attack code's TTL path exactly
            Av = rng.uniform(0, 1, capv.shape) * capv
            ref = np.vstack([sp.minmax(sp.selected(Rd, Av[q * len(Rd):(q + 1) * len(Rd)], sp.ttl_columns(Rd, ch)))
                             for q, ch in enumerate(ttl_list)])
            err = float(np.nanmax(np.abs(features(sp, Rv, Av) - ref)))
            print(f'TTL choices {ttl_list[1:]}: virtual-record error {err:.1e}', flush=True)
            assert err < 1e-9
            Xv = features(sp, Rv, Av)
            Xr = Xv.astype(np.float32).astype(np.float64)
            S = _score_points(Xr, E['feat'], E['thr'], E['left'], E['right'], E['val'], E['root'], E['base'])
            agree = (cls[S.argmax(1)] == model.proba(Xv).argmax(1)).mean()
            print(f'reconstruction agrees on {agree:.5f} of {len(Xv)} TTL-modified points', flush=True)
            assert agree > 0.999
        prev = OUT / a.dataset / a.tag / f'seed{a.seed}_n{len(Rd)}{a.out_suffix}.json'
        if a.reuse and prev.exists():
            old = json.loads(prev.read_text())
            status, used = np.array(old['status']), np.full(len(Rd), -1)
            print(f'reused candidate-TTL status from {prev.name}', flush=True)
        else:
            sv, usedv, witv = bnb_feat(sp, model, E, Rv, capv, b_model, normal, a.max_boxes, batch=a.batch,
                                       n_rand=a.n_rand, seed=a.seed)
            sv, usedv = sv.reshape(T, len(Rd)), usedv.reshape(T, len(Rd))
            status = np.where((sv == 1).any(0), 1, np.where((sv == -1).any(0), -1, 0))
            used = usedv.sum(0)
        wit = None
        status_free = status.copy()
        if sp.has_ttl:
            # free TTL (1-255, the attacks' 'ad_free'): exact over the TTL equivalence classes, on the flows that
            # no candidate TTL evades (a candidate-TTL evasion is also a free-TTL evasion)
            reps, key = ttl_classes(sp, E, Rd, E['f32'])
            done = [key(*sp.ttl_columns(Rd, ch)) for ch in ttl_list]          # classes already covered
            rows, own = [], []
            for i in np.where(status != 1)[0]:
                cov = {tuple(K[i]) for K in done}
                for kk, t in reps[i].items():
                    if kk not in cov:
                        Rc = Rd[i].copy()
                        tt, cc = sp.ttl_columns(Rd[i:i + 1], t)
                        Rc[sp.raw['ttl']], Rc[sp.raw['cst']] = tt[0], cc[0]
                        rows.append(Rc); own.append(i)
            ncls = np.array([len(r) for r in reps])
            print(f'free TTL: {ncls.min()}-{ncls.max()} classes per flow (median {np.median(ncls):.0f}); '
                  f'{len(rows)} extra (flow, class) pairs on {int((status != 1).sum())} flows', flush=True)
            if rows:
                Rx, own = np.array(rows), np.array(own)
                sx, ux, _ = bnb_feat(sp, model, E, Rx, cap[own], b_model, normal, a.max_boxes, batch=a.batch,
                                     n_rand=a.n_rand, seed=a.seed + 1)
                for i in np.unique(own):
                    si = sx[own == i]
                    if (si == 1).any():
                        status_free[i] = 1
                    elif (si == -1).any() and status_free[i] == 0:
                        status_free[i] = -1
    else:
        mono = check_monotone(sp, Rd, cap, rng)
        print(f'monotone map on {mono.mean():.4f} of flows', flush=True)
        assert mono.all(), 'feature map not monotone on some flows: the corner bound is not exact here'
        status, used, wit = bnb(sp, model, E, Rd, cap, b_model, normal, a.max_boxes, split=a.split, n_rand=a.n_rand,
                                seed=a.seed, batch=a.batch)
    t1 = time.time()
    exact_ev = status == 1
    unknown = status == -1
    if a.split == 'feat' and sp.has_ttl:
        # candidate-TTL exact result vs the candidate-TTL grid; free-TTL exact result vs every attack (incl. ad_free)
        ev_grid = unpack(res['ev_both_b0.5'], len(D['raw']['Rte'][idx][det]))[take]
        miss = ev_grid & (status == 0)
        miss_free = ev_search & (status_free == 0)
        print(f'check: candidate-TTL grid evasions certified {int(miss.sum())}; any-attack evasions free-TTL certified '
              f'{int(miss_free.sum())}', flush=True)
        miss = miss | miss_free
    else:
        miss = ev_search & (status == 0)
    out = dict(dataset=a.dataset, tag=a.tag, seed=a.seed, beta=a.beta, n_flows=int(len(Rd)), max_boxes=a.max_boxes, split=a.split, n_rand=a.n_rand,
               search_asr=float(ev_search.mean()), exact_evaded=float(exact_ev.mean()), certified_safe=float((status == 0).mean()),
               unknown=float(unknown.mean()), exact_asr_bounds=[float(exact_ev.mean()), float((exact_ev | unknown).mean())],
               search_missed=int((exact_ev & ~ev_search).sum()), search_evaded_but_certified=int(miss.sum()),
               boxes_median=float(np.median(used)), boxes_max=int(used.max()), seconds=round(t1 - t0, 1),
               status=status.tolist())
    if a.split == 'feat' and sp.has_ttl:
        out.update(exact_evaded_free_ttl=float((status_free == 1).mean()), unknown_free_ttl=float((status_free == -1).mean()),
                   exact_asr_bounds_free_ttl=[float((status_free == 1).mean()), float((status_free != 0).mean())],
                   grid_cands_asr=float(ev_grid.mean()), status_free_ttl=status_free.tolist(),
                   note='exact_evaded: TTL unchanged or one of the 4 candidates (grid threat model); '
                        '_free_ttl: any TTL 1-255; search_asr is the union of all attacks incl. free TTL')
    p = OUT / a.dataset / a.tag / f'seed{a.seed}_n{len(Rd)}{a.out_suffix}.json'
    if a.nshards > 1:
        out.update(shard=a.shard, nshards=a.nshards, n_selected=a.n, used=np.asarray(used).tolist(),
                   ev_search=ev_search.astype(int).tolist(), take=take.tolist())
        if a.split == 'feat' and sp.has_ttl:
            out.update(ev_grid=ev_grid.astype(int).tolist())
        p = OUT / a.dataset / a.tag / 'shards' / f'seed{a.seed}_n{a.n}{a.out_suffix}_shard{a.shard}of{a.nshards}.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not k.startswith('status')}, indent=1), flush=True)
    assert miss.sum() == 0, 'a flow evaded by the search was certified safe: bound or map is wrong'


if __name__ == '__main__':
    main()
