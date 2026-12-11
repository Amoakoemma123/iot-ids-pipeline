"""Seed+record bootstrap for Release DGM (multiclass, attack categories only), same design as compare.py.

Each arm = runs/dgm/<variant>/s<seed>/{pred,ytest}.npy for seeds 0-4. One replicate: resample seeds with
replacement (same draw for both arms), and within each seed resample that arm's test records with replacement;
metric per arm per seed, then mean over seeds of (intervention - control). 10,000 replicates, 95% percentile CI.
Records are not paired across arms (intervention 1 changes the test set); seeds are paired by index.

Usage: compare_dgm.py <control_variant> <intervention_variant>   (run from partB/)
"""
import json, sys, os
import numpy as np
from sklearn.metrics import f1_score

rng = np.random.default_rng(20261210)
B = 10000
SEEDS = range(5)
LABELS = None


def load(v):
    out = []
    for s in SEEDS:
        d = f"runs/dgm/{v}/s{s}"
        out.append((np.load(os.path.join(d, "ytest.npy"), allow_pickle=True).astype(int),
                    np.load(os.path.join(d, "pred.npy"), allow_pickle=True).astype(int)))
    return out


def fast_f1(y, p, labs, idx):
    """weighted and macro F1 for B resamples given index matrix idx (B x n), via per-class counts."""
    K = len(labs); lab_pos = {l: i for i, l in enumerate(labs)}
    yi = np.vectorize(lambda t: lab_pos.get(t, -1))(y); pi = np.vectorize(lambda t: lab_pos.get(t, -1))(p)
    w, m = np.empty(len(idx)), np.empty(len(idx))
    for b, ix in enumerate(idx):
        yy, pp = yi[ix], pi[ix]
        tp = np.bincount(yy[yy == pp][yy[yy == pp] >= 0], minlength=K)
        sup = np.bincount(yy[yy >= 0], minlength=K); pc = np.bincount(pp[pp >= 0], minlength=K)
        f1 = np.where(sup + pc > 0, 2 * tp / np.maximum(sup + pc, 1), 0.0)
        w[b] = (f1 * sup).sum() / sup.sum(); m[b] = f1.mean()
    return w, m


def arm_stats(arm, labs):
    point, boot = [], []
    for y, p in arm:
        point.append((f1_score(y, p, labels=labs, average="weighted"), f1_score(y, p, labels=labs, average="macro")))
        idx = rng.integers(0, len(y), size=(B, len(y)))
        boot.append(np.stack(fast_f1(y, p, labs, idx), 1))  # B x 2
    return np.array(point), np.stack(boot, 1)  # seeds x 2, B x seeds x 2


ctl_v, itv_v = sys.argv[1], sys.argv[2]
ctl, itv = load(ctl_v), load(itv_v)
labs = sorted(set(np.concatenate([y for y, _ in ctl])))
pc, bc = arm_stats(ctl, labs)
pi, bi = arm_stats(itv, labs)
sidx = rng.integers(0, len(SEEDS), size=(B, len(SEEDS)))
res = {}
for j, k in enumerate(("weighted_f1", "macro_f1")):
    dd = np.take_along_axis(bi[:, :, j] - bc[:, :, j], sidx, 1).mean(1) * 100
    diff_seed = pi[:, j] - pc[:, j]
    res[k] = dict(control=round(pc[:, j].mean() * 100, 2), control_sd=round(pc[:, j].std(ddof=1) * 100, 2),
                  intervention=round(pi[:, j].mean() * 100, 2), intervention_sd=round(pi[:, j].std(ddof=1) * 100, 2),
                  diff=round(diff_seed.mean() * 100, 2),
                  ci95=[round(float(np.percentile(dd, 2.5)), 2), round(float(np.percentile(dd, 97.5)), 2)],
                  seeds_same_sign=int(np.sum(np.sign(diff_seed) == np.sign(diff_seed.mean()))))
res["test_rows"] = [int(len(ctl[0][0])), int(len(itv[0][0]))]
print(json.dumps(res))
os.makedirs("results/dgm", exist_ok=True)
json.dump(res, open(f"results/dgm/{itv_v}_vs_{ctl_v}.json", "w"), indent=1)
