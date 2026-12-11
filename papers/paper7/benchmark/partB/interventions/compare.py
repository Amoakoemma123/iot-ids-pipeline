"""Seed-paired bootstrap of an intervention vs its control (Part B).

Each arm = list of per-seed confusion matrices [tn, fp, fn, tp] (from parse_online.py / tree_baseline.py summaries),
same seeds in the same order. One bootstrap replicate: for every seed, redraw the test records of each arm from its
confusion matrix (multinomial, n = that arm's test size), compute the metric per arm, take the per-seed difference,
average over seeds. Seeds are themselves resampled with replacement (same draw for both arms, so pairs stay
paired): a two-level bootstrap, seeds then records. 10,000 replicates -> 95% percentile CI of the mean difference (intervention - control).
Deviation from PROTOCOL (record-paired bootstrap): the releases do not save per-record predictions, and intervention 1
changes the test set, so records cannot be paired; seeds are.

Usage: compare.py <control_summary.json> <intervention_summary.json>
"""
import json, sys
import numpy as np

rng = np.random.default_rng(20261209)
B = 10000


def metrics(c):  # c: (..., 4) counts tn fp fn tp
    tn, fp, fn, tp = np.moveaxis(c.astype(float), -1, 0)
    n = tn + fp + fn + tp
    f1a = 2 * tp / np.maximum(2 * tp + fp + fn, 1); f1n = 2 * tn / np.maximum(2 * tn + fn + fp, 1)
    return dict(acc=(tn + tp) / n, f1=f1a, macro_f1=(f1a + f1n) / 2, fpr=fp / np.maximum(tn + fp, 1))


def load(p):
    s = json.load(open(p))
    return np.array([r["cm"] for r in s["per_seed"]])


def boot(cms):
    out = []
    for cm in cms:
        n = cm.sum()
        out.append(rng.multinomial(n, cm / n, size=B))
    return np.stack(out, 1)  # B x seeds x 4


ctl, itv = load(sys.argv[1]), load(sys.argv[2])
assert len(ctl) == len(itv), "seed counts differ"
bc, bi = boot(ctl), boot(itv)
mc, mi = metrics(bc), metrics(bi)
point_c, point_i = metrics(ctl), metrics(itv)
res = {}
idx = rng.integers(0, len(ctl), size=(B, len(ctl)))  # seed resampling, shared by both arms
for k in ("acc", "f1", "macro_f1", "fpr"):
    d = np.take_along_axis(mi[k] - mc[k], idx, 1).mean(1) * 100
    res[k] = dict(control=round(point_c[k].mean() * 100, 2), intervention=round(point_i[k].mean() * 100, 2),
                  diff=round((point_i[k] - point_c[k]).mean() * 100, 2),
                  ci95=[round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2)],
                  seeds_same_sign=int(np.sum(np.sign(point_i[k] - point_c[k]) == np.sign((point_i[k] - point_c[k]).mean()))))
print(json.dumps(res))
