"""Part B analysis: collect every as-released / intervention / tree result into results/partB.json for compute_values.py.

Releases: A = did not reproduce (anonymous, no interventions); B = DGM (Dlamini and Fahim 2021; multiclass over the
nine attack categories); C = AOC-IDS (Zhang et al. 2024; binary, online); D = SSF (Zhang et al. 2025; binary, online,
transductive stream over the test records; same group, code base and preprocessed data copy as C).

Intervals (revised 2026-12-10 after the internal referee review, m16): the paper reports t intervals over the five
per-seed differences: paired by seed for interventions (same seeds in both arms), Welch for tree rows (tree seeds are
not the release's seeds). The seed+record bootstrap (interventions/compare.py, compare_dgm.py) is kept as 'boot'.
Run from partB/:  python analysis_partB.py
"""
import json, subprocess, sys, os
import numpy as np
from scipy import stats

PY = sys.executable
R = {}
METRICS = ("acc", "f1", "macro_f1", "fpr")


def run(args):
    out = subprocess.run([PY] + args, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    return json.loads(out)


def per_seed(p):
    d = json.load(open(p))
    ps = d["per_seed"] if isinstance(d["per_seed"], list) else [d["per_seed"]]
    return {k: [100 * r[k] for r in ps] for k in METRICS}


def tint(ctl, itv, paired):
    c, i = np.asarray(ctl, float), np.asarray(itv, float)
    if paired:
        d = i - c; n = len(d); se = d.std(ddof=1) / np.sqrt(n); df = n - 1; diff = d.mean()
        same = int(np.sum(np.sign(d) == np.sign(diff)))
    else:
        vc, vi = c.var(ddof=1) / len(c), i.var(ddof=1) / len(i); se = np.sqrt(vc + vi)
        df = (vc + vi) ** 2 / (vc ** 2 / (len(c) - 1) + vi ** 2 / (len(i) - 1)); diff = i.mean() - c.mean(); same = None
    h = stats.t.ppf(0.975, df) * se
    return dict(control=round(float(c.mean()), 2), intervention=round(float(i.mean()), 2), diff=round(float(diff), 2),
                ci95=[round(float(diff - h), 2), round(float(diff + h), 2)], seeds_same_sign=same, paired=paired)


def summ(p):
    d = json.load(open(p))
    s = per_seed(p)
    return dict(n=len(s["acc"]), **{k: [round(float(np.mean(v)), 2), round(float(np.std(v, ddof=1)), 2)] for k, v in s.items()},
                acc_seeds=[round(x, 2) for x in s["acc"]])


def cmp_bin(ctl_p, itv_p, paired):
    a, b = per_seed(ctl_p), per_seed(itv_p)
    return {k: tint(a[k], b[k], paired) for k in METRICS}


def tree_as_online(src, dst):
    d = json.load(open(src))
    ps = d["per_seed"] if isinstance(d["per_seed"], list) else [d["per_seed"]]
    json.dump({"n": len(ps), "per_seed": ps}, open(dst, "w"))
    return dst


os.makedirs("results/compare", exist_ok=True)
TREES = {}
for name in ("aoc_asis", "aoc_all", "aoc_asis_lab20", "aoc_all_lab20"):
    p = f"results/tree/{name}_summary.json"
    TREES[name] = tree_as_online(p, f"results/compare/tree_{name}_cm.json") if os.path.exists(p) else None

# majority-class (constant benign) accuracy on each test file of C/D
yt = {"asis": "results/tree/aoc_asis_ytest.npy", "all": "results/tree/aoc_all_ytest.npy"}
R["majority_benign_acc"] = {k: round(100 * float((np.load(v) == 0).mean()), 2) for k, v in yt.items() if os.path.exists(v)}
vj = json.load(open("variants/aoc/variants.json"))
R["test_attack_share"] = {"asis": 55.06, "dedup": round(100 * 18997 / 52829, 2)}   # counts in ASIS_LOG data check
import pandas as pd
_tr, _te = pd.read_csv("dl/aoc/UNSWTrain.csv"), pd.read_csv("dl/aoc/UNSWTest.csv")
_cols = [c for c in _tr.columns if c != "id"]
_in = pd.MultiIndex.from_frame(_te[_cols].astype(str)).isin(pd.MultiIndex.from_frame(_tr[_cols].astype(str)))
R["test_copies_of_train"] = dict(n=int(_in.sum()), pct=round(100 * float(_in.mean()), 1),
                                 attack_share_after=round(100 * float(_te.loc[~_in, "label"].mean()), 1))
R["test_attack_share"]["asis"] = round(100 * float(_te["label"].mean()), 2)
R["test_rows"] = {"asis": vj["dedup"]["before"][1], "after_within": vj["dedup"]["after_within"][1], "dedup": vj["dedup"]["after_overlap"][1]}

for rel, asis, base in (("C", "runs/releaseC_asis/run.log.summary.json", "runs/aoc_cpu"),
                        ("D", "runs/releaseD_asis/run.log.summary.json", "runs/ssf_cpu")):
    R[rel] = {"asis": summ(asis), "itv": {}}
    for v in ("dedup", "dedup_test", "dedup_train", "dropttl", "prep", "all"):
        p = f"{base}/{v}/run.log.summary.json"
        if not os.path.exists(p):
            R[rel]["itv"][v] = None
            continue
        R[rel]["itv"][v] = dict(summary=summ(p), vs_asis=cmp_bin(asis, p, True),
                                boot=run(["interventions/compare.py", asis, p]))
    p_all = f"{base}/all/run.log.summary.json"
    for tname, ctl in (("tree_asis", asis), ("tree_all", p_all), ("tree_asis_lab20", asis), ("tree_all_lab20", p_all)):
        src = TREES[{"tree_asis": "aoc_asis", "tree_all": "aoc_all", "tree_asis_lab20": "aoc_asis_lab20", "tree_all_lab20": "aoc_all_lab20"}[tname]]
        if src is None or not os.path.exists(ctl):
            R[rel][tname] = None
            continue
        R[rel][tname] = dict(summary=summ(src), tree_minus_release=cmp_bin(ctl, src, False),
                             boot=run(["interventions/compare.py", ctl, src]))


# Release B (multiclass): per-seed weighted / macro F1 from result.json
def b_seeds(v):
    out = {"weighted_f1": [], "macro_f1": []}
    for s in range(5):
        p = f"runs/dgm/{v}/s{s}/result.json"
        if not os.path.exists(p):
            return None
        r = json.load(open(p))
        out["weighted_f1"].append(100 * r["weighted_f1"]); out["macro_f1"].append(100 * r["macro_f1"])
    return out


bs = {v: b_seeds(v) for v in ("asis", "dedup", "dedup_test", "dedup_train", "dropttl", "all", "tree", "tree_all")}
R["B"] = {"asis": {k: dict(mean=round(float(np.mean(x)), 2), sd=round(float(np.std(x, ddof=1)), 2)) for k, x in bs["asis"].items()},
          "itv": {}}
for v in ("dedup", "dedup_test", "dedup_train", "dropttl", "all", "tree"):
    if bs[v] is None:
        R["B"]["itv"][v] = None
        continue
    paired = v != "tree"
    R["B"]["itv"][v] = {k: tint(bs["asis"][k], bs[v][k], paired) for k in ("weighted_f1", "macro_f1")}
    R["B"]["itv"][v]["boot"] = run(["interventions/compare_dgm.py", "asis", v])
R["B"]["tree_all"] = ({k: tint(bs["all"][k], bs["tree_all"][k], False) for k in ("weighted_f1", "macro_f1")}
                     if bs["tree_all"] and bs["all"] else None)
R["B"]["authors_file"] = json.load(open("runs/releaseB_asis/UNSW-NB15/results/performance_DGM_5validations.txt.compare.json"))
ya, yd = np.load("runs/dgm/asis/s0/ytest.npy", allow_pickle=True).astype(int), np.load("runs/dgm/dedup/s0/ytest.npy", allow_pickle=True).astype(int)
GEN = 5   # LabelEncoder order of attack_cat: Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic(5), Normal, ...
R["B"]["test_rows"] = [int(len(ya)), int(len(yd))]
R["B"]["generic_rows"] = [int((ya == GEN).sum()), int((yd == GEN).sum())]
R["B"]["generic_share_of_removed"] = round(100 * ((ya == GEN).sum() - (yd == GEN).sum()) / (len(ya) - len(yd)), 1)

R["headline"] = {"A": dict(paper_acc=98.0, paper_far=1.8, rerun_acc=82.0, rerun_far=40.3, rerun_attack_recall=99.6),
                 "B": dict(paper_wf1=75.0, paper_wf1_sd=0.3, source="release's committed results file"),
                 "C": dict(paper_acc=89.19, paper_f1=90.14),
                 "D": dict(paper_acc=90.27, paper_f1=91.40)}
json.dump(R, open("results/partB.json", "w"), indent=1)
print("written results/partB.json; missing:",
      [f"{r}:{v}" for r in "CD" for v, x in R[r]["itv"].items() if x is None] + [f"B:{v}" for v, x in R["B"]["itv"].items() if x is None]
      + [f"{r}:{t}" for r in "CD" for t in ("tree_all", "tree_asis_lab20", "tree_all_lab20") if R[r][t] is None])
