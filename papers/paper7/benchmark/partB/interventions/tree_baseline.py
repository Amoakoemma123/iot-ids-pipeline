"""Part B intervention 5: tuned tree ensemble on the same features and split as a release.

Binary task (label column), features = every other column except those in --drop. For each of 5 seeds:
  - stratified 80/20 split of the TRAINING file into fit / validation (seed-dependent);
  - grid over XGBoost hyperparameters, choose by validation macro-F1 (test file never used for selection);
  - refit the chosen setting on the fit part, score the test file once.
Preprocessing: none needed for trees (one-hot columns used as given).
Reports accuracy, attack F1, macro-F1, benign FPR, mean and SD over seeds, plus per-seed predictions saved as .npy
for the paired bootstrap.

Usage: tree_baseline.py <train.csv> <test.csv> <out_prefix> [--drop c1,c2] [--label label] [--device cuda]
"""
import argparse, itertools, json, statistics as st
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, confusion_matrix
from xgboost import XGBClassifier

ap = argparse.ArgumentParser()
ap.add_argument("train"); ap.add_argument("test"); ap.add_argument("out")
ap.add_argument("--drop", default="id,attack_cat"); ap.add_argument("--label", default="label")
ap.add_argument("--device", default="cuda"); ap.add_argument("--seeds", default="0,1,2,3,4")
ap.add_argument("--label-frac", type=float, default=1.0)  # added 2026-12-10 (referee M1): 0.2 = the labelled share C and D train on
a = ap.parse_args()

tr, te = pd.read_csv(a.train), pd.read_csv(a.test)
drop = [c for c in a.drop.split(",") if c in tr.columns] + [a.label]
cat = [c for c in tr.columns if c not in drop and tr[c].dtype == object]
if cat:  # raw official files: ordinal-encode categoricals with training categories only
    for c in cat:
        cats = {v: i for i, v in enumerate(sorted(tr[c].astype(str).unique()))}
        tr[c] = tr[c].astype(str).map(cats).astype(float)
        te[c] = te[c].astype(str).map(cats).fillna(-1).astype(float)
X, y = tr.drop(columns=drop).to_numpy(np.float32), tr[a.label].to_numpy(int)
Xt, yt = te.drop(columns=drop).to_numpy(np.float32), te[a.label].to_numpy(int)
GRID = dict(max_depth=[4, 6, 8, 10], n_estimators=[200, 500], learning_rate=[0.05, 0.1])


def score(ytrue, p):
    tn, fp, fn, tp = confusion_matrix(ytrue, p, labels=[0, 1]).ravel()
    return dict(acc=(tn + tp) / len(ytrue), f1=f1_score(ytrue, p), macro_f1=f1_score(ytrue, p, average="macro"),
                fpr=fp / (tn + fp), cm=[int(tn), int(fp), int(fn), int(tp)])


res = []
for s in map(int, a.seeds.split(",")):
    Xs, ys = X, y
    if a.label_frac < 1:  # same labelled budget as the online releases: a stratified share of the training file
        Xs, _, ys, _ = train_test_split(X, y, train_size=a.label_frac, stratify=y, random_state=1000 + s)
    Xf, Xv, yf, yv = train_test_split(Xs, ys, test_size=0.2, stratify=ys, random_state=s)
    best = None
    for md, ne, lr in itertools.product(*GRID.values()):
        m = XGBClassifier(max_depth=md, n_estimators=ne, learning_rate=lr, subsample=0.8, colsample_bytree=0.8,
                          tree_method="hist", device=a.device, random_state=s, n_jobs=4)
        m.fit(Xf, yf)
        v = f1_score(yv, m.predict(Xv), average="macro")
        if best is None or v > best[0]:
            best = (v, dict(max_depth=md, n_estimators=ne, learning_rate=lr), m)
    p = best[2].predict(Xt)
    np.save(f"{a.out}_seed{s}_pred.npy", p.astype(np.int8))
    r = score(yt, p); r.update(seed=s, val_macro_f1=best[0], params=best[1]); res.append(r)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
np.save(f"{a.out}_ytest.npy", yt.astype(np.int8))
out = {"n_features": X.shape[1], "rows": [len(X), len(Xt)], "label_frac": a.label_frac, "per_seed": res}
for k in ("acc", "f1", "macro_f1", "fpr"):
    v = [r[k] for r in res]; out[k] = [round(st.mean(v) * 100, 2), round(st.stdev(v) * 100, 2)]
json.dump(out, open(a.out + "_summary.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("n_features", "rows", "acc", "f1", "macro_f1", "fpr")}))
