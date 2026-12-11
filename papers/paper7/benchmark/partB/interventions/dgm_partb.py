"""Part B driver for Release DGM (Dlamini & Fahim 2021): headline = RandomForest after cGAN balancing,
weighted F1 over the 9 attack categories of the test file (Normal removed, as released).

Reproduces train.py + the DGM branch of utils.compare_classifiers with the release's own modules, for one seed:
  preprocessing exactly as released (get_data, row-wise unit norm, RobustScaler(0.1, 99.9) fitted on training data,
  fixed correlated-feature drop, constant-feature drop at 0.99 found on training data), filter Normal,
  train the cGAN (released params), RandomUnderSampler Generic/Exploits -> 20,000 (random_state=42),
  add the released number of generated samples, fit RandomForestClassifier() (released defaults), score test.
The seed sets numpy (which the release's RF, sampling and GAN noise draw from) and TensorFlow (GAN weights).

Variants: asis | dedup (intervention 1, after the last column drop; test records seen in training removed) |
          dropttl (intervention 2: sttl, dttl, ct_state_ttl dropped right after loading) | all (2 then 1) |
          tree (intervention 5: tuned RF/ExtraTrees/XGBoost on the same preprocessed attack-only features, no GAN,
                chosen on a stratified 20% validation slice of the training attacks).
Usage: dgm_partb.py <release_UNSW-NB15_dir> <variant> <seed> <out_dir>
"""
import os, sys, json, time
rel, variant, seed, out = os.path.abspath(sys.argv[1]), sys.argv[2], int(sys.argv[3]), os.path.abspath(sys.argv[4])
os.makedirs(os.path.join(out, "trained_generators"), exist_ok=True)
sys.path.insert(0, os.path.abspath(rel))
os.chdir(out)  # cgan writes ./logs and ./trained_generators

import numpy as np, pandas as pd, tensorflow as tf
from utils import preprocessing, utils
from models import cgan
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from imblearn.under_sampling import RandomUnderSampler

preprocessing.data_folder = os.path.join(os.path.abspath(rel), "..", "Data", "UNSW-NB15")
np.random.seed(seed); tf.random.set_seed(seed)
TTL = ["sttl", "dttl", "ct_state_ttl"]
t0 = time.time()

train, test, label_mapping = preprocessing.get_data()
if variant in ("dropttl", "all", "tree_all"):
    train = train.drop(columns=TTL); test = test.drop(columns=TTL)
data_cols = list(train.drop(["label", "attack_cat"], axis=1).columns)
train = utils.normalize_data(train, data_cols)
test = utils.normalize_data(test, data_cols)
train, test = preprocessing.preprocess(train, test, data_cols, "Robust", True)
x_train, y_train = train.drop(["label", "attack_cat"], axis=1), train.attack_cat.values
x_test, y_test = test.drop(["label", "attack_cat"], axis=1), test.attack_cat.values
data_cols = list(x_train.columns)
to_drop = preprocessing.get_contant_featues(x_train, data_cols, threshold=0.99)
x_train.drop(to_drop, axis=1, inplace=True); x_test.drop(to_drop, axis=1, inplace=True)
data_cols = list(x_train.columns)
info = dict(variant=variant, seed=seed, n_features=len(data_cols), dropped_constant=to_drop,
            rows_before=[len(x_train), len(x_test)])

if variant in ("dedup", "all", "tree_all"):  # after the last column drop; identity = features + attack category
    a = x_train.assign(_y=y_train).drop_duplicates()
    b = x_test.assign(_y=y_test).drop_duplicates()
    keys = pd.MultiIndex.from_frame(a.round(12))
    b = b[~pd.MultiIndex.from_frame(b.round(12)).isin(keys)]
    x_train, y_train = a.drop(columns="_y"), a["_y"].values
    x_test, y_test = b.drop(columns="_y"), b["_y"].values
elif variant in ("dedup_test", "dedup_train"):  # added 2026-12-10 (referee M2): the two halves of intervention 1
    a = x_train.assign(_y=y_train).drop_duplicates()
    if variant == "dedup_train":
        x_train, y_train = a.drop(columns="_y"), a["_y"].values
    else:
        b = x_test.assign(_y=y_test).drop_duplicates()
        b = b[~pd.MultiIndex.from_frame(b.round(12)).isin(pd.MultiIndex.from_frame(a.round(12)))]
        x_test, y_test = b.drop(columns="_y"), b["_y"].values
info["rows_after"] = [len(x_train), len(x_test)]

att = np.where(y_train != label_mapping["Normal"])[0]
for_test = np.where(y_test != label_mapping["Normal"])[0]
del label_mapping["Normal"]
x, y = x_train[data_cols].values[att], y_train[att]
xt, yt = x_test[data_cols].values[for_test], y_test[for_test]
labels_order = list(label_mapping.values())
info["attack_rows"] = [len(x), len(xt)]

if variant in ("tree", "tree_all"):  # tree_all (added 2026-12-10) = tree on the 'all' data (TTL drop + dedup)
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import ExtraTreesClassifier
    from xgboost import XGBClassifier
    xf, xv, yf, yv = train_test_split(x, y, test_size=0.2, stratify=y, random_state=seed)
    enc = {c: i for i, c in enumerate(sorted(set(y)))}; dec = np.array(sorted(enc, key=enc.get))
    cands = []
    for d in (None, 20, 30):
        for n in (200, 500):
            cands.append(("rf", dict(n_estimators=n, max_depth=d), lambda p: RandomForestClassifier(n_jobs=-1, random_state=seed, **p)))
            cands.append(("et", dict(n_estimators=n, max_depth=d), lambda p: ExtraTreesClassifier(n_jobs=-1, random_state=seed, **p)))
    for d in (6, 10):
        for lr in (0.05, 0.1):
            cands.append(("xgb", dict(max_depth=d, n_estimators=500, learning_rate=lr), lambda p: XGBClassifier(
                tree_method="hist", device="cuda", subsample=0.8, colsample_bytree=0.8, random_state=seed, **p)))
    best = None
    for name, p, mk in cands:
        m = mk(p); xgb = name == "xgb"
        m.fit(xf, np.vectorize(enc.get)(yf) if xgb else yf)
        pv = m.predict(xv); pv = dec[pv] if xgb else pv
        v = f1_score(yv, pv, labels=labels_order, average="macro")
        if best is None or v > best[0]: best = (v, name, p, m)
    pred = best[3].predict(xt); pred = dec[pred] if best[1] == "xgb" else pred
    info.update(selected=best[1], params={k: v for k, v in best[2].items()}, val_macro_f1=best[0])
else:
    model = cgan.CGAN([32, 4, 2000, 128, 1, 1, 'relu', 'sgd', 0.0005, 27], x, y.reshape(-1, 1))
    model.train()
    a = {'Analysis': 6000, 'Backdoor': 6000, 'DoS': 3000, 'Exploits': 0, 'Fuzzers': 2000,
         'Generic': 0, 'Reconnaissance': 5000, 'Shellcode': 2000, 'Worms': 300}
    temp = np.array(list(a.values())); p = temp / temp.sum()
    # Deviation (logged): after dedup Generic has fewer than 20,000 rows, so the cap is min(20000, n).
    _cap = {c: min(20000, int((y == label_mapping[c]).sum())) for c in ("Generic", "Exploits")}
    rus = RandomUnderSampler(sampling_strategy={label_mapping[c]: _cap[c] for c in _cap},
                             random_state=42)
    xo, yo = rus.fit_resample(x, y)
    labs = np.random.choice(labels_order, (temp.sum(), 1), p=p, replace=True)
    noise = np.random.normal(0, 1, (len(labs), model.rand_noise_dim))
    gen = utils.normalize_data(model.generator.predict([noise, labs], verbose=0)[:, :-1], None)
    rf = RandomForestClassifier()  # released defaults (n_jobs=-1 only changes speed)
    rf.set_params(n_jobs=-1)
    rf.fit(np.vstack([xo, gen]), np.append(yo, labs))
    pred = rf.predict(xt)

np.save(os.path.join(out, "pred.npy"), pred); np.save(os.path.join(out, "ytest.npy"), yt)
info.update(weighted_f1=f1_score(yt, pred, labels=labels_order, average="weighted"),
            macro_f1=f1_score(yt, pred, labels=labels_order, average="macro"),
            accuracy=float((yt == pred).mean()), minutes=round((time.time() - t0) / 60, 1))
json.dump(info, open(os.path.join(out, "result.json"), "w"), indent=1, default=str)
print(json.dumps({k: info[k] for k in ("variant", "seed", "rows_after", "attack_rows", "weighted_f1", "macro_f1", "minutes")}, default=str))
