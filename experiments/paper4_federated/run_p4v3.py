"""
run_p4v3.py — Paper 4 v3 (rework after the IEEE IoT-J reviews, 2026-12-13).
Plan and pre-declared primary family: Revision_v2/Paper4/REWORK_V3_PLAN.md.

What is new relative to run_fl_v2.py / run_p4final.py
  * Federated preprocessing fitted per repetition on that repetition's clients: mutual information computed by every
    client on its own training records, averaged by the server (weights n_k), features with averaged MI > 0.05 kept
    (the v2 stage-1 rule; no centralised RFECV); min-max from the clients' minima/maxima (exact). The centralised
    reference fits the same rule on the pooled training data; every local-only model fits it on its own data.
  * Vector-disjoint evaluation: validation/test records whose model-input vector (pooled-rule space) equals any training
    vector, whatever its label, are removed once per dataset variant; every method is scored on the same records.
  * Blocked per-site splits (TON-IoT by destination host, N-BaIoT by device; file/capture order) with configurable gap,
    random splits as control; N-BaIoT variant that keeps the BASHLITE floods with a vector-grouped split.
  * Partitions: Dirichlet, host (TON-IoT), source (TON-IoT, campaign-preserving), device (N-BaIoT), and label-matched
    controls of host/device (same client sizes and class counts, records drawn at random from the class pools).
  * Algorithms: FedAvg, FedProx, FedAdam, SCAFFOLD, FedLC, FedBN (BatchNorm layers kept local), Ditto (personal models
    with a proximal term to the global model), FedAvg + local fine-tuning; partial participation and client dropout.
  * Models: compact 1D-CNN (GroupNorm), parameter-matched MLP (LayerNorm), CNN on a random fixed feature permutation;
    trees (XGBoost with validation early stopping, random forest) centrally and per site.
  * Metrics: macro-F1, per-class recall, macro PR-AUC (one-vs-rest), benign FPR / attack detection, own-traffic scores.
  * DP-SGD diagnostics: fraction of clipped per-example gradients, gradient-norm histogram, noise-to-signal ratio.

Usage (from the Papers pipeline root, ids_env python):
  python -m experiments.paper4_federated.run_p4v3 --dataset TON_IoT --variant blocked --group tune --seeds 100,101
  python -m experiments.paper4_federated.run_p4v3 --dataset TON_IoT --variant blocked --group main --seeds 0-9
Results: experiments/paper4_federated/results_v3/<dataset>/<variant>/<experiment>/seed<r>.json (skipped when present).
"""
import argparse, contextlib, gc, hashlib, io, json, os, sys, time, warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
if '--cpu' in sys.argv:
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
if '--det' in sys.argv:
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
import tensorflow as tf
if '--cpu' in sys.argv:
    tf.config.threading.set_intra_op_parallelism_threads(int(os.environ.get('P4_THREADS', '4')))
    tf.config.threading.set_inter_op_parallelism_threads(1)
for _g in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(_g, True)
if '--det' in sys.argv:
    tf.config.experimental.enable_op_determinism()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sklearn.feature_selection import mutual_info_classif                    # noqa: E402
from sklearn.metrics import average_precision_score, f1_score, recall_score  # noqa: E402
from experiments.paper4_federated import run_fl_v2 as rf                   # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results_v3'
CACHE = OUT / '_data'
ROUNDS, LOCAL_EPOCHS, BATCH = 50, 2, 256
MI_THRESHOLD, MI_SAMPLE = 0.05, 10000
MIN_INPUTS = 4                                    # two MaxPooling1D(2) layers in the CNN
FRACS = (0.65, 0.05, 0.125, 0.05, 0.125)          # train, gap, val, gap, test per (site unit, class)
TUNE_SEEDS = (100, 101)
FT_EPOCHS = [1, 2, 5]
DELTA, CLIP = 1e-5, 1.0
SITE_PART = {'TON_IoT': 'host', 'N_BaIoT': 'device', 'Edge_IIoT': None, 'UNSW_NB15': None}


# ══ data ═════════════════════════════════════════════════════════════════════

def group_split(unit, y, order, mode, rng, gap=FRACS[1]):
    """Cut every (unit, class) group into train / gap / val / gap / test blocks: 'blocked' in `order` (file/capture
    order), 'random' after a permutation. Validation and test are 12.5% each; the gaps take `gap` each; training the rest.
    Groups too small for a block keep it in training."""
    key = unit.astype(np.int64) * 1000 + y
    tr, va, te = [], [], []
    for k in np.unique(key):
        ix = np.where(key == k)[0]
        ix = ix[np.argsort(order[ix], kind='stable')] if mode == 'blocked' else rng.permutation(ix)
        n = len(ix)
        nva, nte, ng = int(FRACS[2] * n), int(FRACS[4] * n), int(gap * n)
        ntr = n - nva - nte - 2 * ng
        tr.append(ix[:ntr]); va.append(ix[ntr + ng:ntr + ng + nva]); te.append(ix[n - nte:])
    return [np.sort(np.concatenate(a)) for a in (tr, va, te)]


def vector_group_split(X, y, unit, rng):
    """Vector-grouped random split (70/15/15 of the distinct vectors per (unit, class)): all records sharing a feature
    vector go to the same split. Vectors seen with more than one label are dropped."""
    import pandas as pd
    h = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).values
    df = pd.DataFrame(dict(h=h, y=y, u=unit))
    nlab = df.groupby('h')['y'].nunique()
    bad = set(nlab[nlab > 1].index)
    keep = ~df['h'].isin(bad).values
    assign = {}
    for (u, c), g in df[keep].groupby(['u', 'y']):
        vs = rng.permutation(g['h'].unique())
        n = len(vs); nte = int(0.15 * n); nva = int(0.15 * n)
        for v in vs[:nte]:
            assign.setdefault(v, 2)
        for v in vs[nte:nte + nva]:
            assign.setdefault(v, 1)
        for v in vs[nte + nva:]:
            assign.setdefault(v, 0)
    s = np.array([assign.get(v, -1) if k else -1 for v, k in zip(h, keep)])
    return [np.where(s == j)[0] for j in (0, 1, 2)], int(len(bad)), int((~keep).sum())


def _load_ton(ports):
    from src.data.loader import load_dataset
    from experiments.baseline.config import DATASETS
    csv, label = DATASETS['TON_IoT']
    with contextlib.redirect_stdout(io.StringIO()):
        raw = load_dataset(csv, label_col=label, seed=42, return_meta=True, meta_row=True)
    S = ('train', 'val', 'test')
    X = np.concatenate([raw[f'X_{s}'] for s in S]).astype(np.float32)
    feats = list(raw['feature_names'])
    if not ports:          # same records, port columns removed (the vector guard then works in the port-free space)
        keep = [i for i, f in enumerate(feats) if f not in ('src_port', 'dst_port')]
        X, raw['feature_names'] = X[:, keep], [feats[i] for i in keep]
    y = np.concatenate([raw[f'y_{s}'] for s in S]).astype(np.int32)
    meta = {k: np.concatenate([raw[f'meta_{s}'][k].astype(str).values if k != 'row' else raw[f'meta_{s}'][k].values
                               for s in S]) for k in ('dst_ip', 'src_ip', 'row')}
    return X, y, meta, list(raw['feature_names']), list(raw['class_names'])


def _nbaiot_pool():
    """The prepare_nbaiot.py sample (same file order and random draws), before any deduplication, with each record's
    row in its device-class file. Cached as results_v3/_data/nbaiot_pool.npz."""
    p = CACHE / 'nbaiot_pool.npz'
    if p.exists():
        z = np.load(p, allow_pickle=True)
        return z['X'], z['lab'], z['dev'], z['row'], list(z['feats'])
    import pandas as pd
    from experiments.paper4_federated import prepare_nbaiot as pn
    rng = np.random.default_rng(pn.SEED)
    parts, counts = [], {}
    for dev, cls, f in pn.files():
        df = pd.read_csv(f, dtype=np.float64)
        keep = rng.random(len(df)) < pn.SAMPLE_FRAC
        s = df[keep].astype(np.float32)
        s['label'], s['device'], s['row'] = cls, dev, np.where(keep)[0]
        parts.append(s); counts[f'{dev}/{cls}'] = int(len(df))
        del df
    df = pd.concat(parts, ignore_index=True)
    feats = [c for c in df.columns if c not in ('label', 'device', 'row')]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(p, X=df[feats].values.astype(np.float32), lab=df['label'].values.astype(str),
             dev=df['device'].values.astype(str), row=df['row'].values, feats=np.array(feats))
    (CACHE / 'nbaiot_file_rows.json').write_text(json.dumps(counts, indent=1))
    return _nbaiot_pool()


def _load_nbaiot(variant, gap):
    """variant 'blocked'/'random': as prepare_nbaiot.py (exact duplicates on features+label+device removed, conflicting
    vectors dropped, classes with < 100 distinct records - the two BASHLITE floods - dropped), then a per-device/class
    split. variant 'vgroup': no deduplication and no class dropped; vector-grouped split."""
    import pandas as pd
    from experiments.paper4_federated import prepare_nbaiot as pn
    X, lab, dev, row, feats = _nbaiot_pool()
    devices = sorted(set(dev.tolist()))
    info = {}
    if variant == 'vgroup':
        classes = ['normal'] + sorted(c for c in set(lab.tolist()) if c != 'normal')
        y = np.array([classes.index(c) for c in lab], np.int32)
        d = np.array([devices.index(v) for v in dev], np.int32)
        (tr, va, te), nbad, nrec = vector_group_split(X, y, d, np.random.default_rng(7))
        info.update(conflicting_vectors=nbad, conflicting_records=nrec)
        return X, y, d, row, tr, va, te, feats, classes, devices, info
    df = pd.DataFrame(X, columns=feats); df['label'], df['device'], df['row'] = lab, dev, row
    n0 = len(df)
    df = df.drop_duplicates(subset=feats + ['label', 'device'])
    conflict = df.duplicated(subset=feats, keep=False) & (df.groupby(feats, sort=False)['label'].transform('nunique') > 1)
    df = df[~conflict].reset_index(drop=True)
    nd = df.groupby('label').size()
    dropped = sorted(nd[nd < pn.MIN_DISTINCT].index)
    info.update(n_sampled=int(n0), dropped_classes={c: int(nd[c]) for c in dropped})
    df = df[~df['label'].isin(dropped)].reset_index(drop=True)
    classes = ['normal'] + sorted(c for c in df['label'].unique() if c != 'normal')
    y = df['label'].map({c: i for i, c in enumerate(classes)}).values.astype(np.int32)
    d = df['device'].map({v: i for i, v in enumerate(devices)}).values.astype(np.int32)
    tr, va, te = group_split(d, y, df['row'].values, variant, np.random.default_rng(7), gap=gap)
    return df[feats].values.astype(np.float32), y, d, df['row'].values, tr, va, te, feats, classes, devices, info


def load_raw(ds, variant):
    """Unscaled records split into train/val/test, with site units. Cached per (dataset, variant)."""
    p = CACHE / f'{ds}__{variant}.npz'
    if p.exists():
        z = np.load(p, allow_pickle=True)
        R = {k: z[k] for k in z.files}
        meta = json.loads(str(R.pop('meta_json')))
        for k in list(R):
            if R[k].dtype == object and R[k].shape == ():
                R[k] = R[k].item()
        R.update(meta)
        return R
    gap = FRACS[1]
    base = variant.split('_')[0]
    if '_g' in variant:                            # e.g. blocked_g0.1
        gap = float(variant.split('_g')[1])
    info = {}
    if ds == 'TON_IoT':
        ports = 'noports' not in variant
        X, y, meta, feats, classes = _load_ton(ports)
        hosts, unit = np.unique(meta['dst_ip'], return_inverse=True)
        srcs, sunit = np.unique(meta['src_ip'], return_inverse=True)
        tr, va, te = group_split(unit, y, meta['row'], base, np.random.default_rng(7), gap=gap)
        units = dict(unit=unit, sunit=sunit)
        site_names, src_names = hosts.tolist(), srcs.tolist()
    elif ds == 'UNSW_NB15':
        from src.data.loader import load_dataset
        from experiments.baseline.config import DATASETS
        csv, label = DATASETS['UNSW_NB15']
        with contextlib.redirect_stdout(io.StringIO()):
            raw = load_dataset(csv, label_col=label, seed=42)
        S = ('train', 'val', 'test')
        X = np.concatenate([raw[f'X_{s}'] for s in S]).astype(np.float32)
        y = np.concatenate([raw[f'y_{s}'] for s in S]).astype(np.int32)
        n = [len(raw[f'y_{s}']) for s in S]
        tr, va, te = np.arange(n[0]), np.arange(n[0], n[0] + n[1]), np.arange(n[0] + n[1], sum(n))
        feats, classes = list(raw['feature_names']), list(raw['class_names'])
        units, site_names, src_names = {}, [], []
    elif ds == 'N_BaIoT':
        X, y, d, row, tr, va, te, feats, classes, devices, info = _load_nbaiot(base, gap)
        units, site_names, src_names = dict(unit=d), devices, []
    elif ds == 'Edge_IIoT':
        X, y, units, tr, va, te, feats, classes, site_names, info = load_edge(base, gap)
        src_names = []
    else:
        raise ValueError(ds)
    R = dict(X=X, y=y, tr=tr, va=va, te=te, **units)
    meta = dict(features=feats, classes=classes, normal=classes.index('normal') if 'normal' in classes else classes.index('Normal') if 'Normal' in classes else 0,
                site_names=site_names, src_names=src_names, info=info, variant=variant, ds=ds)
    R['va0'], R['te0'] = R['va'].copy(), R['te'].copy()          # before the guard (protocol table)
    # vector-disjoint evaluation in the pooled-rule input space
    mask, lo, hi = fit_prep(X[tr], y[tr], [np.arange(len(tr))])
    Z = transform(X, mask, lo, hi)
    keys = _row_keys(Z)
    trk = {}
    for k, c in zip(keys[tr], y[tr]):
        trk.setdefault(k, set()).add(int(c))
    for name in ('va', 'te'):
        ix = R[name]
        hit = np.array([k in trk for k in keys[ix]], bool)
        conflict = np.array([k in trk and (trk[k] != {int(c)}) for k, c in zip(keys[ix], y[ix])], bool)
        info[f'{name}_removed_vector'] = int(hit.sum()); info[f'{name}_removed_conflicting_label'] = int(conflict.sum())
        info[f'{name}_n_before'] = int(len(ix))
        R[name] = ix[~hit]
    info['pooled_rule_features'] = [f for f, m in zip(feats, mask) if m]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(p, meta_json=json.dumps(meta), **R)
    R.update(meta)
    return R


EDGE_ZIP = ROOT / 'dataset5' / 'DNN-EdgeIIoT-dataset.zip'
EDGE_CAP = 15000          # records sampled per scenario file (uniform, seeded), before deduplication
# identifiers, addresses, ports, timestamps and payload/URI fields: the columns Ferrag et al. (2022) drop before learning
EDGE_DROP = ['frame.time', 'ip.src_host', 'ip.dst_host', 'arp.src.proto_ipv4', 'arp.dst.proto_ipv4', 'http.file_data',
             'http.request.full_uri', 'icmp.transmit_timestamp', 'http.request.uri.query', 'tcp.options', 'tcp.payload',
             'tcp.srcport', 'tcp.dstport', 'udp.port', 'mqtt.msg']


def _edge_pool():
    """Uniform seeded sample of <= EDGE_CAP records from each of the 24 scenario CSVs of the original Kaggle release
    (10 normal-device and 14 attack captures), each record keeping its scenario and its row in the file.
    Cached as results_v3/_data/edge_pool.parquet."""
    import pandas as pd, zipfile
    p = CACHE / 'edge_pool.parquet'
    if p.exists():
        return pd.read_parquet(p)
    z = zipfile.ZipFile(EDGE_ZIP)
    rng = np.random.default_rng(42)
    parts, rows = [], {}
    for info in sorted(z.infolist(), key=lambda i: i.filename):
        n = info.filename
        if not n.endswith('.csv') or 'Selected dataset' in n:
            continue
        name = n.split('/')[-1][:-4]
        with z.open(info) as fh:
            total = sum(1 for _ in fh) - 1
        q = min(1.0, EDGE_CAP / total)
        got, off = [], 0
        with z.open(info) as fh:
            for ch in pd.read_csv(fh, dtype=str, chunksize=500_000):
                keep = rng.random(len(ch)) < q
                c = ch[keep].copy(); c['row'] = off + np.where(keep)[0]; off += len(ch)
                got.append(c)
        df = pd.concat(got); df['scenario'] = name
        parts.append(df); rows[name] = total
        print(f'  {name:32s} {total:9d} -> {len(df):6d}', flush=True)
    df = pd.concat(parts, ignore_index=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p)
    (CACHE / 'edge_file_rows.json').write_text(json.dumps(rows, indent=1))
    return df


def load_edge(base, gap):
    """Edge-IIoTset (Ferrag et al. 2022), 15 classes. Cleaning as src.data.loader (numeric coercion, low-cardinality
    categoricals one-hot, high-cardinality dropped, exact duplicates on features+label removed, conflicting vectors
    dropped), then a per-(scenario, class) split in capture order ('blocked') or random. Site unit = scenario file:
    every attack scenario was captured between the same two hosts and every normal device on its own subnet, so no
    device sees both normal and attack traffic (no site partition)."""
    import pandas as pd
    df = _edge_pool()
    df = df.drop(columns=[c for c in EDGE_DROP if c in df.columns] + ['Attack_label'])
    lab, scen, row = df.pop('Attack_type').str.strip(), df.pop('scenario'), df.pop('row').values
    for c in df.columns:
        df[c] = df[c].str.strip()
        num = pd.to_numeric(df[c], errors='coerce')
        if num.notna().mean() > 0.99:
            df[c] = num.fillna(0.0)
    obj = [c for c in df.columns if df[c].dtype == object]
    df[obj] = df[obj].fillna('unknown').apply(lambda s: s.str.lower())
    high = [c for c in obj if df[c].nunique() > 30]
    df = df.drop(columns=high)
    low = [c for c in obj if c not in high]
    df = pd.get_dummies(df, columns=low, drop_first=True, dtype=np.float32)
    feats = list(df.columns)
    X = df.values.astype(np.float32)
    info = dict(n_sampled=int(len(X)), dropped_high_cardinality=high, one_hot=low, cap_per_file=EDGE_CAP)
    import pandas as pd
    key = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).values
    d = pd.DataFrame(dict(k=key, lab=lab.values))
    dup = d.duplicated(subset=['k', 'lab']).values
    nl = d.groupby('k')['lab'].transform('nunique').values
    keep = ~dup & (nl == 1)
    info.update(n_exact_dup=int(dup.sum()), n_conflicting=int((~dup & (nl > 1)).sum()))
    X, lab, scen, row = X[keep], lab.values[keep], scen.values[keep], row[keep]
    nd = pd.Series(lab).value_counts()                # same rule as N-BaIoT: classes with < 100 distinct records dropped
    small = sorted(nd[nd < 100].index)
    info['dropped_classes'] = {c: int(nd[c]) for c in small}
    ok = ~np.isin(lab, small)
    X, lab, scen, row = X[ok], lab[ok], scen[ok], row[ok]
    classes = ['Normal'] + sorted(c for c in set(lab.tolist()) if c != 'Normal')
    y = np.array([classes.index(c) for c in lab], np.int32)
    scenarios = sorted(set(scen.tolist()))
    u = np.array([scenarios.index(s) for s in scen], np.int32)
    tr, va, te = group_split(u, y, row, base, np.random.default_rng(7), gap=gap)
    info['class_counts'] = dict(zip(classes, np.bincount(y, minlength=len(classes)).tolist()))
    return X, y, dict(unit=u), tr, va, te, feats, classes, scenarios, info


def _row_keys(Z):
    Zc = np.ascontiguousarray(Z.astype(np.float32))
    return np.array([hashlib.blake2b(r.tobytes(), digest_size=12).digest() for r in Zc])


# ══ federated preprocessing ══════════════════════════════════════════════════

def fit_prep(Xtr, ytr, clients, select=True, seed=0):
    key = hashlib.blake2b(b''.join(np.asarray(c, np.int64).tobytes() + b'|' for c in clients) +
                          f'{Xtr.shape}{select}{seed}{MI_SAMPLE}{float(Xtr[:50].sum())}'.encode(), digest_size=16).hexdigest()
    p = CACHE / 'prep' / f'{key}.npz'
    if p.exists():
        z = np.load(p)
        return z['mask'], z['lo'], z['hi']
    mask, lo, hi = _fit_prep(Xtr, ytr, clients, select, seed)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, mask=mask, lo=lo, hi=hi)
    return mask, lo, hi


def _fit_prep(Xtr, ytr, clients, select=True, seed=0):
    """Feature selection + min-max fitted the federated way: every client (index arrays into Xtr) computes mutual
    information on <= MI_SAMPLE of its records; the server averages the scores weighted by n_k and keeps features with
    averaged MI > MI_THRESHOLD; min-max = min of client minima / max of client maxima. One client = the pooled rule."""
    nf = Xtr.shape[1]
    w = np.array([len(c) for c in clients], float); w /= w.sum()
    rng = np.random.default_rng(seed)
    if select:
        mi = np.zeros(nf)
        for wk, c in zip(w, clients):
            s = c if len(c) <= MI_SAMPLE else rng.choice(c, MI_SAMPLE, replace=False)
            Xs = Xtr[s]; var = Xs.std(0) > 0
            m = np.zeros(nf)
            if var.any() and len(np.unique(ytr[s])) > 1:
                m[var] = mutual_info_classif(Xs[:, var], ytr[s], random_state=0)
            mi += wk * m
        mask = mi > MI_THRESHOLD
        if mask.sum() < 3:
            mask = np.zeros(nf, bool); mask[np.argsort(-mi)[:3]] = True
    else:
        mask = np.ones(nf, bool)
    lo = np.min([Xtr[c][:, mask].min(0) for c in clients], axis=0)
    hi = np.max([Xtr[c][:, mask].max(0) for c in clients], axis=0)
    rng_ok = hi > lo
    full = np.where(mask)[0]
    mask = np.zeros(nf, bool); mask[full[rng_ok]] = True
    return mask, lo[rng_ok].astype(np.float32), hi[rng_ok].astype(np.float32)


def transform(X, mask, lo, hi):
    return ((X[:, mask] - lo) / (hi - lo)).astype(np.float32)


def make_D(R, mask, lo, hi, perm=None):
    f = lambda ix: transform(R['X'][ix], mask, lo, hi)
    D = dict(ds=R['ds'], Xtr=f(R['tr']), ytr=R['y'][R['tr']], Xva=f(R['va']), yva=R['y'][R['va']],
             Xte=f(R['te']), yte=R['y'][R['te']], classes=R['classes'], normal=R['normal'],
             features=[n for n, m in zip(R['features'], mask) if m])
    if perm is not None:
        for k in ('Xtr', 'Xva', 'Xte'):
            D[k] = D[k][:, perm]
        D['features'] = [D['features'][i] for i in perm]
    # The CNN pools twice, so it needs >= 4 inputs. A client whose own data select fewer features (UNSW-NB15 local-only
    # at alpha = 0.1, 2026-12-16) gets constant-zero padding columns; runs with >= 4 features are unchanged.
    npad = max(0, MIN_INPUTS - D['Xtr'].shape[1])
    if npad:
        for k in ('Xtr', 'Xva', 'Xte'):
            D[k] = np.hstack([D[k], np.zeros((len(D[k]), npad), D[k].dtype)])
        D['features'] = D['features'] + [f'_pad{i}' for i in range(npad)]
    return D


# ══ partitions ═══════════════════════════════════════════════════════════════

def _owner_partition(unit_tr, n_clients, rng):
    hosts, inv = np.unique(unit_tr, return_inverse=True)
    sizes = np.bincount(inv)
    load, owner = np.zeros(n_clients), np.empty(len(hosts), int)
    for h in rng.permutation(len(hosts)):                    # host order redrawn per repetition
        k = int(np.argmin(load)); owner[h] = k; load[k] += sizes[h]
    return dict(zip(hosts.tolist(), owner.tolist()))


def partition(R, cfg, rep):
    """Client index arrays (into the training split) and, for site partitions, each client's own validation and test
    records (indices into the evaluation arrays)."""
    prng = np.random.default_rng(1000 + rep)
    ytr = R['y'][R['tr']]
    part = cfg['part']
    base = part[3:] if part.startswith('lm_') else part
    site_va = site_te = None
    if base in ('host', 'src', 'device'):
        key = 'sunit' if base == 'src' else 'unit'
        u = {s: R[key][R[s]] for s in ('tr', 'va', 'te')}
        if base == 'device':
            nd = len(R['site_names'])
            own = {k: k for k in range(nd)}
            n_clients = nd
        else:
            n_clients = cfg['n_clients']
            own = _owner_partition(u['tr'], n_clients, prng)
        o = {s: np.array([own.get(int(h), -1) for h in u[s]]) for s in u}
        clients = [prng.permutation(np.where(o['tr'] == k)[0]) for k in range(n_clients)]
        site_va = [np.where(o['va'] == k)[0] for k in range(n_clients)]
        site_te = [np.where(o['te'] == k)[0] for k in range(n_clients)]
    elif part == 'iid':
        clients = rf.iid_partition(len(ytr), cfg['n_clients'], prng)
    elif part == 'dir':
        clients = rf.dirichlet_partition(ytr, cfg['n_clients'], cfg['alpha'], prng)
    else:
        raise ValueError(part)
    if part.startswith('lm_'):
        # label-matched control: same client sizes and class counts, records drawn at random from each class pool
        lrng = np.random.default_rng(5000 + rep)
        nc = len(R['classes'])
        cnt = np.array([np.bincount(ytr[c], minlength=nc) for c in clients])
        new = [[] for _ in clients]
        for c in range(nc):
            pool = lrng.permutation(np.where(ytr == c)[0])
            cuts = np.cumsum(cnt[:, c])[:-1]
            for k, part_ in enumerate(np.split(pool, cuts)):
                new[k].extend(part_.tolist())
        clients = [lrng.permutation(np.array(c, np.int64)) for c in new]
    return clients, site_va, site_te


def label_distances(R, clients):
    """Jensen-Shannon divergence (base 2) and total variation between each client's label distribution and the pooled
    one; also the share of the two largest classes (the v2 statistic)."""
    ytr = R['y'][R['tr']]; nc = len(R['classes'])
    P = np.bincount(ytr, minlength=nc) / len(ytr)
    out = []
    for c in clients:
        q = np.bincount(ytr[c], minlength=nc) / max(1, len(c))
        m = (P + q) / 2
        kl = lambda a, b: float(np.sum(a[a > 0] * np.log2(a[a > 0] / b[a > 0])))
        out.append(dict(js=0.5 * kl(q, m) + 0.5 * kl(P, m), tv=float(0.5 * np.abs(q - P).sum()),
                        top2=float(np.sort(q)[-2:].sum()), n=int(len(c)), n_classes=int((q > 0).sum())))
    return out


# ══ models ═══════════════════════════════════════════════════════════════════

def cnn_params(nf, nc):
    return 32 * 3 + 32 + 64 + 64 * 3 * 32 + 64 + 128 + (64 * 128 + 128) + (128 * 64 + 64) + (64 * nc + nc)


def build_model(nf, nc, kind='cnn', norm='gn', dropout=0.3):
    if kind == 'cnn':
        return rf.build_model(nf, nc, norm, dropout)
    # MLP with (h, 128, 64) hidden units, h chosen so that the parameter count matches the CNN's; LayerNorm
    target = cnn_params(nf, nc)
    fixed = 2 * 128 + 128 * 64 + 64 + 2 * 64 + 64 * nc + nc
    h = max(16, int(round((target - fixed - 128) / (nf + 1 + 2 + 128))))
    inp = tf.keras.Input(shape=(nf, 1))
    x = tf.keras.layers.Flatten()(inp)
    x = tf.keras.layers.Dense(h, activation='relu')(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.LayerNormalization()(x)
    if dropout:
        x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    if dropout:
        x = tf.keras.layers.Dropout(dropout)(x)
    out = tf.keras.layers.Dense(nc, activation='softmax')(x)
    return tf.keras.Model(inp, out)


def bn_mask(model):
    ids = {w.ref() for l in model.layers if isinstance(l, tf.keras.layers.BatchNormalization) for w in l.weights}
    return [w.ref() in ids for w in model.weights]


# ══ local training (rf.LocalTrainer + DP diagnostics) ════════════════════════

class Trainer(rf.LocalTrainer):
    """rf.LocalTrainer with per-step DP-SGD diagnostics (clipped fraction, gradient-norm histogram, noise-to-signal)."""

    def __init__(self, model, X, Y, algo, lr, mu=0.0, clip=0.0, sigma=0.0, expected_b=BATCH):
        super().__init__(model, X, Y, algo, lr, mu=mu, clip=clip, sigma=sigma, expected_b=expected_b)
        if algo != 'dpsgd':
            return
        self.n_ex = tf.Variable(0.0, trainable=False); self.n_clip = tf.Variable(0.0, trainable=False)
        self.hist = tf.Variable(tf.zeros(80, tf.int32), trainable=False)
        self.nsr_sum = tf.Variable(0.0, trainable=False); self.n_steps = tf.Variable(0.0, trainable=False)
        ce = tf.keras.losses.sparse_categorical_crossentropy
        clip_, sigma_, eb = float(clip), float(sigma), float(expected_b)

        def dp_step(idx):
            x = tf.expand_dims(tf.gather(self.X, idx), -1); y = tf.gather(self.Y, idx)

            def one(a):
                xi, yi = a
                with tf.GradientTape() as t:
                    li = ce(yi[None], self.model(xi[None], training=False))[0]
                gi = t.gradient(li, self.tv)
                nrm = tf.linalg.global_norm(gi)
                if clip_ > 0:
                    f = tf.minimum(1.0, clip_ / (nrm + 1e-12))
                    gi = [v * f for v in gi]
                return gi, nrm

            G, N = tf.vectorized_map(one, (x, y))
            s = [tf.reduce_sum(gi, 0) for gi in G]
            self.n_ex.assign_add(tf.cast(tf.shape(N)[0], tf.float32))
            if clip_ > 0:
                self.n_clip.assign_add(tf.reduce_sum(tf.cast(N > clip_, tf.float32)))
            self.hist.assign_add(tf.histogram_fixed_width(tf.math.log(N + 1e-12) / tf.math.log(10.0), [-4.0, 4.0], 80))
            if sigma_ > 0:
                noise = [tf.random.normal(tf.shape(si), stddev=sigma_ * clip_) for si in s]
                self.nsr_sum.assign_add(tf.linalg.global_norm(noise) / (tf.linalg.global_norm(s) + 1e-12))
                s = [si + ni for si, ni in zip(s, noise)]
            self.n_steps.assign_add(1.0)
            self.opt.apply_gradients(zip([si / eb for si in s], self.tv))
            return tf.constant(0.0)

        @tf.function(input_signature=[tf.TensorSpec([None], tf.int32), tf.TensorSpec([None], tf.int32)])
        def run_batches(flat, starts):
            for i in tf.range(tf.shape(starts)[0] - 1):
                dp_step(flat[starts[i]:starts[i + 1]])
            return tf.constant(0)
        self.run_batches = run_batches

    def dp_stats(self):
        h = self.hist.numpy().tolist()
        return dict(n_examples=float(self.n_ex.numpy()), frac_clipped=float(self.n_clip.numpy() / max(1, self.n_ex.numpy())),
                    log10_norm_hist=h, hist_range=[-4, 4], mean_noise_to_signal=float(self.nsr_sum.numpy() / max(1, self.n_steps.numpy())),
                    n_steps=float(self.n_steps.numpy()))


# ══ evaluation ═══════════════════════════════════════════════════════════════

class Evaluator:
    def __init__(self, model, D):
        self.model, self.D = model, D
        self.labels = list(range(len(D['classes'])))

        @tf.function(input_signature=[tf.TensorSpec([None, None], tf.float32)])
        def proba(x):
            return self.model(tf.expand_dims(x, -1), training=False)
        self._p = proba

    def proba(self, X):
        if len(X) == 0:
            return np.zeros((0, len(self.labels)), np.float32)
        return np.concatenate([self._p(tf.constant(X[i:i + 8192])).numpy() for i in range(0, len(X), 8192)])

    def f1(self, X, y):
        p = self.proba(X).argmax(1)
        return float(f1_score(y, p, average='macro', labels=self.labels, zero_division=0))

    def full(self, X, y):
        return full_metrics(self.proba(X), y, self.D)

    def site(self, ix):
        return site_metrics(self.proba(self.D['Xte'][ix]), self.D['yte'][ix], self.D)


def full_metrics(P, y, D):
    labels = list(range(len(D['classes'])))
    p = P.argmax(1); nrm = D['normal']
    present = [c for c in labels if (y == c).any()]
    ap = [float(average_precision_score(y == c, P[:, c])) for c in present]
    return dict(f1=float(f1_score(y, p, average='macro', labels=labels, zero_division=0)), acc=float((p == y).mean()),
                per_class_recall=dict(zip(D['classes'], recall_score(y, p, average=None, labels=labels, zero_division=0).tolist())),
                per_class_f1=dict(zip(D['classes'], f1_score(y, p, average=None, labels=labels, zero_division=0).tolist())),
                pr_auc_macro=float(np.mean(ap)) if ap else None,
                benign_fpr=float((p[y == nrm] != nrm).mean()) if (y == nrm).any() else None,
                attack_detection=float((p[y != nrm] != nrm).mean()) if (y != nrm).any() else None)


def site_metrics(P, y, D):
    if len(y) == 0:
        return dict(n=0)
    p = P.argmax(1); nrm = D['normal']
    pres = np.unique(y)
    return dict(n=int(len(y)), classes=pres.tolist(),
                f1=float(f1_score(y, p, average='macro', labels=pres, zero_division=0)), acc=float((p == y).mean()),
                recall=dict(zip([D['classes'][c] for c in pres], recall_score(y, p, average=None, labels=pres, zero_division=0).tolist())),
                benign_fpr=float((p[y == nrm] != nrm).mean()) if (y == nrm).any() else None,
                attack_detection=float((p[y != nrm] != nrm).mean()) if (y != nrm).any() else None)


def select(vals):
    return max(range(len(vals)), key=lambda i: (vals[i], -i))


# ══ federated training ═══════════════════════════════════════════════════════

def run_federated(R, cfg, rep):
    rng = np.random.default_rng(2000 + rep)
    tf.keras.utils.set_random_seed(rep)
    clients, site_va, site_te = partition(R, cfg, rep)
    mask, lo, hi = fit_prep(R['X'][R['tr']], R['y'][R['tr']], clients, select=cfg.get('select', True), seed=rep)
    perm = np.random.default_rng(6000 + rep).permutation(int(mask.sum())) if cfg.get('perm') else None
    D = make_D(R, mask, lo, hi, perm)
    nf, nc = D['Xtr'].shape[1], len(D['classes'])
    algo = cfg['algo']
    dp = algo == 'dpsgd'
    fedbn = algo == 'fedbn'
    norm = 'bn' if fedbn else cfg.get('norm', 'gn')
    kind = cfg.get('model', 'cnn')
    gmodel = build_model(nf, nc, kind, norm, dropout=0 if dp else 0.3)
    cmodel = build_model(nf, nc, kind, norm, dropout=0 if dp else 0.3)
    rf.assign(cmodel, rf.weights(gmodel))
    mask_t = rf.trainable_mask(gmodel)
    bnm = bn_mask(gmodel)
    base_algo = 'fedavg' if algo in ('fedbn', 'ditto') else algo
    lt = Trainer(cmodel, D['Xtr'], D['ytr'], base_algo, cfg['lr'], mu=cfg.get('mu', 0.0), clip=cfg.get('clip', 0.0),
                 sigma=cfg.get('sigma', 0.0))
    ditto = Trainer(cmodel, D['Xtr'], D['ytr'], 'fedprox', cfg['lr'], mu=cfg['lam']) if algo == 'ditto' else None
    ev = Evaluator(gmodel, D); evc = Evaluator(cmodel, D)
    gw = rf.weights(gmodel)
    N = len(clients)
    m_t = [np.zeros_like(w) for w, t in zip(gw, mask_t) if t]; v_t = [np.zeros_like(w) for w, t in zip(gw, mask_t) if t]
    c_glob = [np.zeros_like(v.numpy()) for v in cmodel.trainable_variables]
    c_cli = [[np.zeros_like(v.numpy()) for v in cmodel.trainable_variables] for _ in clients]
    pers = [[w.copy() for w in gw] for _ in clients] if algo in ('fedbn', 'ditto') else None
    pers_hist = [[] for _ in clients] if pers is not None else None
    pers_best = [None] * N if pers is not None else None
    prng = np.random.default_rng(7000 + rep)
    part_frac, drop_frac = cfg.get('participation', 1.0), cfg.get('dropout', 0.0)
    hist, t0, best_w, dpst = [], time.time(), None, []
    for rnd in range(1, cfg['rounds'] + 1):
        if part_frac < 1.0 or drop_frac > 0:
            S = prng.choice(N, max(1, int(round(part_frac * N))), replace=False)
            keep = prng.random(len(S)) >= drop_frac
            S = S[keep] if keep.any() else S[:1]
        else:
            S = np.arange(N)
        upd, sizes, dcs = [], [], []
        for k in S:
            idx = clients[k]
            rf.assign(cmodel, gw)
            if fedbn:                                   # the client's own BatchNorm layers
                for i, b in enumerate(bnm):
                    if b:
                        cmodel.weights[i].assign(pers[k][i])
            lt.reset_optimizer()
            if base_algo == 'fedprox':
                for a, v in zip(lt.gw, cmodel.trainable_variables):
                    a.assign(v)
            if base_algo == 'fedlc':
                cnt = np.maximum(np.bincount(D['ytr'][idx], minlength=nc), 1).astype(np.float32)
                lt.delta.assign(cfg['tau'] * cnt ** -0.25)
            if base_algo == 'scaffold':
                x0 = [v.numpy() for v in cmodel.trainable_variables]
                for a, b in zip(lt.c, c_glob): a.assign(b)
                for a, b in zip(lt.ci, c_cli[k]): a.assign(b)
            q = BATCH / len(idx) if dp else None
            K = lt.run(idx, cfg['local_epochs'], rng, poisson_q=q)
            if base_algo == 'scaffold':
                yk = [v.numpy() for v in cmodel.trainable_variables]
                new = [ci - c + (a - b) / (K * cfg['lr']) for ci, c, a, b in zip(c_cli[k], c_glob, x0, yk)]
                dcs.append([a - b for a, b in zip(new, c_cli[k])]); c_cli[k] = new
            w_k = rf.weights(cmodel)
            if fedbn:
                pers[k] = [w.copy() for w in w_k]
            upd.append(w_k); sizes.append(len(idx))
            if ditto is not None:                       # personal model: proximal to the round's global model
                rf.assign(cmodel, pers[k]); ditto.reset_optimizer()
                for a, g in zip(ditto.gw, [w for w, t in zip(gw, mask_t) if t]):
                    a.assign(g)
                ditto.run(idx, cfg['local_epochs'], rng)
                pers[k] = rf.weights(cmodel)
        tot = float(sum(sizes))
        avg = [sum(u[i] * (s / tot) for u, s in zip(upd, sizes)) for i in range(len(gw))]
        if base_algo == 'fedadam':
            j, new = 0, []
            for i, (g, a, t) in enumerate(zip(gw, avg, mask_t)):
                if t:
                    d = a - g
                    m_t[j] = 0.9 * m_t[j] + 0.1 * d
                    v_t[j] = 0.99 * v_t[j] + 0.01 * d * d
                    new.append(g + cfg['server_lr'] * m_t[j] / (np.sqrt(v_t[j]) + rf.FEDADAM_TAU)); j += 1
                else:
                    new.append(a)
            gw = new
        else:
            gw = avg
        if base_algo == 'scaffold':
            c_glob = [c + sum(d[j] for d in dcs) / N for j, c in enumerate(c_glob)]
        rf.assign(gmodel, gw)
        h = dict(round=rnd, val_f1=ev.f1(D['Xva'], D['yva']), test_f1=ev.f1(D['Xte'], D['yte']), n_part=int(len(S)),
                 sec=time.time() - t0)
        if not np.isfinite(sum(float(np.abs(w).sum()) for w in gw)):
            h['nonfinite'] = True
        hist.append(h)
        if select([x['val_f1'] for x in hist]) == len(hist) - 1:
            best_w = [w.copy() for w in gw]
        if pers is not None:                            # per-site selection of the personal models on own validation
            for k in range(N):
                wk = pers[k] if algo == 'ditto' else [p if b else g for p, g, b in zip(pers[k], gw, bnm)]
                rf.assign(cmodel, wk)
                vf = site_metrics(evc.proba(D['Xva'][site_va[k]]), D['yva'][site_va[k]], D).get('f1', 0.0) if len(site_va[k]) else 0.0
                pers_hist[k].append(vf)
                if select(pers_hist[k]) == len(pers_hist[k]) - 1:
                    pers_best[k] = (rnd, [w.copy() for w in wk])
        if rnd == cfg['rounds'] or rnd % 10 == 0:
            print(f"    r{rnd:3d} val {h['val_f1']:.4f} test {h['test_f1']:.4f} ({h['sec']:.0f}s)", flush=True)
    s = select([x['val_f1'] for x in hist])
    rf.assign(gmodel, best_w)
    out = dict(cfg=cfg, rep=rep, n_features=int(nf), features=D['features'], client_sizes=[int(len(c)) for c in clients],
               client_class_counts=[np.bincount(D['ytr'][c], minlength=nc).tolist() for c in clients],
               label_dist=label_distances(R, clients), selected_round=hist[s]['round'], val_f1_selected=hist[s]['val_f1'],
               test_f1_selected=hist[s]['test_f1'], test_f1_final=hist[-1]['test_f1'],
               test_selected_full=ev.full(D['Xte'], D['yte']), history=hist, seconds=None,
               any_nonfinite=any(h.get('nonfinite') for h in hist), model_params=int(gmodel.count_params()))
    if site_te is not None:
        out['site_selected'] = [ev.site(ix) for ix in site_te]
        out['site_n_val'] = [int(len(ix)) for ix in site_va]
        if cfg.get('finetune'):
            out['finetune'] = finetune(cmodel, best_w, D, clients, site_te, cfg, rep)
    if pers is not None:
        ps = []
        for k in range(N):
            rnd_k, wk = pers_best[k]
            rf.assign(cmodel, wk)
            ps.append(dict(round=rnd_k, site=site_metrics(evc.proba(D['Xte'][site_te[k]]), D['yte'][site_te[k]], D),
                           pooled=full_metrics(evc.proba(D['Xte']), D['yte'], D)))
        out['personal_selected'] = ps
        out['personal_val_best'] = [float(max(h)) for h in pers_hist]
    if dp:
        out['dp'] = rf.dp_epsilon(out['client_sizes'], cfg)
        out['dp_diag'] = lt.dp_stats()
    out['seconds'] = time.time() - t0
    del gmodel, cmodel, lt, ev, evc, ditto; tf.keras.backend.clear_session(); gc.collect()
    return out


def finetune(cmodel, w0, D, clients, site_te, cfg, rep):
    """Each site adapts the selected global model with Adam (same lr) for FT_EPOCHS (cumulative, fixed in advance)."""
    evc = Evaluator(cmodel, D)
    tr = Trainer(cmodel, D['Xtr'], D['ytr'], 'fedavg', cfg['lr'])
    out = []
    for k, idx in enumerate(clients):
        frng = np.random.default_rng(4000 + rep)
        rf.assign(cmodel, w0); tr.reset_optimizer(); done, rec = 0, {}
        for E in FT_EPOCHS:
            tr.run(idx, E - done, frng); done = E
            rec[str(E)] = dict(site=evc.site(site_te[k]), test_f1=evc.f1(D['Xte'], D['yte']))
        out.append(rec)
    del evc, tr
    return out


# ══ centralised and local-only references ════════════════════════════════════

def train_single(D, cfg, rep, idx, val_ix=None):
    """Centralised training on records idx (Adam, same passes as one federated client), validation selection on the
    pooled validation set or on val_ix (a site's own validation records)."""
    rng = np.random.default_rng(2000 + rep)
    tf.keras.utils.set_random_seed(rep)
    nf, nc = D['Xtr'].shape[1], len(D['classes'])
    model = build_model(nf, nc, cfg.get('model', 'cnn'), cfg.get('norm', 'gn'))
    lt = Trainer(model, D['Xtr'], D['ytr'], 'fedavg', cfg['lr'])
    ev = Evaluator(model, D)
    Xv, yv = (D['Xva'], D['yva']) if val_ix is None else (D['Xva'][val_ix], D['yva'][val_ix])
    vals, best_w, tests = [], None, []
    for rnd in range(1, cfg['rounds'] + 1):
        lt.run(idx, cfg['local_epochs'], rng)
        P = ev.proba(Xv)
        vals.append(float(f1_score(yv, P.argmax(1), average='macro', labels=np.unique(yv) if val_ix is not None else ev.labels,
                                   zero_division=0)) if len(yv) else 0.0)
        tests.append(ev.f1(D['Xte'], D['yte']))
        if select(vals) == len(vals) - 1:
            best_w = rf.weights(model)
    s = select(vals)
    rf.assign(model, best_w)
    return model, ev, dict(selected_round=s + 1, val_f1_selected=vals[s], test_f1_selected=tests[s], test_f1_final=tests[-1],
                            val_hist=vals, test_hist=tests, model_params=int(model.count_params()))


def run_central(R, cfg, rep):
    t0 = time.time()
    mask, lo, hi = fit_prep(R['X'][R['tr']], R['y'][R['tr']], [np.arange(len(R['tr']))], select=cfg.get('select', True), seed=rep)
    perm = np.random.default_rng(6000 + rep).permutation(int(mask.sum())) if cfg.get('perm') else None
    D = make_D(R, mask, lo, hi, perm)
    model, ev, r = train_single(D, cfg, rep, np.arange(len(D['ytr'])))
    r.update(cfg=cfg, rep=rep, n_features=int(D['Xtr'].shape[1]), features=D['features'], test_selected_full=ev.full(D['Xte'], D['yte']))
    if SITE_PART.get(R['ds']):
        _, site_va, site_te = partition(R, {'part': SITE_PART[R['ds']], 'n_clients': cfg.get('n_clients', 4)}, rep)
        r['site_selected'] = [ev.site(ix) for ix in site_te]
    r['seconds'] = time.time() - t0
    del model, ev; tf.keras.backend.clear_session(); gc.collect()
    return r


def run_local(R, cfg, rep):
    """Every client trains alone with preprocessing fitted on its own data; selection on its own validation records
    (site partitions) or the pooled validation set (Dirichlet). Scored on the pooled test set and its own test traffic."""
    t0 = time.time()
    clients, site_va, site_te = partition(R, cfg, rep)
    Xtr, ytr = R['X'][R['tr']], R['y'][R['tr']]
    res = []
    for k, c in enumerate(clients):
        mask, lo, hi = fit_prep(Xtr, ytr, [c], seed=rep)
        D = make_D(R, mask, lo, hi)
        model, ev, r = train_single(D, cfg, rep, c, None if site_va is None or len(site_va[k]) == 0 else site_va[k])
        r.pop('val_hist'); r.pop('test_hist')
        r.update(n=int(len(c)), n_features=int(D['Xtr'].shape[1]), test_selected_full=ev.full(D['Xte'], D['yte']))
        if site_te is not None:
            r['site'] = ev.site(site_te[k])
        res.append(r)
        del model, ev; tf.keras.backend.clear_session(); gc.collect()
    return dict(cfg=cfg, rep=rep, client_sizes=[int(len(c)) for c in clients], per_client=res,
                label_dist=label_distances(R, clients),
                test_f1_selected_mean=float(np.mean([r['test_f1_selected'] for r in res])), seconds=time.time() - t0)


def run_trees(R, cfg, rep):
    """XGBoost (early stopping on validation, best iteration) and random forest, pooled; XGBoost per site (own
    preprocessing, own validation) for own traffic."""
    import xgboost as xgb
    from sklearn.ensemble import RandomForestClassifier
    t0 = time.time()
    nc = len(R['classes'])

    def fit_xgb(D, idx, vix=None):
        Xv, yv = (D['Xva'], D['yva']) if vix is None else (D['Xva'][vix], D['yva'][vix])
        present = np.unique(D['ytr'][idx])
        enc = {c: i for i, c in enumerate(present)}
        m = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.1, max_depth=8, tree_method='hist', n_jobs=4,
                              early_stopping_rounds=30, random_state=rep, eval_metric='mlogloss',
                              objective='multi:softprob' if len(present) > 2 else 'binary:logistic')
        vk = np.isin(yv, present)
        if len(present) < 2:
            return None, present
        m.fit(D['Xtr'][idx], np.array([enc[c] for c in D['ytr'][idx]]),
              eval_set=[(Xv[vk], np.array([enc[c] for c in yv[vk]]))] if vk.any() else None, verbose=False)
        return m, present

    def proba(m, present, X):
        P = np.zeros((len(X), nc), np.float32)
        if m is None:
            P[:, present[0]] = 1.0
            return P
        p = m.predict_proba(X)
        P[:, present] = p if p.ndim == 2 else np.column_stack([1 - p, p])
        return P

    mask, lo, hi = fit_prep(R['X'][R['tr']], R['y'][R['tr']], [np.arange(len(R['tr']))], seed=rep)
    D = make_D(R, mask, lo, hi)
    out = dict(cfg=cfg, rep=rep)
    m, pres = fit_xgb(D, np.arange(len(D['ytr'])))
    out['xgb_central'] = dict(full=full_metrics(proba(m, pres, D['Xte']), D['yte'], D), best_iteration=int(m.best_iteration))
    rfm = RandomForestClassifier(n_estimators=200, n_jobs=4, random_state=rep).fit(D['Xtr'], D['ytr'])
    P = np.zeros((len(D['Xte']), nc), np.float32); P[:, rfm.classes_] = rfm.predict_proba(D['Xte'])
    out['rf_central'] = dict(full=full_metrics(P, D['yte'], D))
    if SITE_PART.get(R['ds']):
        clients, site_va, site_te = partition(R, {'part': cfg.get('part', SITE_PART[R['ds']]), 'n_clients': cfg.get('n_clients', 4)}, rep)
        out['xgb_central']['site'] = [site_metrics(proba(m, pres, D['Xte'][ix]), D['yte'][ix], D) for ix in site_te]
        loc = []
        for k, c in enumerate(clients):
            mk, lk, hk = fit_prep(R['X'][R['tr']], R['y'][R['tr']], [c], seed=rep)
            Dk = make_D(R, mk, lk, hk)
            mm, pp = fit_xgb(Dk, c, site_va[k] if len(site_va[k]) else None)
            loc.append(dict(site=site_metrics(proba(mm, pp, Dk['Xte'][site_te[k]]), Dk['yte'][site_te[k]], Dk),
                            pooled=full_metrics(proba(mm, pp, Dk['Xte']), Dk['yte'], Dk)))
        out['xgb_local'] = loc
    out['seconds'] = time.time() - t0
    return out


def run_stats(R, cfg, rep):
    """Partition statistics only: label distances for every partition kind, host/source overlap (TON-IoT) and a
    feature-skew probe (per class, balanced accuracy of a random forest predicting the client from the features)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score
    out = dict(cfg=cfg, rep=rep, info=R['info'])
    site = SITE_PART.get(R['ds'])
    parts = {'dir0.5': dict(part='dir', alpha=0.5, n_clients=4), 'dir0.1': dict(part='dir', alpha=0.1, n_clients=4)}
    if site:
        nC = len(R['site_names']) if site == 'device' else 4
        parts = {f'dir0.5': dict(part='dir', alpha=0.5, n_clients=nC), f'dir0.1': dict(part='dir', alpha=0.1, n_clients=nC),
                 site: dict(part=site, n_clients=nC), f'lm_{site}': dict(part=f'lm_{site}', n_clients=nC)}
        if R['ds'] == 'TON_IoT':
            parts['src'] = dict(part='src', n_clients=4)
    Xtr, ytr = R['X'][R['tr']], R['y'][R['tr']]
    for name, pc in parts.items():
        clients, _, _ = partition(R, pc, rep)
        d = label_distances(R, clients)
        rec = dict(per_client=d, mean_js=float(np.mean([x['js'] for x in d])), mean_tv=float(np.mean([x['tv'] for x in d])),
                   mean_top2=float(np.mean([x['top2'] for x in d])))
        # feature-skew probe
        lab = np.full(len(ytr), -1); [lab.__setitem__(c, k) for k, c in enumerate(clients)]
        accs = []
        rng = np.random.default_rng(rep)
        for c in np.unique(ytr):
            ix = np.where((ytr == c) & (lab >= 0))[0]
            if len(np.unique(lab[ix])) < 2:
                continue
            ix = rng.permutation(ix)[:20000]
            cut = int(0.7 * len(ix))
            m = RandomForestClassifier(n_estimators=50, n_jobs=4, random_state=0).fit(Xtr[ix[:cut]], lab[ix[:cut]])
            accs.append(dict(cls=R['classes'][c], n=int(len(ix)), k=int(len(np.unique(lab[ix]))),
                             bal_acc=float(balanced_accuracy_score(lab[ix[cut:]], m.predict(Xtr[ix[cut:]])))))
        rec['client_probe'] = accs
        out[name] = rec
    if R['ds'] == 'TON_IoT':
        clients, _, _ = partition(R, dict(part='host', n_clients=4), rep)
        lab = np.full(len(ytr), -1); [lab.__setitem__(c, k) for k, c in enumerate(clients)]
        su = R['sunit'][R['tr']]
        nrm = R['normal']
        att = ytr != nrm
        per_src = {}
        for s in np.unique(su[att]):
            per_src[R['src_names'][s]] = int(len(np.unique(lab[att & (su == s)])))
        camp = {}
        for s in np.unique(su[att]):
            for c in np.unique(ytr[att & (su == s)]):
                camp[f"{R['src_names'][s]}|{R['classes'][c]}"] = int(len(np.unique(lab[att & (su == s) & (ytr == c)])))
        out['host_overlap'] = dict(attack_sources_clients=per_src, campaigns_clients=camp,
                                   share_campaigns_multi_client=float(np.mean([v > 1 for v in camp.values()])))
    return out


# ══ experiment registry ══════════════════════════════════════════════════════

GRID9 = {
    'fedavg':   [('lr', v) for v in (3e-4, 5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 4e-3, 6e-3, 1e-2)],
    'fedbn':    [('lr', v) for v in (3e-4, 5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 4e-3, 6e-3, 1e-2)],
    'scaffold': [('lr', v) for v in (0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)],
    # Amendment 2 (2026-12-15, before any main-comparison run): the client learning-rate axis of the two-parameter
    # algorithms is extended towards FedAvg's range (3e-4 .. 1e-2) where the TON-IoT / N-BaIoT selections sat at a
    # non-flat grid edge: upward (4e-3, 6e-3) for FedProx, FedLC and Ditto; downward (3e-4) for FedAdam.
    # Amendment 3 (2026-12-15, 10:52, after all tuning, before any main result was analysed): lr axis completed to FedAvg's
    # upper end (1e-2) for FedProx, FedLC and Ditto; FedLC tau += 10 (tau = 3 was selected in 7 of 7 settings).
    'fedprox':  [(('lr', 'mu'), (a, b)) for a in (5e-4, 1e-3, 3e-3, 4e-3, 6e-3, 1e-2) for b in (1e-4, 1e-3, 1e-2)],
    'fedadam':  [(('lr', 'server_lr'), (a, b)) for a in (3e-4, 5e-4, 1e-3, 3e-3) for b in (0.01, 0.03, 0.1)],
    'fedlc':    [(('lr', 'tau'), (a, b)) for a in (5e-4, 1e-3, 3e-3, 4e-3, 6e-3, 1e-2) for b in (0.3, 1.0, 3.0, 10.0)],
    'ditto':    [(('lr', 'lam'), (a, b)) for a in (5e-4, 1e-3, 3e-3, 4e-3, 6e-3, 1e-2) for b in (0.01, 0.1, 1.0)],
}
GLOBAL_ALGOS = ('fedavg', 'fedprox', 'fedadam', 'scaffold', 'fedlc')
PERSONAL_ALGOS = ('fedbn', 'ditto')


def base(**kw):
    c = dict(kind='fed', algo='fedavg', part='dir', alpha=0.5, n_clients=4, rounds=ROUNDS, local_epochs=LOCAL_EPOCHS, lr=1e-3)
    c.update(kw)
    return c


def settings(ds):
    """Tuning/main settings: Dirichlet alpha = 0.5 everywhere; the site partition where the data have sites; UNSW-NB15
    (no sites) also alpha = 0.1."""
    site = SITE_PART.get(ds)
    if site == 'device':
        return {'a0.5': dict(part='dir', alpha=0.5, n_clients=9), 'site': dict(part='device', alpha=None, n_clients=9)}
    if site == 'host':
        return {'a0.5': dict(part='dir', alpha=0.5, n_clients=4), 'site': dict(part='host', alpha=None, n_clients=4)}
    if ds == 'Edge_IIoT':                         # tuned at alpha = 0.5 only; alpha = 0.1 via the 'alpha01' group
        return {'a0.5': dict(part='dir', alpha=0.5, n_clients=4)}
    return {'a0.5': dict(part='dir', alpha=0.5, n_clients=4), 'a0.1': dict(part='dir', alpha=0.1, n_clients=4)}


def tuned_path(ds, variant):
    return OUT / ds / variant / 'tuned.json'


def finalize_tuning(ds, variant):
    res = {}
    for sname in settings(ds):
        for algo, grid in GRID9.items():
            sc = {}
            for key, val in grid:
                name = tune_name(sname, algo, key, val)
                fs = [OUT / ds / variant / 'tune' / name / f'seed{r}.json' for r in TUNE_SEEDS]
                vals = []
                for f in fs:
                    if f.exists():
                        r = json.loads(f.read_text())
                        vals.append(personal_val(r) if algo in PERSONAL_ALGOS else r['val_f1_selected'])
                if len(vals) == len(TUNE_SEEDS):
                    sc[json.dumps([key, val])] = float(np.mean(vals))
            if sc:
                best = max(sc, key=sc.get)
                k, v = json.loads(best)
                keys = k if isinstance(k, list) else [k]; vals_ = v if isinstance(v, list) else [v]
                edge = []
                for i, kk in enumerate(keys):
                    allv = sorted({(g[1][i] if isinstance(g[1], tuple) else g[1]) for g in grid})
                    if vals_[i] in (allv[0], allv[-1]):
                        edge.append(kk)
                res.setdefault(sname, {})[algo] = dict(zip(keys, vals_), score=sc[best], edge=edge, n=len(sc), all=sc)
    tuned_path(ds, variant).write_text(json.dumps(res, indent=1))
    print(json.dumps({s: {a: {k: v for k, v in d.items() if k != 'all'} for a, d in x.items()} for s, x in res.items()}, indent=1))
    return res


def personal_val(r):
    """Tuning score of a personalised run: mean over sites of the own-validation F1 at each site's selected round."""
    return float(np.mean(r['personal_val_best']))


def tune_name(sname, algo, key, val):
    if isinstance(key, tuple):
        return f'{sname}_{algo}_' + '_'.join(f'{k}{v:g}' for k, v in zip(key, val))
    return f'{sname}_{algo}_{key}{val:g}'


def experiments(ds, variant, group):
    S = settings(ds)
    site = SITE_PART.get(ds)
    E = {}
    if group == 'tune':
        for sname, sc in S.items():
            for algo, grid in GRID9.items():
                if algo in PERSONAL_ALGOS and sname != 'site':
                    continue
                for key, val in grid:
                    c = base(algo=algo, **sc)
                    if isinstance(key, tuple):
                        c.update(dict(zip(key, val)))
                    else:
                        c[key] = val
                    E['tune/' + tune_name(sname, algo, key, val)] = c
        return E
    if group == 'stats':
        return {'stats': dict(kind='stats')}
    T = json.loads(tuned_path(ds, variant).read_text()) if tuned_path(ds, variant).exists() else {}

    def hp(sname, algo):
        d = T.get(sname, {}).get(algo)
        if d is None:
            raise SystemExit(f'not tuned: {sname}/{algo} (run --group tune then --group finalize)')
        return {k: v for k, v in d.items() if k not in ('score', 'edge', 'n', 'all')}
    lr_c = hp('a0.5', 'fedavg')['lr']
    if group == 'main':
        E['central'] = base(kind='central', lr=lr_c)
        for sname, sc in S.items():
            E[f'local_{sname}'] = base(kind='local', lr=hp(sname, 'fedavg')['lr'], **sc)
            for algo in GLOBAL_ALGOS:
                extra = dict(finetune=True) if algo == 'fedavg' and sname == 'site' else {}
                E[f'{algo}_{sname}'] = base(algo=algo, **sc, **hp(sname, algo), **extra)
            if sname == 'site':
                for algo in PERSONAL_ALGOS:
                    E[f'{algo}_{sname}'] = base(algo=algo, **sc, **hp(sname, algo))
        if site:
            lm = dict(S['site'], part=f'lm_{site}')
            E['local_lm'] = base(kind='local', lr=hp('site', 'fedavg')['lr'], **lm)
            E['fedavg_lm'] = base(algo='fedavg', **lm, **hp('site', 'fedavg'))
        return E
    if group == 'models':
        E['central_mlp'] = base(kind='central', lr=lr_c, model='mlp')
        E['central_perm'] = base(kind='central', lr=lr_c, perm=True)
        E['central_nosel'] = base(kind='central', lr=lr_c, select=False)
        E['trees'] = dict(kind='trees')
        for sname, sc in S.items():
            E[f'fedavg_{sname}_mlp'] = base(algo='fedavg', **sc, **hp(sname, 'fedavg'), model='mlp')
            E[f'fedavg_{sname}_perm'] = base(algo='fedavg', **sc, **hp(sname, 'fedavg'), perm=True)
        if site:
            E['local_site_mlp'] = base(kind='local', lr=hp('site', 'fedavg')['lr'], model='mlp', **S['site'])
        return E
    if group == 'alpha01':                       # sensitivity of the tuned values at alpha = 0.1 (R2.8)
        nC = S['a0.5']['n_clients']
        for algo in GLOBAL_ALGOS:
            E[f'{algo}_a0.1'] = base(algo=algo, part='dir', alpha=0.1, n_clients=nC, **hp('a0.5', algo))
        E['local_a0.1'] = base(kind='local', part='dir', alpha=0.1, n_clients=nC, lr=hp('a0.5', 'fedavg')['lr'])
        return E
    if group == 'bn':                            # BatchNorm instability (global BN model) vs GroupNorm
        for sname, sc in S.items():
            E[f'fedavg_{sname}_bn'] = base(algo='fedavg', **sc, **hp(sname, 'fedavg'), norm='bn')
        E['central_bn'] = base(kind='central', lr=lr_c, norm='bn')
        return E
    if group == 'partial':                       # 20 clients, partial participation and dropout (R2.10)
        for algo in ('fedavg', 'fedprox', 'fedadam', 'scaffold'):
            for C in (0.25, 0.5, 1.0):
                E[f'{algo}_N20_C{C:g}_drop0.2'] = base(algo=algo, part='dir', alpha=0.5, n_clients=20, participation=C,
                                                        dropout=0.2, **hp('a0.5', algo))
        return E
    if group == 'src' and ds == 'TON_IoT':
        sc = dict(part='src', alpha=None, n_clients=4)
        E['local_src'] = base(kind='local', lr=hp('site', 'fedavg')['lr'], **sc)
        E['fedavg_src'] = base(algo='fedavg', **sc, **hp('site', 'fedavg'), finetune=True)
        return E
    if group == 'own':                           # own-traffic pair only (secondary variants: random split, gaps, floods, no ports)
        E['central'] = base(kind='central', lr=lr_c)
        E['local_site'] = base(kind='local', lr=hp('site', 'fedavg')['lr'], **S['site'])
        E['fedavg_site'] = base(algo='fedavg', **S['site'], **hp('site', 'fedavg'), finetune=True)
        return E
    if group == 'dp':                            # DP-SGD on the CPU, short schedule, diagnostics (R2.9)
        for sname in ('a0.5', 'site') if site else ('a0.5', 'a0.1'):
            sc = S.get(sname, dict(part='dir', alpha=0.1, n_clients=4))
            for sg in (0.0, 0.2, 1.0, 2.5):
                E[f'dp_{sname}_sigma{sg:g}'] = base(algo='dpsgd', **sc, lr=hp('a0.5', 'fedavg')['lr'], rounds=20, local_epochs=1,
                                                    clip=CLIP, sigma=sg, norm='gn')
            E[f'dp_{sname}_noclip'] = base(algo='dpsgd', **sc, lr=hp('a0.5', 'fedavg')['lr'], rounds=20, local_epochs=1,
                                            clip=0.0, sigma=0.0, norm='gn')
        return E
    raise SystemExit(f'unknown group {group}')


# ══ main ═════════════════════════════════════════════════════════════════════

def code_version():
    import subprocess
    try:
        h = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=HERE, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', Path(__file__).name], cwd=HERE, capture_output=True, text=True).stdout.strip()
        return h + ('-dirty' if dirty else '')
    except Exception:
        return 'unknown'


def parse_seeds(s):
    out = []
    for p in s.split(','):
        if '-' in p:
            a, b = p.split('-'); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(p))
    return out


def main():
    global OUT, ROUNDS
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['TON_IoT', 'UNSW_NB15', 'N_BaIoT', 'Edge_IIoT'])
    ap.add_argument('--variant', default=None, help='blocked | random | blocked_g0.1 | vgroup | blocked_noports ...')
    ap.add_argument('--group', required=True)
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--only', default=None, help='comma-separated experiment names (substring match with ~prefix)')
    ap.add_argument('--smoke', action='store_true', help='3 rounds, results_v3_smoke/')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--det', action='store_true', help='deterministic TF ops')
    ap.add_argument('--data-only', action='store_true')
    a = ap.parse_args()
    variant = a.variant or ('random' if a.dataset == 'UNSW_NB15' else 'blocked')
    if a.smoke:
        OUT = HERE / 'results_v3_smoke'
    R = load_raw(a.dataset, variant)
    print(f"===== {a.dataset}/{variant}: train {len(R['tr'])} val {len(R['va'])} test {len(R['te'])} raw features "
          f"{R['X'].shape[1]} classes {len(R['classes'])}; info {json.dumps({k: v for k, v in R['info'].items() if k != 'pooled_rule_features'})}",
          flush=True)
    if a.data_only:
        return
    if a.group == 'finalize':
        finalize_tuning(a.dataset, variant); return
    E = experiments(a.dataset, variant, a.group)
    if a.only:
        keys = a.only.split(',')
        E = {k: v for k, v in E.items() if k in keys or any(x.startswith('~') and x[1:] in k for x in keys)}
    if a.smoke:
        E = {k: ({**v, 'rounds': 3} if 'rounds' in v else v) for k, v in E.items()}
    cv = code_version()
    for rep in parse_seeds(a.seeds):
        for name, cfg in E.items():
            path = OUT / a.dataset / variant / name / f'seed{rep}.json'
            if path.exists():
                old = json.loads(path.read_text()).get('cfg')
                if old == cfg:
                    print(f'  [{name} seed{rep}] cached'); continue
                stale = OUT / '_stale' / a.dataset / variant / name; stale.mkdir(parents=True, exist_ok=True)
                path.replace(stale / f'seed{rep}_{int(time.time())}.json')
            print(f'  [{name} seed{rep}] running {cfg}', flush=True)
            t0 = time.time()
            k = cfg.get('kind')
            r = (run_central if k == 'central' else run_local if k == 'local' else run_trees if k == 'trees'
                 else run_stats if k == 'stats' else run_federated)(R, cfg, rep)
            r['code_version'] = cv; r['det'] = bool(a.det); r['data_info'] = R['info']
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(r, indent=1, default=float))
            sel = r.get('test_f1_selected', r.get('test_f1_selected_mean'))
            print(f'  [{name} seed{rep}] done in {time.time() - t0:.0f}s' + (f'  test F1 {sel:.4f}' if sel is not None else ''), flush=True)


if __name__ == '__main__':
    main()
