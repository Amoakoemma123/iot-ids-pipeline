"""
analyze_guided.py - summary of run_xai_guided results (Paper 5, explanation-guided hardening).

Per dataset, over the finished seeds:
  * clean macro-F1 / benign FPR / attack recall per model (mean, range)
  * evasion per model x attack (mean over seeds; pooled-record exact McNemar for the key pairs)
  * does attackable reliance R predict evasion of the ORIGINAL model better than cheap non-XAI predictors?
      margin   = p(predicted attack class) - p(normal)   (low margin -> easier to evade)
      dist     = Euclidean distance to the nearest benign training record (scaled features)
    AUC for union evasion (and per attack), per seed and pooled; R vs margin AUC difference with a paired
    record bootstrap (DeLong-free).
Writes results_guided/summary.json and prints a compact report.

    python -m experiments.paper5_xai.analyze_guided [--root results_guided]
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MODELS = ('original', 'cf_random', 'cf_guided', 'copy', 'copy_guided', 'at_greedy', 'remove_shap', 'remove_all')
ATTACKS = ('random', 'greedy', 'interp', 'shap', 'union')
PAIRS = (('cf_guided', 'cf_random'), ('cf_guided', 'at_greedy'), ('cf_guided', 'copy'), ('copy_guided', 'copy'),
         ('copy_guided', 'cf_random'), ('cf_random', 'original'), ('at_greedy', 'original'), ('cf_guided', 'original'))


def mcnemar(a, b):
    from scipy.stats import binomtest
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    return dict(a_only=n10, b_only=n01, p=float(binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0)


def auc(score, y):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, bool)
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else None


def boot_auc_diff(s1, s2, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, bool); d = []
    for _ in range(n):
        i = rng.integers(len(y), size=len(y))
        a, b = auc(s1[i], y[i]), auc(s2[i], y[i])
        if a is not None and b is not None:
            d.append(a - b)
    return dict(mean=float(np.mean(d)), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))


def predictors(ds, seed, idx):
    """margin and nearest-benign distance of the original RF on the query records."""
    from sklearn.neighbors import NearestNeighbors
    from experiments.paper5_xai.run_xai_v3 import load_data, load_rf
    D = load_data(ds); rf = load_rf(ds, seed)
    X = D['X_te'][idx]; pr = rf.predict_proba(X)
    margin = pr.max(1) - pr[:, D['normal']]
    ben = D['X_tr'][D['y_tr'] == D['normal']]
    dist = NearestNeighbors(n_neighbors=1).fit(ben).kneighbors(X)[0][:, 0]
    return margin, dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='results_guided')
    ap.add_argument('--no-predictors', action='store_true')
    a = ap.parse_args()
    base = ROOT / 'experiments' / 'paper5_xai' / a.root
    out = {}
    for dsdir in sorted(p for p in base.iterdir() if p.is_dir()):
        ds = dsdir.name
        runs = {int(f.parent.name[4:]): json.loads(f.read_text()) for f in sorted(dsdir.glob('seed*/guided.json'))}
        if not runs:
            continue
        S = dict(seeds=sorted(runs))
        S['clean'] = {m: {k: dict(mean=float(np.mean([r['clean'][m][k] for r in runs.values()])),
                                  min=float(np.min([r['clean'][m][k] for r in runs.values()])),
                                  max=float(np.max([r['clean'][m][k] for r in runs.values()])))
                          for k in ('macro_f1', 'benign_fpr', 'attack_recall')} for m in MODELS}
        S['evasion'] = {at: {m: dict(mean=float(np.mean([r[at][m]['evasion'] for r in runs.values()])),
                                     per_seed=[r[at][m]['evasion'] for r in runs.values()]) for m in MODELS} for at in ATTACKS}
        S['mcnemar_pooled'] = {at: {f'{x}_vs_{y}': mcnemar(sum((r[at][x]['evaded'] for r in runs.values()), []),
                                                           sum((r[at][y]['evaded'] for r in runs.values()), []))
                                    for x, y in PAIRS} for at in ATTACKS}
        S['n_query'] = [r['n_query'] for r in runs.values()]
        S['n_added'] = {s: r['n_added'] for s, r in runs.items()}
        S['timing'] = {s: r['timing'] for s, r in runs.items()}
        # predictors of evasion (original model)
        Rs, Ms, Ds, Ys = [], [], [], {at: [] for at in ATTACKS}
        per_seed = {}
        for s, r in runs.items():
            idx = np.array(r['records']['test_idx']); R = np.array(r['records']['R']['original'])
            row = dict(auc_R={at: auc(R, r[at]['original']['evaded']) for at in ATTACKS})
            if not a.no_predictors:
                m_, d_ = predictors(ds, s, idx)
                row['auc_margin'] = {at: auc(-m_, r[at]['original']['evaded']) for at in ATTACKS}
                row['auc_dist'] = {at: auc(-d_, r[at]['original']['evaded']) for at in ATTACKS}
                Ms.append(m_); Ds.append(d_)
            per_seed[s] = row; Rs.append(R)
            for at in ATTACKS:
                Ys[at].extend(r[at]['original']['evaded'])
        R = np.concatenate(Rs)
        pooled = dict(auc_R={at: auc(R, Ys[at]) for at in ATTACKS})
        if Ms:
            M, Dd = -np.concatenate(Ms), -np.concatenate(Ds)
            pooled['auc_margin'] = {at: auc(M, Ys[at]) for at in ATTACKS}
            pooled['auc_dist'] = {at: auc(Dd, Ys[at]) for at in ATTACKS}
            y = np.array(Ys['union'], bool)
            pooled['union_R_minus_margin'] = boot_auc_diff(R, M, y)
            pooled['union_R_minus_dist'] = boot_auc_diff(R, Dd, y)
            from scipy.stats import rankdata
            comb = rankdata(R) + rankdata(M)
            pooled['auc_R_plus_margin_union'] = auc(comb, y)
        terc = np.quantile(R, [1 / 3, 2 / 3]); b = np.digitize(R, terc); yu = np.array(Ys['union'], bool)
        pooled['union_by_R_tercile'] = [float(yu[b == k].mean()) for k in range(3)]
        S['predict_evasion'] = dict(per_seed=per_seed, pooled=pooled)
        out[ds] = S

        print(f'\n===== {ds}  seeds {S["seeds"]}  queries {S["n_query"]}')
        print(f'{"model":12s} {"macroF1":>8s} {"FPR":>7s} ' + ' '.join(f'{at:>7s}' for at in ATTACKS))
        for m in MODELS:
            print(f'{m:12s} {S["clean"][m]["macro_f1"]["mean"]:8.4f} {S["clean"][m]["benign_fpr"]["mean"]:7.4f} ' +
                  ' '.join(f'{S["evasion"][at][m]["mean"]:7.3f}' for at in ATTACKS))
        print('McNemar (union, pooled records):')
        for k, v in S['mcnemar_pooled']['union'].items():
            print(f'  {k:28s} a_only {v["a_only"]:4d}  b_only {v["b_only"]:4d}  p {v["p"]:.2g}')
        print('Predicting union evasion of the original RF (pooled AUC):',
              {k: (round(v['union'], 3) if isinstance(v, dict) and v.get('union') is not None else v)
               for k, v in pooled.items() if k.startswith('auc')})
        if 'union_R_minus_margin' in pooled:
            print('  R - margin', pooled['union_R_minus_margin'], '\n  R - dist', pooled['union_R_minus_dist'])
        print('  union evasion by R tercile (low->high):', [round(x, 3) for x in pooled['union_by_R_tercile']])
    (base / 'summary.json').write_text(json.dumps(out, indent=1))
    print('\nsaved', base / 'summary.json')


if __name__ == '__main__':
    main()
