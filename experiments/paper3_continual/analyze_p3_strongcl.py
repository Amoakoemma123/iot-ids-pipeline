"""Paper 3 rework: per-run summary of the strong-CL runs (run_p3_strongcl.py) for compute_values.py.

For every run in results_p3final/<ds>/strongcl/<name>_o<order>_s<seed>.json (+ .npz with per-record attack scores):
  final macro-F1 over the classes seen (from the stored confusion matrix), class- and detection-level retention per
  task after the last task (as analyze_cl_v2.metrics), benign FPR per stage, and - semantic order only, as
  run_p3_fixed_fpr.py - recall of the seen attack classes at a 1% and 5% benign FPR with the threshold set on the
  current task's benign validation records ('cur'; op_point of run_p3_fixed_fpr.py, unchanged) and the argmax point.

Run from `Papers pipeline/`:  python -m experiments.paper3_continual.analyze_p3_strongcl
Output: results_p3final/strongcl_summary.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.paper3_continual import run_cl_v2 as R  # noqa: E402
from experiments.paper3_continual.run_p3_fixed_fpr import ALPHAS, op_point  # noqa: E402

OUT = R.OUT_FINAL / 'strongcl_summary.json'


def macro_f1_seen(cm, seen):
    f = []
    for i in seen:
        tp, p, r = cm[i, i], cm[:, i].sum(), cm[i, :].sum()
        f.append(0.0 if tp == 0 else 2 * tp / (p + r))
    return float(np.mean(f))


def summarise(r, z, D, T):
    cls = r['classes']; nrm = cls.index('normal')
    tasks = [[cls.index(c) for c in t if c != 'normal'] for t in r['tasks']]
    out = dict(strategy=r['strategy'], order=r['order'], seed=r['seed'], stages=[])
    for t, st in enumerate(r['stages']):
        cm = np.array(st['cm'], float)
        rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
        det = 1 - cm[:, nrm] / np.maximum(cm.sum(1), 1)
        row = dict(task=t, macro_f1=macro_f1_seen(cm, st['seen']), fpr=float(det[nrm]),
                   R=[float(np.mean(rec[cj])) for cj in tasks[:t + 1]],
                   Rd=[float(np.average(det[cj], weights=cm[cj].sum(1))) for cj in tasks[:t + 1]])
        if z is not None and r['order'] == 0:
            seen = st['seen']; att_seen = [c for c in seen if c != nrm]
            yte, yva = z['yte'].astype(int), z['yva'].astype(int)
            ben_cur = T[t]['va'][yva[T[t]['va']] == nrm]
            row['argmax_recall_seen'] = float(1 - cm[att_seen, nrm].sum() / cm[att_seen].sum())
            for a in ALPHAS:
                row[f'cur_{int(round(100 * a))}pct'] = op_point(z['score_va'][t][ben_cur], z['score_te'][t], yte, nrm,
                                                                seen, a)
        out['stages'].append(row)
    for k in ('er2000_cm_matches_stored', 'params', 'model'):
        if k in r:
            out[k] = r[k]
    if 'gamma' in r['stages'][-1]:
        out['wa_gamma'] = [s.get('gamma') for s in r['stages']]
    return out


def main():
    res = {}
    for ds in R.DATASETS:
        d = R.OUT_FINAL / ds / 'strongcl'
        if not d.exists():
            continue
        D = R.load(ds)
        Tcache = {}
        runs = []
        for f in sorted(d.glob('*_o*_s*.json')):
            r = json.loads(f.read_text())
            o = r['order']
            if o not in Tcache:
                Tcache[o] = R.build_tasks(D, R.task_order(D, o), o)
            assert [[D['classes'][c] for c in t['classes']] for t in Tcache[o]] == r['tasks'], f
            npz = f.with_suffix('.npz')
            z = np.load(npz) if npz.exists() else None
            runs.append(summarise(r, z, D, Tcache[o]))
        res[ds] = runs
        print(ds, len(runs), 'runs', flush=True)
    OUT.write_text(json.dumps(dict(source='analyze_p3_strongcl.py', runs=res), indent=1))
    print('wrote', OUT)


if __name__ == '__main__':
    main()
