"""
figures_p4v3.py — Paper 4 v3 figures, drawn only from results_v3/ (run after the queue and analyze_p4v3.py).
Writes PDF (vector) into <tnsm>/figures/:
  fig_gap.pdf         main  own-traffic gap (local - FedAvg) per site: site partition vs label-matched control (H1/H4)
  figS_bn_rounds.pdf  supp  pooled test macro-F1 per round, FedAvg with GroupNorm vs BatchNorm (site partition, a0.5)
  figS_dp_hist.pdf    supp  log10 per-example gradient norms (no clipping, no noise) with the clipping threshold C = 1
  figS_tuning.pdf     supp  validation macro-F1 (mean of the two tuning seeds) over each algorithm's nine configurations
Missing inputs leave a panel empty with a note; the script never invents data.
Usage: python -m experiments.paper4_federated.figures_p4v3 [--res DIR] [--tnsm DIR]
"""
import argparse, json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE / 'results_v3'
TNSM = HERE.parents[2] / 'Revision_v2' / 'Paper4' / 'tnsm'
VAR = {'TON_IoT': 'blocked', 'N_BaIoT': 'blocked', 'UNSW_NB15': 'random', 'Edge_IIoT': 'blocked'}
NAME = {'TON_IoT': 'TON-IoT', 'N_BaIoT': 'N-BaIoT', 'UNSW_NB15': 'UNSW-NB15', 'Edge_IIoT': 'Edge-IIoTset'}
SITE = {'TON_IoT': 'site', 'N_BaIoT': 'site'}
# Okabe-Ito (colour-blind safe); categorical identity fixed per method across figures
COL = {'fedavg': '#0072B2', 'fedprox': '#E69F00', 'fedadam': '#009E73', 'scaffold': '#CC79A7', 'fedlc': '#D55E00',
       'fedbn': '#56B4E9', 'ditto': '#000000', 'gn': '#0072B2', 'bn': '#D55E00', 'site': '#0072B2', 'lm': '#999999'}
GRID_ORDER = ('fedavg', 'fedbn', 'scaffold', 'fedprox', 'fedadam', 'fedlc', 'ditto')

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'figure.dpi': 150})
NOTES = []
SETTING = {'site': 'site partition', 'a0.5': r'Dirichlet $\alpha=0.5$', 'a0.1': r'Dirichlet $\alpha=0.1$'}


def runs(ds, exp, seeds=range(10)):
    out = {}
    for r in seeds:
        p = RES / ds / VAR[ds] / exp / f'seed{r}.json'
        if p.exists():
            out[r] = json.loads(p.read_text())
    return out


def empty(ax, msg):
    ax.text(0.5, 0.5, msg, ha='center', va='center', transform=ax.transAxes, fontsize=7, color='0.4')
    NOTES.append(msg)


def site_gaps(L, F):
    """Per (site, rep) own-traffic macro-F1 difference local - FedAvg, grouped by site index."""
    g = {}
    for s in sorted(set(L) & set(F)):
        a = [c.get('site', {}) for c in L[s]['per_client']]
        b = F[s]['site_selected']
        for k, (x, y) in enumerate(zip(a, b)):
            if x.get('n', 0) and y.get('n', 0):
                g.setdefault(k, []).append(x['f1'] - y['f1'])
    return g


def fig_gap():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for ax, ds in zip(axes, SITE):
        gs = site_gaps(runs(ds, 'local_site'), runs(ds, 'fedavg_site'))
        gl = site_gaps(runs(ds, 'local_lm'), runs(ds, 'fedavg_lm'))
        if not gs:
            empty(ax, f'{NAME[ds]}: no main runs yet'); ax.set_title(NAME[ds]); continue
        ks = sorted(set(gs) | set(gl))
        for j, (g, key, lab) in enumerate(((gs, 'site', 'site partition'), (gl, 'lm', 'label-matched control'))):
            x = np.arange(len(ks)) + (j - 0.5) * 0.3
            for xi, k in zip(x, ks):
                v = np.asarray(g.get(k, []))
                if len(v):
                    ax.scatter(np.full(len(v), xi), v, s=6, color=COL[key], alpha=0.35, linewidths=0)
                    ax.plot([xi - 0.1, xi + 0.1], [v.mean()] * 2, color=COL[key], lw=1.6)
            ax.plot([], [], color=COL[key], lw=1.6, label=lab)
        ax.axhline(0, color='0.3', lw=0.6)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([f'C{k + 1}' if ds == 'TON_IoT' else f'D{k + 1}' for k in ks])
        ax.set_xlabel('client (host group)' if ds == 'TON_IoT' else 'device')
        ax.set_ylabel('own macro-F1: local $-$ FedAvg')
        ax.set_title(NAME[ds])
    axes[0].legend(frameon=False, loc='best')
    fig.tight_layout()
    return fig


def fig_bn():
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.0), sharex=True)
    for i, ds in enumerate(SITE):
        for j, sname in enumerate(('site', 'a0.5')):
            ax = axes[i, j]
            any_ = False
            for norm, exp in (('gn', f'fedavg_{sname}'), ('bn', f'fedavg_{sname}_bn')):
                rr = runs(ds, exp, range(5))
                H = [[h['test_f1'] for h in r['history']] for r in rr.values() if r.get('history')]
                if not H:
                    continue
                n = min(map(len, H)); H = np.array([h[:n] for h in H])
                x = np.arange(1, n + 1)
                for h in H:
                    ax.plot(x, h, color=COL[norm], lw=0.5, alpha=0.35)
                ax.plot(x, H.mean(0), color=COL[norm], lw=1.4, label={'gn': 'GroupNorm', 'bn': 'BatchNorm'}[norm])
                any_ = True
            if not any_:
                empty(ax, f'{NAME[ds]} {sname}: no runs yet')
            ax.set_title(NAME[ds] + ', ' + SETTING[sname])
            ax.set_ylabel('pooled test macro-F1')
            if i == 1:
                ax.set_xlabel('round')
    axes[0, 0].legend(frameon=False, loc='lower right')
    fig.tight_layout()
    return fig


def fig_dp():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for ax, ds in zip(axes, ('TON_IoT', 'UNSW_NB15')):
        drawn = False
        for sname, ls in (('a0.5', '-'), ('site', '--'), ('a0.1', ':')):
            rr = runs(ds, f'dp_{sname}_noclip', range(5))
            hs = [np.asarray(r['dp_diag']['log10_norm_hist'], float) for r in rr.values() if r.get('dp_diag')]
            if not hs:
                continue
            lo, hi = next(iter(rr.values()))['dp_diag']['hist_range']
            h = np.sum(hs, 0); h = h / h.sum()
            edges = np.linspace(lo, hi, len(h) + 1)
            ax.stairs(h, edges, color=COL['fedavg'], ls=ls, lw=1.1,
                      label=SETTING[sname])
            drawn = True
        if drawn:
            ax.axvline(0.0, color=COL['fedlc'], lw=1.0)
            ax.text(0.05, 0.95, 'clip $C=1$', transform=ax.get_xaxis_transform(), color=COL['fedlc'], va='top', fontsize=7)
            ax.legend(frameon=False, loc='upper left', fontsize=6)
        else:
            empty(ax, f'{NAME[ds]}: no DP runs yet')
        ax.set_xlabel(r'$\log_{10}$ per-example gradient norm')
        ax.set_ylabel('share of examples')
        ax.set_title(NAME[ds])
    fig.tight_layout()
    return fig


def fig_tuning():
    tuned = {ds: json.loads((RES / ds / VAR[ds] / 'tuned.json').read_text())
             for ds in VAR if (RES / ds / VAR[ds] / 'tuned.json').exists()}
    panels = [(ds, s) for ds in VAR for s in (tuned.get(ds) or {'a0.5': {}})]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.0, 1.5 * len(panels) + 0.4), squeeze=False)
    for ax, (ds, sname) in zip(axes[:, 0], panels):
        T = tuned.get(ds, {}).get(sname, {})
        if not T:
            empty(ax, f'{NAME[ds]} {sname}: tuning not finished')
        x0 = 0
        ticks, labels = [], []
        for algo in GRID_ORDER:
            sc = T.get(algo, {}).get('all')
            if not sc:
                continue
            ks = list(sc)
            x = x0 + np.arange(len(ks))
            # one-parameter grids (lr) are ordered, so a line is meaningful; 3x3 grids (lr x own parameter) are not
            ax.plot(x, [sc[k] for k in ks], 'o-' if algo in ('fedavg', 'fedbn', 'scaffold') else 'o', color=COL[algo], ms=2.5, lw=0.9)
            best = ks.index(max(ks, key=sc.get))
            ax.plot(x[best], sc[ks[best]], 'o', mfc='none', mec=COL[algo], ms=6, mew=1.0)
            ticks.append(x0 + (len(ks) - 1) / 2)
            labels.append({'fedavg': 'FedAvg', 'fedbn': 'FedBN', 'scaffold': 'SCAFFOLD', 'fedprox': 'FedProx', 'fedadam': 'FedAdam',
                           'fedlc': 'FedLC', 'ditto': 'Ditto'}.get(algo, algo))
            x0 += len(ks) + 1
        ax.set_xticks(ticks); ax.set_xticklabels(labels)
        ax.set_ylabel('val. macro-F1')
        ax.set_title(NAME[ds] + ', ' + SETTING.get(sname, sname), loc='left')
    fig.tight_layout()
    return fig


def main():
    global RES, TNSM
    ap = argparse.ArgumentParser()
    ap.add_argument('--res'); ap.add_argument('--tnsm')
    a = ap.parse_args()
    if a.res:
        RES = Path(a.res)
    if a.tnsm:
        TNSM = Path(a.tnsm)
    out = TNSM / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    for name, f in (('fig_gap', fig_gap), ('figS_bn_rounds', fig_bn), ('figS_dp_hist', fig_dp), ('figS_tuning', fig_tuning)):
        fig = f()
        fig.savefig(out / f'{name}.pdf', bbox_inches='tight')
        plt.close(fig)
        print('wrote', out / f'{name}.pdf')
    if NOTES:
        print('empty panels:', len(NOTES))


if __name__ == '__main__':
    main()
