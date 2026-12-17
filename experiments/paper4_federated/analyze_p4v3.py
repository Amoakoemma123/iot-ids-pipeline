"""
analyze_p4v3.py — Paper 4 v3 analysis: reads results_v3/, runs the pre-declared primary family (REWORK_V3_PLAN.md) and the
secondary summaries, writes
  results_v3/summary.json                       every number, keyed
  <tnsm>/tables/macros.tex                      \\val{Key} macros for the manuscript
  <tnsm>/tables/{protocol,skew,main,...}.tex    table bodies (tabular)
Works on partial results (missing runs are skipped and listed in summary['missing']).

Primary family (declared 2026-12-13 before any v3 run; Holm over all of them):
  H1  local-only vs FedAvg, own-traffic macro-F1, pairs (site, rep), Wilcoxon signed-rank          TON, N-BaIoT
  H2  FedBN / Ditto / FedAvg+1-epoch FT vs local-only, own traffic, TOST margin 0.02, pairs as H1   TON, N-BaIoT
  H3  FedProx / FedAdam / SCAFFOLD / FedLC vs FedAvg, pooled macro-F1, pairs over reps, TOST 0.02   TON, N-BaIoT x {a0.5, site}
  H4  own-traffic gap (local - FedAvg) under the site partition vs its label-matched control, Wilcoxon  TON, N-BaIoT
TOST: two one-sided paired t-tests on the differences (equivalence if both reject); p_TOST = max of the two.

Usage: python -m experiments.paper4_federated.analyze_p4v3 [--tnsm <dir>]
"""
import argparse, json, math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
RES = HERE / 'results_v3'
ROOT = HERE.parents[1]
TNSM = ROOT.parent / 'Revision_v2' / 'Paper4' / 'tnsm'
MARGIN = 0.02
SEEDS = range(10)
DS_SITE = {'TON_IoT': 'TON', 'N_BaIoT': 'NB'}
DS_NAME = {'TON': 'TON-IoT', 'NB': 'N-BaIoT'}
DS_ALL = {'TON_IoT': 'TON', 'N_BaIoT': 'NB', 'UNSW_NB15': 'UN', 'Edge_IIoT': 'ED'}
VAR = {'TON_IoT': 'blocked', 'N_BaIoT': 'blocked', 'UNSW_NB15': 'random', 'Edge_IIoT': 'blocked'}
S, MISSING = {}, []


# ── helpers ──────────────────────────────────────────────────────────────────

def load(ds, exp, seed, variant=None):
    p = RES / ds / (variant or VAR[ds]) / exp / f'seed{seed}.json'
    if not p.exists():
        MISSING.append(str(p.relative_to(RES)))
        return None
    return json.loads(p.read_text())


def runs(ds, exp, seeds=SEEDS, variant=None):
    out = {}
    for r in seeds:
        x = load(ds, exp, r, variant)
        if x is not None:
            out[r] = x
    return out


def ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return dict(n=0, mean=None, lo=None, hi=None)
    m = float(v.mean())
    if len(v) < 2:
        return dict(n=1, mean=m, lo=None, hi=None)
    h = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))
    return dict(n=int(len(v)), mean=m, lo=m - h, hi=m + h)


def tost(d, margin=MARGIN):
    d = np.asarray(d, float)
    n = len(d)
    if n < 3:
        return dict(n=n, mean=float(d.mean()) if n else None, p_tost=None)
    m, se = d.mean(), d.std(ddof=1) / math.sqrt(n)
    if se == 0:
        se = 1e-12
    p_lo = 1 - stats.t.cdf((m + margin) / se, n - 1)       # H0: diff <= -margin
    p_hi = stats.t.cdf((m - margin) / se, n - 1)           # H0: diff >= +margin
    t90 = stats.t.ppf(0.95, n - 1) * se
    return dict(n=n, mean=float(m), ci90=[float(m - t90), float(m + t90)], p_tost=float(max(p_lo, p_hi)),
                p_diff=float(stats.ttest_1samp(d, 0).pvalue))


def wilcoxon(d):
    d = np.asarray(d, float)
    if len(d) < 5 or np.all(d == 0):
        return dict(n=int(len(d)), mean=float(d.mean()) if len(d) else None, p=None)
    w = stats.wilcoxon(d)
    return dict(n=int(len(d)), mean=float(d.mean()), median=float(np.median(d)), p=float(w.pvalue),
                n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()), ci=ci(d))


def holm(ps):
    keys = [k for k, p in ps.items() if p is not None]
    order = sorted(keys, key=lambda k: ps[k])
    adj, run = {}, 0.0
    m = len(order)
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        adj[k] = run
    return adj


def f3(x, nd=3):
    return '--' if x is None else f'{x:.{nd}f}'


def fci(c, nd=3):
    if c['mean'] is None:
        return '--'
    if c['lo'] is None:
        return f3(c['mean'], nd)
    return f"{c['mean']:.{nd}f} [{c['lo']:.{nd}f}, {c['hi']:.{nd}f}]"


# ── per-run extractors ──────────────────────────────────────────────────────

def pooled_f1(r):
    if r is None:
        return None
    if 'per_client' in r:                       # local-only: mean over clients
        return float(np.mean([c['test_f1_selected'] for c in r['per_client']]))
    return r.get('test_f1_selected')


def own(r, kind, key='f1'):
    """Per-site own-traffic metric list for one run (None where a site has no test traffic)."""
    if r is None:
        return None
    if kind == 'local':
        return [c.get('site', {}).get(key) if c.get('site', {}).get('n', 0) else None for c in r['per_client']]
    if kind == 'global':
        return [s.get(key) if s.get('n', 0) else None for s in r['site_selected']]
    if kind == 'personal':
        return [p['site'].get(key) if p['site'].get('n', 0) else None for p in r['personal_selected']]
    if kind.startswith('ft'):
        e = kind[2:]
        return [f[e]['site'].get(key) if f[e]['site'].get('n', 0) else None for f in r['finetune']]
    raise ValueError(kind)


def paired_sites(ra, ka, rb, kb, key='f1'):
    """Differences a - b over (site, rep) for runs keyed by seed."""
    d = []
    for s in sorted(set(ra) & set(rb)):
        a, b = own(ra[s], ka, key), own(rb[s], kb, key)
        for x, y in zip(a, b):
            if x is not None and y is not None:
                d.append(x - y)
    return d


def site_diffs(ra, ka, rb, kb, key='f1'):
    """Differences a - b keyed by (rep, site index); sites missing in either run are left out."""
    d = {}
    for s in sorted(set(ra) & set(rb)):
        for i, (x, y) in enumerate(zip(own(ra[s], ka, key), own(rb[s], kb, key))):
            if x is not None and y is not None:
                d[(s, i)] = x - y
    return d


def rep_level(d):
    """Secondary check for site-level pairing: mean difference per repetition, then a test over repetitions."""
    by = {}
    for (s, _), v in d.items():
        by.setdefault(s, []).append(v)
    m = [float(np.mean(v)) for v in by.values()]
    w = wilcoxon(m) if len(m) >= 5 else dict(n=len(m), p=None)
    return dict(n_reps=len(m), ci=ci(m), p=w.get('p'), n_pos=int(sum(x > 0 for x in m)))


def own_mean(rr, kind, key='f1'):
    """Per-rep mean over sites -> CI over reps."""
    v = []
    for r in rr.values():
        o = [x for x in own(r, kind, key) if x is not None]
        if o:
            v.append(float(np.mean(o)))
    return ci(v)


# ── sections ────────────────────────────────────────────────────────────────

def protocol():
    """Duplicated test records under v2 (pooled MI+RFECV features), v3 (federated MI rule) and all features."""
    import joblib
    import pandas as pd
    out = {}
    rows = []
    for ds, variant in (('TON_IoT', 'blocked'), ('TON_IoT', 'random'), ('TON_IoT', 'blocked_noports'), ('UNSW_NB15', 'random'),
                        ('N_BaIoT', 'blocked'), ('N_BaIoT', 'random'), ('Edge_IIoT', 'blocked')):
        p = RES / '_data' / f'{ds}__{variant}.npz'
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=True)
        meta = json.loads(str(z['meta_json']))
        X, y, tr, te0 = z['X'], z['y'], z['tr'], z['te0']
        feats = meta['features']

        def dup_share(cols):
            Z = np.ascontiguousarray(X[:, cols])
            h = pd.util.hash_pandas_object(pd.DataFrame(Z), index=False).values
            seen = {}
            for k, c in zip(h[tr], y[tr]):
                seen.setdefault(k, set()).add(int(c))
            hit = np.array([k in seen for k in h[te0]])
            conf = np.array([k in seen and seen[k] != {int(c)} for k, c in zip(h[te0], y[te0])])
            return float(hit.mean()), float(conf.mean()), int(conf.sum())
        rec = dict(n_test_before=int(len(te0)))
        rec['all'] = dup_share(list(range(len(feats))))
        v3 = [feats.index(f) for f in meta['info']['pooled_rule_features']]
        rec['v3'] = dup_share(v3); rec['v3_n_features'] = len(v3)
        if ds in ('TON_IoT', 'UNSW_NB15'):
            pipe = joblib.load(ROOT / 'experiments' / 'baseline' / 'results' / ds / 'pipeline.pkl')
            v2 = [feats.index(f) for f in pipe.selected_features_ if f in feats]
            rec['v2'] = dup_share(v2); rec['v2_n_features'] = len(v2)
        out[f'{ds}/{variant}'] = rec
        name = {'TON_IoT': 'TON-IoT', 'UNSW_NB15': 'UNSW-NB15', 'N_BaIoT': 'N-BaIoT', 'Edge_IIoT': 'Edge-IIoTset'}[ds]
        vn = variant.replace('blocked_noports', 'blocked, no ports')
        pc = lambda t: '--' if t is None else f'{100 * t[0]:.1f}'
        rows.append(f"{name} ({vn}) & {rec.get('v2_n_features', '--')} & {pc(rec.get('v2'))} & {rec['v3_n_features']} & "
                    f"{pc(rec['v3'])} & {pc(rec['all'])} \\\\")
    S['protocol'] = out
    tab('protocol', r'\begin{tabular}{lrrrrr}\toprule' '\n'
        r'Dataset (split) & \multicolumn{2}{c}{v2 rule} & \multicolumn{2}{c}{v3 rule} & all \\' '\n'
        r' & feat. & dup.\,\% & feat. & dup.\,\% & dup.\,\% \\\midrule' '\n' + '\n'.join(rows) + '\n' r'\bottomrule\end{tabular}')
    for k, v in out.items():
        tag = DS_ALL[k.split('/')[0]] + k.split('/')[1].replace('_', '').replace('.', '')
        mac(f'{tag}dupVthree', f"{100 * v['v3'][0]:.1f}"); mac(f'{tag}dupAll', f"{100 * v['all'][0]:.1f}")
        mac(f'{tag}nfVthree', str(v['v3_n_features']))
        if 'v2' in v:
            mac(f'{tag}nfVtwo', str(v['v2_n_features']))
            mac(f'{tag}dupVtwo', f"{100 * v['v2'][0]:.1f}"); mac(f'{tag}conflVtwo', str(v['v2'][2]))
    # dataset facts
    for ds, variant in VAR.items():
        p = RES / '_data' / f'{ds}__{variant}.npz'
        if p.exists():
            z = np.load(p, allow_pickle=True)
            t = DS_ALL[ds]
            mac(f'{t}nTrain', f"{len(z['tr']):,}"); mac(f'{t}nVal', f"{len(z['va']):,}"); mac(f'{t}nTest', f"{len(z['te']):,}")
    fr = RES / '_data' / 'nbaiot_file_rows.json'
    if fr.exists():
        r = json.loads(fr.read_text()); tot = sum(r.values())
        fl = sum(v for k, v in r.items() if k.endswith(('gafgyt_tcp', 'gafgyt_udp')))
        mac('NBfloodShare', f'{100 * fl / tot:.1f}')
    pool = RES / '_data' / 'nbaiot_pool.npz'
    if pool.exists():
        z = np.load(pool, allow_pickle=True)
        fl = np.isin(z['lab'], ['gafgyt_tcp', 'gafgyt_udp'])
        h = pd.util.hash_pandas_object(pd.DataFrame(z['X'][fl]), index=False).values
        mac('NBfloodDistinct', str(len(set(h.tolist()))))
    ep = RES / '_data' / 'edge_profile.json'
    if ep.exists():
        prof = json.loads(ep.read_text())
        mac('EDrowsTotal', f"{sum(v['rows'] for v in prof.values()):,}")
        # host structure per capture: flows touching 192.168.0.128 (lower bound: listed top pairs only)
        H = '192.168.0.128'
        rows_e, att, att_h, ben_h = [], 0, 0, []
        for f, v in prof.items():
            lab = list(v['labels'])[0]
            # share of flows with H as source or destination (top-8 source/destination counts; H is always among them
            # where it matters). Self-flows H>H would count twice, hence min(1, .).
            sh = min(1.0, (dict(v['top_src']).get(H, 0) + dict(v['top_dst']).get(H, 0)) / v['rows'])
            top = v['top_pairs'][0][0].replace('>', r'$\to$')
            if lab != 'Normal':
                att += 1; att_h += sh > 0.5
            elif sh > 0.05:
                ben_h.append((f, sh))
            rows_e.append(f"{f.replace('_attack.csv', '').replace('.csv', '').replace('_', ' ')} & {lab.replace('_', ' ')} & "
                          f"{v['rows']:,} & {v['n_src']:,} & {top} & {100 * sh:.0f} \\\\")
        S['edge_hosts'] = dict(attack_files=att, attack_files_with_h=att_h, benign_with_h=ben_h)
        mac('EDattFiles', str(att)); mac('EDattFilesH', str(att_h)); mac('EDbenFiles', str(len(prof) - att))
        mac('EDbenH', str(len(ben_h)))
        ben_h.sort(key=lambda t: -t[1])
        if ben_h:
            mac('EDbenHname', ben_h[0][0].replace('.csv', '').replace('_', ' ')); mac('EDbenHshare', f'{100 * ben_h[0][1]:.0f}')
        tab('edgehosts', r'\begin{tabular}{llrrlr}\toprule' '\n'
            r'Capture & Class & rows & sources & largest host pair & \% with .0.128 \\\midrule' '\n' + '\n'.join(rows_e)
            + '\n' r'\bottomrule\end{tabular}')
    z = RES / '_data' / 'Edge_IIoT__blocked.npz'
    if z.exists():
        info = json.loads(str(np.load(z, allow_pickle=True)['meta_json']))['info']
        mac('EDdupShare', f"{100 * info['n_exact_dup'] / info['n_sampled']:.0f}")


def ton_graph():
    """Share of TON-IoT flows in the largest connected component of the source-destination graph."""
    import pandas as pd
    from experiments.baseline.config import DATASETS
    df = pd.read_csv(DATASETS['TON_IoT'][0], usecols=['src_ip', 'dst_ip'], low_memory=False)
    ips = {ip: i for i, ip in enumerate(pd.unique(pd.concat([df.src_ip, df.dst_ip])))}
    par = list(range(len(ips)))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for s, d in set(zip(df.src_ip.map(ips), df.dst_ip.map(ips))):
        a, b = f(s), f(d)
        if a != b:
            par[a] = b
    comp = pd.Series([f(i) for i in df.dst_ip.map(ips)])
    share = float(comp.value_counts(normalize=True).iloc[0])
    S['ton_graph'] = dict(components=int(comp.nunique()), giant_share=share)
    mac('TONgiantShare', f'{100 * share:.1f}')


def skew():
    out, rows = {}, []
    for ds in DS_ALL:
        st = runs(ds, 'stats', range(3))
        if not st:
            continue
        d = {}
        for part in ('dir0.5', 'dir0.1', 'host', 'device', 'lm_host', 'lm_device', 'src'):
            vals = [r[part] for r in st.values() if part in r]
            if not vals:
                continue
            probe = [np.mean([x['bal_acc'] for x in v['client_probe']]) for v in vals if v['client_probe']]
            chance = [np.mean([1 / x['k'] for x in v['client_probe']]) for v in vals if v['client_probe']]
            d[part] = dict(js=float(np.mean([v['mean_js'] for v in vals])), tv=float(np.mean([v['mean_tv'] for v in vals])),
                           top2=float(np.mean([v['mean_top2'] for v in vals])), probe=float(np.mean(probe)) if probe else None,
                           chance=float(np.mean(chance)) if chance else None)
            name = {'dir0.5': r'Dirichlet $\alpha=0.5$', 'dir0.1': r'Dirichlet $\alpha=0.1$', 'host': 'hosts', 'device': 'devices',
                    'lm_host': 'label-matched (hosts)', 'lm_device': 'label-matched (devices)', 'src': 'sources'}[part]
            rows.append(f"{DS_ALL[ds]} & {name} & {f3(d[part]['js'])} & {f3(d[part]['top2'], 2)} & "
                        f"{f3(d[part]['probe'], 2)} ({f3(d[part]['chance'], 2)}) \\\\")
        t = DS_ALL[ds]
        site = {'TON_IoT': 'host', 'N_BaIoT': 'device'}.get(ds)
        if site and site in d:
            mac(f'{t}jsSite', f3(d[site]['js'])); mac(f'{t}probeSite', f3(d[site]['probe'], 2)); mac(f'{t}chanceSite', f3(d[site]['chance'], 2))
        if 'dir0.5' in d:
            mac(f'{t}jsDir', f3(d['dir0.5']['js']))
        if ds == 'TON_IoT':
            ho = [r['host_overlap']['share_campaigns_multi_client'] for r in st.values() if 'host_overlap' in r]
            if ho:
                d['campaign_multi'] = float(np.mean(ho)); mac('TONcampMulti', f'{100 * np.mean(ho):.0f}')
        out[ds] = d
    S['skew'] = out
    tab('skew', r'\begin{tabular}{llrrr}\toprule' '\n' r'Data & Partition & JS & top-2 & probe (chance) \\\midrule' '\n'
        + '\n'.join(rows) + '\n' r'\bottomrule\end{tabular}')


def main_results():
    """Pooled and own-traffic scores, primary tests."""
    out, ps, rows = {}, {}, []
    for ds, t in DS_SITE.items():
        R = {e: runs(ds, e) for e in ('central', 'local_site', 'fedavg_site', 'fedprox_site', 'fedadam_site', 'scaffold_site',
                                      'fedlc_site', 'fedbn_site', 'ditto_site', 'local_lm', 'fedavg_lm', 'local_a0.5',
                                      'fedavg_a0.5', 'fedprox_a0.5', 'fedadam_a0.5', 'scaffold_a0.5', 'fedlc_a0.5')}
        d = {}
        # descriptive table rows
        spec = [('Centralised', 'central', 'global'), ('Local only', 'local_site', 'local'), ('FedAvg', 'fedavg_site', 'global'),
                ('FedAvg + FT (1 ep.)', 'fedavg_site', 'ft1'), ('FedBN', 'fedbn_site', 'personal'), ('Ditto', 'ditto_site', 'personal'),
                ('FedProx', 'fedprox_site', 'global'), ('FedAdam', 'fedadam_site', 'global'), ('SCAFFOLD', 'scaffold_site', 'global'),
                ('FedLC', 'fedlc_site', 'global')]
        for label, e, kind in spec:
            rr = R[e]
            if not rr:
                continue
            if kind == 'personal':
                pooled = ci([np.mean([p['pooled']['f1'] for p in r['personal_selected']]) for r in rr.values()])
            elif kind == 'ft1':
                pooled = ci([np.mean([f['1']['test_f1'] for f in r['finetune']]) for r in rr.values()])
            else:
                pooled = ci([pooled_f1(r) for r in rr.values()])
            o = own_mean(rr, kind); od = own_mean(rr, kind, 'attack_detection'); of = own_mean(rr, kind, 'benign_fpr')
            d[label] = dict(pooled=pooled, own_f1=o, own_det=od, own_fpr=of, n=len(rr))
            rows.append(f"{t} & {label} & {fci(pooled)} & {fci(o)} & {f3(od['mean'])} & {f3(of['mean'])} \\\\")
        # H1
        g1 = site_diffs(R['local_site'], 'local', R['fedavg_site'], 'global')
        h1 = wilcoxon(list(g1.values())); h1['rep_level'] = rep_level(g1)
        d['H1'] = h1; ps[f'H1_{t}'] = h1.get('p')
        # H2
        for name, e, kind in (('FedBN', 'fedbn_site', 'personal'), ('Ditto', 'ditto_site', 'personal'), ('FT1', 'fedavg_site', 'ft1')):
            r = tost(paired_sites(R[e], kind, R['local_site'], 'local'))
            d[f'H2_{name}'] = r; ps[f'H2_{name}_{t}'] = r.get('p_tost')
        # H3
        for setting in ('a0.5', 'site'):
            for algo in ('fedprox', 'fedadam', 'scaffold', 'fedlc'):
                A, B = R[f'{algo}_{setting}'], R[f'fedavg_{setting}']
                dd = [pooled_f1(A[s]) - pooled_f1(B[s]) for s in sorted(set(A) & set(B))]
                r = tost(dd); d[f'H3_{algo}_{setting}'] = r; ps[f'H3_{algo}_{setting}_{t}'] = r.get('p_tost')
        # H4
        # paired by (rep, site): label-matched client k keeps site k's validation/test traffic
        g_site = site_diffs(R['local_site'], 'local', R['fedavg_site'], 'global')
        g_lm = site_diffs(R['local_lm'], 'local', R['fedavg_lm'], 'global')
        keys = sorted(set(g_site) & set(g_lm))
        dd = {k: g_site[k] - g_lm[k] for k in keys}
        h4 = wilcoxon(list(dd.values())) if keys else dict(n=0, p=None)
        h4['rep_level'] = rep_level(dd) if keys else None
        h4['n_unpaired'] = len(set(g_site) ^ set(g_lm))
        h4['gap_site'] = ci(list(g_site.values())); h4['gap_lm'] = ci(list(g_lm.values()))
        d['H4'] = h4; ps[f'H4_{t}'] = h4.get('p')
        out[ds] = d
    adj = holm(ps)
    S['primary'] = dict(p_raw=ps, p_holm=adj, n_tests=len([p for p in ps.values() if p is not None]), margin=MARGIN)
    S['main'] = out
    mac('NprimaryTests', str(sum(1 for _ in ps)))
    for k, v in adj.items():
        mac('p' + k.replace('_', '').replace('.', ''), f'={v:.3f}' if v >= 0.001 else '<0.001')   # relation included: $p\\val{..}$
    for ds, t in DS_SITE.items():
        d = out.get(ds, {})
        for h in ('H1', 'H4'):
            rl = (d.get(h) or {}).get('rep_level')
            if rl and rl.get('p') is not None:
                nm = {'H1': 'HOne', 'H4': 'HFour'}[h]
                mac(f'{t}{nm}RepP', f"={rl['p']:.3f}" if rl['p'] >= 0.001 else '<0.001')
                mac(f'{t}{nm}RepPos', str(rl['n_pos'])); mac(f'{t}{nm}RepN', str(rl['n_reps']))
        if d.get('H1', {}).get('mean') is not None:
            mac(f'{t}HOneGap', f"{d['H1']['mean']:.3f}"); mac(f'{t}HOnePos', str(d['H1'].get('n_pos')))
            mac(f'{t}HOneN', str(d['H1']['n']))
        if d.get('H4', {}).get('gap_lm', {}).get('mean') is not None:
            mac(f'{t}gapSite', f"{d['H4']['gap_site']['mean']:.3f}"); mac(f'{t}gapLM', f"{d['H4']['gap_lm']['mean']:.3f}")
    tab('main', r'\begin{tabular}{llllrr}\toprule' '\n'
        r'Data & Method & pooled macro-F1 & own macro-F1 & own det. & own FPR \\\midrule' '\n' + '\n'.join(rows) + '\n' r'\bottomrule\end{tabular}')


def pooled_only():
    """UNSW-NB15 and Edge-IIoTset: pooled comparisons (secondary)."""
    out, rows = {}, []
    for ds in ('UNSW_NB15', 'Edge_IIoT'):
        t = DS_ALL[ds]
        d = {}
        exps = ['central'] + [f'{a}_{s}' for s in ('a0.5', 'a0.1') for a in ('local', 'fedavg', 'fedprox', 'fedadam', 'scaffold', 'fedlc')]
        for e in exps:
            rr = runs(ds, e)
            if rr:
                d[e] = ci([pooled_f1(r) for r in rr.values()])
                rows.append(f"{t} & {e.replace('_', ' ')} & {fci(d[e])} \\\\")
        for s in ('a0.5', 'a0.1'):
            for algo in ('fedprox', 'fedadam', 'scaffold', 'fedlc'):
                A, B = runs(ds, f'{algo}_{s}'), runs(ds, f'fedavg_{s}')
                dd = [pooled_f1(A[k]) - pooled_f1(B[k]) for k in sorted(set(A) & set(B))]
                if dd:
                    d[f'tost_{algo}_{s}'] = tost(dd)
        out[ds] = d
    S['pooled_only'] = out
    tab('pooled', r'\begin{tabular}{lll}\toprule' '\n' r'Data & Method & pooled macro-F1 \\\midrule' '\n' + '\n'.join(rows) + '\n' r'\bottomrule\end{tabular}')


def secondary():
    out = {}
    # tuned values
    tv = {}
    for ds in DS_ALL:
        p = RES / ds / VAR[ds] / 'tuned.json'
        if p.exists():
            T = json.loads(p.read_text())
            tv[ds] = {s: {a: {k: v for k, v in d.items() if k != 'all'} for a, d in x.items()} for s, x in T.items()}
    out['tuned'] = tv
    # grid-edge selections: drop to the inward neighbour along each edge parameter (plateau if < 0.01)
    drops = []
    for ds in tv:
        T = json.loads((RES / ds / VAR[ds] / 'tuned.json').read_text())
        for x in T.values():
            for d in x.values():
                if not d.get('edge') or 'all' not in d:
                    continue
                pts = {}
                for k, sc in d['all'].items():
                    kk = json.loads(k)
                    names, vals = ([kk[0]], [kk[1]]) if isinstance(kk[0], str) else (kk[0], kk[1])
                    pts[tuple(vals)] = (names, sc)
                names = next(iter(pts.values()))[0]
                best = tuple(d[n] for n in names)
                for e in d['edge']:
                    i = names.index(e); axis = sorted({p[i] for p in pts}); j = axis.index(best[i])
                    nb = list(best); nb[i] = axis[1] if j == 0 else axis[-2]
                    if tuple(nb) in pts:
                        drops.append(d['score'] - pts[tuple(nb)][1])
    if drops:
        mac('NtunedEdgePlateau', str(sum(x < 0.01 for x in drops))); mac('NtunedEdgeChecks', str(len(drops)))
        mac('TunedEdgeMaxDrop', f'{max(drops):.3f}')
    sel = [d for T in tv.values() for x in T.values() for d in x.values()]
    if sel:
        mac('NtunedSel', str(len(sel))); mac('NtunedEdge', str(sum(bool(d.get('edge')) for d in sel)))
        mac('TunedDatasets', ', '.join({'TON_IoT': 'TON-IoT', 'N_BaIoT': 'N-BaIoT', 'UNSW_NB15': 'UNSW-NB15',
                                         'Edge_IIoT': 'Edge-IIoTset'}[k] for k in tv))
    # own-traffic robustness: variants and source partition
    rob = {}
    for ds, variants in (('TON_IoT', ('random', 'blocked_noports')), ('N_BaIoT', ('random', 'blocked_g0', 'blocked_g0.1', 'blocked_g0.2'))):
        for v in variants:
            L, F = runs(ds, 'local_site', range(5), v), runs(ds, 'fedavg_site', range(5), v)
            if L and F:
                rob[f'{ds}/{v}'] = dict(gap=wilcoxon(paired_sites(L, 'local', F, 'global')),
                                        central=ci([r['test_f1_selected'] for r in runs(ds, 'central', range(5), v).values()]))
    L, F = runs('TON_IoT', 'local_src'), runs('TON_IoT', 'fedavg_src')
    if L and F:
        rob['TON_IoT/src'] = dict(gap=wilcoxon(paired_sites(L, 'local', F, 'global')))
    # per-class degradation without ports (central)
    a, b = runs('TON_IoT', 'central', range(5)), runs('TON_IoT', 'central', range(5), 'blocked_noports')
    if a and b:
        cls = list(next(iter(a.values()))['test_selected_full']['per_class_recall'])
        rob['TON_noports_per_class_recall'] = {c: dict(ports=ci([r['test_selected_full']['per_class_recall'][c] for r in a.values()])['mean'],
                                                       noports=ci([r['test_selected_full']['per_class_recall'][c] for r in b.values()])['mean']) for c in cls}
    out['robust'] = rob
    # models
    mod = {}
    for ds in DS_ALL:
        d = {}
        for e in ('central', 'central_mlp', 'central_perm', 'central_nosel'):
            rr = runs(ds, e, range(5))
            if rr:
                d[e] = ci([r['test_f1_selected'] for r in rr.values()])
        tr = runs(ds, 'trees', range(5))
        if tr:
            d['xgb_central'] = ci([r['xgb_central']['full']['f1'] for r in tr.values()])
            d['rf_central'] = ci([r['rf_central']['full']['f1'] for r in tr.values()])
            if all('xgb_local' in r for r in tr.values()):
                d['xgb_local_own'] = ci([np.mean([x['site']['f1'] for x in r['xgb_local'] if x['site'].get('n')]) for r in tr.values()])
                d['xgb_central_own'] = ci([np.mean([x['f1'] for x in r['xgb_central']['site'] if x.get('n')]) for r in tr.values()])
        for s in ('a0.5', 'site', 'a0.1'):
            for m in ('mlp', 'perm'):
                rr = runs(ds, f'fedavg_{s}_{m}', range(5))
                if rr:
                    d[f'fedavg_{s}_{m}'] = ci([r['test_f1_selected'] for r in rr.values()])
        mod[ds] = d
    out['models'] = mod
    # batch normalisation swing: |test F1(r) - test F1(r-1)| over rounds 26-50
    bn = {}
    for ds in DS_SITE:
        for e in ('fedavg_site_bn', 'fedavg_a0.5_bn', 'fedavg_site', 'fedavg_a0.5'):
            rr = runs(ds, e, range(5))
            if rr:
                sw = [float(np.mean(np.abs(np.diff([h['test_f1'] for h in r['history']][25:])))) for r in rr.values()]
                bn[f'{ds}/{e}'] = ci(sw)
    out['bn_swing'] = bn
    # partial participation
    pp = {}
    for algo in ('fedavg', 'fedprox', 'fedadam', 'scaffold'):
        for C in (0.25, 0.5, 1.0):
            rr = runs('TON_IoT', f'{algo}_N20_C{C:g}_drop0.2', range(5))
            if rr:
                pp[f'{algo}/C{C:g}'] = ci([r['test_f1_selected'] for r in rr.values()])
    out['partial'] = pp
    # DP
    dp = {}
    for ds in ('TON_IoT', 'UNSW_NB15'):
        base = RES / ds / VAR[ds]
        for e in sorted(p.name for p in base.glob('dp_*')) if base.exists() else []:
            rr = runs(ds, e, range(5))
            if rr:
                g = lambda k: [r.get('dp_diag', {}).get(k) for r in rr.values()]
                dp[f'{ds}/{e}'] = dict(f1=ci([r['test_f1_selected'] for r in rr.values()]),
                                       eps=ci([(r.get('dp') or {}).get('epsilon_max') for r in rr.values()]),
                                       frac_clipped=ci(g('frac_clipped')), nsr=ci(g('mean_noise_to_signal')))
    out['dp'] = dp
    S['secondary'] = out


def extra_tables():
    """Supplement tables: per-class own recall, robustness, model family, partial participation, DP."""
    sec = S.get('secondary', {})
    esc = lambda x: str(x).replace('_', r'\_')
    # per-class own-traffic recall: local vs FedAvg vs the remedy closest to local (Ditto on TON-IoT, FedBN on N-BaIoT)
    rows = []
    for ds, t, rem, remname in (('TON_IoT', 'TON', 'ditto_site', 'Ditto'), ('N_BaIoT', 'NB', 'fedbn_site', 'FedBN')):
        L, F, P = runs(ds, 'local_site'), runs(ds, 'fedavg_site'), runs(ds, rem)
        acc = {}
        for r in L.values():
            for c in r['per_client']:
                for k, v in (c.get('site', {}).get('recall') or {}).items():
                    acc.setdefault(k, [[], [], []])[0].append(v)
        for r in F.values():
            for c in r['site_selected']:
                for k, v in (c.get('recall') or {}).items():
                    acc.setdefault(k, [[], [], []])[1].append(v)
        for r in P.values():
            for c in r['personal_selected']:
                for k, v in (c.get('site', {}).get('recall') or {}).items():
                    acc.setdefault(k, [[], [], []])[2].append(v)
        for k in sorted(acc, key=lambda k: (k != 'normal', k)):
            a, b, c = (f3(np.mean(x)) if x else '--' for x in acc[k])
            rows.append(f'{t} & {esc(k)} & {a} & {b} & {c} ({remname}) \\\\')
    if rows:
        tab('perclass', r'\begin{tabular}{llrrl}\toprule' '\n' r'Data & Class & local & FedAvg & remedy \\\midrule' '\n'
            + '\n'.join(rows) + '\n' r'\bottomrule\end{tabular}')
    # robustness
    rob, rows = sec.get('robust', {}), []
    lab = {'TON_IoT/random': ('TON', 'random split'), 'TON_IoT/blocked_noports': ('TON', 'no port fields'),
           'TON_IoT/src': ('TON', 'source-host sites'), 'N_BaIoT/random': ('NB', 'random split'),
           'N_BaIoT/blocked_g0': ('NB', 'buffer 0\\%'), 'N_BaIoT/blocked_g0.1': ('NB', 'buffer 10\\%'),
           'N_BaIoT/blocked_g0.2': ('NB', 'buffer 20\\%')}
    for k, (t, nm) in lab.items():
        r = rob.get(k)
        if r and r['gap'].get('ci'):
            c = r['gap']['ci']; cen = r.get('central', {})
            rows.append(f"{t} & {nm} & {fci(c)} & {r['gap']['n_pos']}/{r['gap']['n']} & "
                        f"{('<0.001' if r['gap']['p'] < 0.001 else f3(r['gap']['p']))} & {f3(cen.get('mean')) if cen else '--'} \\\\")
    if rows:
        tab('robust', r'\begin{tabular}{llllrr}\toprule' '\n' r'Data & Variant & gap [95\% CI] & local better & $p$ & central \\\midrule'
            '\n' + '\n'.join(rows) + '\n' r'\bottomrule\end{tabular}')
    pc = rob.get('TON_noports_per_class_recall')
    if pc:
        tab('noports', r'\begin{tabular}{lrrr}\toprule' '\n' r'Class & with ports & without & change \\\midrule' '\n'
            + '\n'.join(f"{esc(c)} & {f3(v['ports'])} & {f3(v['noports'])} & {v['noports'] - v['ports']:+.3f} \\\\"
                        for c, v in sorted(pc.items(), key=lambda kv: kv[1]['noports'] - kv[1]['ports']))
            + '\n' r'\bottomrule\end{tabular}')
    # model family
    mod, rows = sec.get('models', {}), []
    cols = ('central', 'central_perm', 'central_mlp', 'xgb_central', 'rf_central', 'fedavg_a0.5_mlp', 'fedavg_a0.5_perm',
            'fedavg_site_mlp', 'fedavg_site_perm', 'xgb_local_own', 'xgb_central_own')
    names = ('CNN', 'CNN, permuted', 'MLP', 'XGBoost', 'random forest', 'FedAvg MLP, $\\alpha$=0.5', 'FedAvg perm., $\\alpha$=0.5',
             'FedAvg MLP, sites', 'FedAvg perm., sites', 'XGBoost local, own', 'XGBoost central, own')
    dsn = {'TON_IoT': 'TON', 'N_BaIoT': 'NB', 'UNSW_NB15': 'UN', 'Edge_IIoT': 'ED'}
    for c, nm in zip(cols, names):
        cells = [f3(mod.get(ds, {}).get(c, {}).get('mean')) if mod.get(ds, {}).get(c) else '--' for ds in dsn]
        rows.append(f'{nm} & ' + ' & '.join(cells) + r' \\')
    tab('models', r'\begin{tabular}{lrrrr}\toprule' '\n' r'Model & TON & NB & UN & ED \\\midrule' '\n' + '\n'.join(rows)
        + '\n' r'\bottomrule\end{tabular}')
    # partial participation
    pp = sec.get('partial', {})
    if pp:
        rows = [f"{a} & " + ' & '.join(fci(pp[f'{a}/C{C}']) if f'{a}/C{C}' in pp else '--' for C in ('0.25', '0.5', '1')) + r' \\'
                for a in ('fedavg', 'fedprox', 'fedadam', 'scaffold')]
        rows = [r.replace('fedavg', 'FedAvg').replace('fedprox', 'FedProx').replace('fedadam', 'FedAdam').replace('scaffold', 'SCAFFOLD')
                for r in rows]
        tab('partial', r'\begin{tabular}{llll}\toprule' '\n' r'Algorithm & 25\% & 50\% & 100\% \\\midrule' '\n' + '\n'.join(rows)
            + '\n' r'\bottomrule\end{tabular}')
    # DP
    dp = sec.get('dp', {})
    if dp:
        rows = []
        order = ('noclip', 'sigma0', 'sigma0.2', 'sigma1', 'sigma2.5')
        for k in sorted(dp, key=lambda k: (k.split('/')[0], k.split('/')[1].rsplit('_', 1)[0],
                                           order.index(k.rsplit('_', 1)[1]) if k.rsplit('_', 1)[1] in order else 9)):
            v = dp[k]; ds, e = k.split('/'); part, cfg = e[3:].rsplit('_', 1)
            cfg = {'noclip': 'no clip, no noise', 'sigma0': 'clip only'}.get(cfg, cfg.replace('sigma', '$\\sigma$='))
            part = {'a0.5': '$\\alpha$=0.5', 'a0.1': '$\\alpha$=0.1', 'site': 'hosts'}.get(part, part)
            eps = v['eps']['mean']
            rows.append(f"{dsn[ds]} & {part} & {cfg} & {fci(v['f1'])} & {'--' if eps is None else f'{eps:.2f}'} & "
                        f"{100 * (v['frac_clipped']['mean'] or 0):.0f} & {(v['nsr']['mean'] or 0):.1f} \\\\")
        tab('dp', r'\begin{tabular}{lllllrr}\toprule' '\n'
            r'Data & Partition & Setting & macro-F1 & $\varepsilon$ & clipped \% & NSR \\\midrule' '\n' + '\n'.join(rows)
            + '\n' r'\bottomrule\end{tabular}')


def site_macros():
    """Per-site own-traffic gaps (local - FedAvg, site partition) and the H1 gap with the MLP (models group)."""
    out = {}
    for ds, t in DS_SITE.items():
        d = site_diffs(runs(ds, 'local_site'), 'local', runs(ds, 'fedavg_site'), 'global')
        by = {}
        for (_, i), v in d.items():
            by.setdefault(i, []).append(v)
        names = None
        z = RES / '_data' / f'{ds}__{VAR[ds]}.npz'
        if z.exists():
            names = json.loads(str(np.load(z, allow_pickle=True)['meta_json'])).get('site_names')
        if not by:
            continue
        m = {i: float(np.mean(v)) for i, v in by.items()}
        out[t] = {str(i): dict(mean=m[i], n_pos=int(sum(x > 0 for x in by[i])), n=len(by[i]),
                               name=(names[i] if names and t == 'NB' else f'site{i}')) for i in m}
        mac(f'{t}siteGapMin', f'{min(m.values()):.2f}'); mac(f'{t}siteGapMax', f'{max(m.values()):.2f}')
        for rank, i in enumerate(sorted(m, key=m.get, reverse=True)):
            mac(f'{t}siteGapR{"ABCDEFGHI"[rank]}', f'{m[i]:.2f}')
        dm = site_diffs(runs(ds, 'local_site_mlp', range(5)), 'local', runs(ds, 'fedavg_site_mlp', range(5)), 'global')
        if dm:
            v = list(dm.values())
            mac(f'{t}MLPGap', f'{np.mean(v):.3f}'); mac(f'{t}MLPGapPos', str(int(sum(x > 0 for x in v))))
            mac(f'{t}MLPGapN', str(len(v)))
            out[t + '_mlp'] = wilcoxon(v)
    S['sites'] = out


def outcome_macros():
    """Numbers and outcome flags for the results text. Flags are 1/0 and drive \\iftest{flag}{yes text}{no text}:
    sig<test> = Holm-adjusted p < 0.05 (H1, H4: difference; H2, H3: equivalence within the margin)."""
    P = S.get('primary', {})
    for k, v in P.get('p_holm', {}).items():
        mac('sig' + k.replace('_', '').replace('.', ''), '1' if v < 0.05 else '0')
    pct = lambda x: None if x is None else f'{100 * x:.1f}'
    for ds, t in DS_SITE.items():
        d = S.get('main', {}).get(ds, {})
        h1 = d.get('H1', {})
        if h1.get('mean') is not None:
            mac(f'{t}HOneGap', f"{h1['mean']:.3f}"); mac(f'{t}HOneN', str(h1['n']))
            mac(f'{t}HOneDir', '1' if h1['mean'] > 0 else '0')            # 1 = the site's own model is better
            if h1.get('n_pos') is not None:
                mac(f'{t}HOnePos', str(h1['n_pos']))
            c = h1.get('ci', {})
            if c.get('lo') is not None:
                mac(f'{t}HOneLo', f"{c['lo']:.3f}"); mac(f'{t}HOneHi', f"{c['hi']:.3f}")
        for name in ('FedBN', 'Ditto', 'FT1'):
            r = d.get(f'H2_{name}', {})
            if r.get('mean') is not None:
                mac(f'{t}HTwo{name}', f"{r['mean']:.3f}")
                if r.get('ci90'):
                    mac(f'{t}HTwo{name}Lo', f"{r['ci90'][0]:.3f}"); mac(f'{t}HTwo{name}Hi', f"{r['ci90'][1]:.3f}")
        for setting in ('a0.5', 'site'):
            eq = [P.get('p_holm', {}).get(f'H3_{a}_{setting}_{t}') for a in ('fedprox', 'fedadam', 'scaffold', 'fedlc')]
            st = setting.replace('a0.5', 'Dir').replace('site', 'Site')
            if any(e is not None for e in eq):
                mac(f'{t}HThreeEq{st}', str(sum(1 for e in eq if e is not None and e < 0.05)))
            ds_ = [d.get(f'H3_{a}_{setting}', {}).get('mean') for a in ('fedprox', 'fedadam', 'scaffold', 'fedlc')]
            ds_ = [x for x in ds_ if x is not None]
            if ds_:
                mac(f'{t}HThreeMax{st}', f"{max(ds_, key=abs):+.3f}")
            for al in ('fedprox', 'fedadam', 'scaffold', 'fedlc'):
                r = d.get(f'H3_{al}_{setting}', {})
                if r.get('mean') is not None:                 # per-comparison difference and its (unadjusted) paired-t p
                    mac(f'{t}HThree{al.capitalize()}{st}', f"{r['mean']:+.3f}")
                    if r.get('p_diff') is not None:
                        mac(f'{t}HThree{al.capitalize()}{st}P', f"={r['p_diff']:.3f}" if r['p_diff'] >= 0.001 else '<0.001')
        h4 = d.get('H4', {})
        if h4.get('mean') is not None:
            mac(f'{t}HFourDiff', f"{h4['mean']:.3f}")
        for lab, key in (('Central', 'Centralised'), ('Local', 'Local only'), ('FedAvg', 'FedAvg'), ('FedBN', 'FedBN'),
                         ('Ditto', 'Ditto'), ('FT', 'FedAvg + FT (1 ep.)')):
            m = d.get(key)
            if m:
                mac(f'{t}{lab}Pooled', f3(m['pooled']['mean'])); mac(f'{t}{lab}Own', f3(m['own_f1']['mean']))
                mac(f'{t}{lab}OwnFPR', pct(m['own_fpr']['mean']))
    # composite phrases for the abstract / introduction
    H = P.get('p_holm', {})
    names = {'FedBN': 'FedBN', 'Ditto': 'Ditto', 'FT1': 'one epoch of local fine-tuning'}
    ok = {n: [DS_NAME[t] for t in ('TON', 'NB') if H.get(f'H2_{n}_{t}') is not None and H[f'H2_{n}_{t}'] < 0.05] for n in names}
    if any(H.get(f'H2_{n}_{t}') is not None for n in names for t in ('TON', 'NB')):
        parts = [names[n] + (' (both datasets)' if len(v) == 2 else f' (on {v[0]})') for n, v in ok.items() if v]
        mac('HTwoEqList', ', '.join(parts[:-1]) + (' and ' if len(parts) > 1 else '') + parts[-1] if parts
            else 'none of FedBN, Ditto and local fine-tuning')
        mac('HTwoEqAny', '1' if parts else '0')
        mac('HTwoEqVerb', 'match' if len(parts) > 1 else 'matches')
    h3 = [v for k, v in H.items() if k.startswith('H3_')]
    if h3:
        mac('HThreeEqAll', str(sum(1 for v in h3 if v < 0.05))); mac('HThreeN', str(len(h3)))
    for ds, t in DS_SITE.items():
        h4 = S.get('main', {}).get(ds, {}).get('H4', {})
        if h4.get('gap_site', {}).get('mean') is not None and h4.get('gap_lm', {}).get('mean') is not None:
            mac(f'{t}HFourDir', '1' if abs(h4['gap_site']['mean']) > abs(h4['gap_lm']['mean']) else '0')   # 1 = control shrinks the gap
    # Dirichlet and label-matched partitions carry no feature skew: client probe within 0.03 of chance, both datasets
    sk = S.get('skew', {})
    gaps = [v['probe'] - v['chance'] for ds in DS_SITE for part, v in sk.get(ds, {}).items()
            if isinstance(v, dict) and (part.startswith('dir') or part.startswith('lm_')) and v.get('probe') is not None]
    if gaps:
        mac('DirNoFeatureSkew', '1' if max(gaps) < 0.03 else '0'); mac('DirProbeExcess', f'{max(gaps):.3f}')
    sec = S.get('secondary', {})
    rob = sec.get('robust', {})
    for key, tag in (('TON_IoT/random', 'TONrandom'), ('TON_IoT/blocked_noports', 'TONnoports'), ('TON_IoT/src', 'TONsrc'),
                     ('N_BaIoT/random', 'NBrandom'), ('N_BaIoT/blocked_g0', 'NBgapzero'), ('N_BaIoT/blocked_g0.1', 'NBgapten'),
                     ('N_BaIoT/blocked_g0.2', 'NBgaptwenty')):
        g = rob.get(key, {}).get('gap', {})
        if g.get('mean') is not None:
            mac(f'{tag}Gap', f"{g['mean']:.3f}")
    pc = rob.get('TON_noports_per_class_recall', {})
    if pc:
        drops = sorted(((v['ports'] - v['noports'], c) for c, v in pc.items() if v['ports'] is not None and v['noports'] is not None), reverse=True)
        if drops:
            mac('TONnoportsWorst', drops[0][1].replace('_', ' ')); mac('TONnoportsWorstDrop', f'{drops[0][0]:.2f}')
            mac('TONnoportsNdrop', str(sum(1 for x, _ in drops if x > 0.05)))
    for ds, t in DS_ALL.items():
        m = sec.get('models', {}).get(ds, {})
        for k, lab in (('central', 'CNN'), ('central_mlp', 'MLP'), ('central_perm', 'Perm'), ('xgb_central', 'XGB'), ('rf_central', 'RF'),
                       ('xgb_local_own', 'XGBLocalOwn'), ('xgb_central_own', 'XGBCentralOwn')):
            if m.get(k, {}).get('mean') is not None:
                mac(f'{t}{lab}', f3(m[k]['mean']))
    for key, v in sec.get('bn_swing', {}).items():
        ds, e = key.split('/')
        if v.get('mean') is not None:
            mac(DS_ALL[ds] + 'swing' + ('BN' if e.endswith('_bn') else 'GN') + ('Site' if '_site' in e else 'Dir'), f"{v['mean']:.3f}")
    for key, v in sec.get('partial', {}).items():
        algo, C = key.split('/')
        if v.get('mean') is not None:
            mac('partial' + algo.capitalize() + {'C0.25': 'Q', 'C0.5': 'H', 'C1': 'F'}[C], f3(v['mean']))
    for key, v in sec.get('dp', {}).items():
        ds, e = key.split('/')
        tag = DS_ALL[ds] + 'dp' + e.replace('dp_', '').replace('a0.5', 'Dir').replace('a0.1', 'DirTen').replace('site', 'Site') \
            .replace('_sigma', 'S').replace('_noclip', 'Noclip').replace('.', 'p')
        for k in ('f1', 'eps', 'frac_clipped', 'nsr'):
            if v.get(k, {}).get('mean') is not None:
                mac(tag + {'f1': 'Fone', 'eps': 'Eps', 'frac_clipped': 'Clip', 'nsr': 'Nsr'}[k],
                    f"{100 * v[k]['mean']:.0f}" if k == 'frac_clipped' else f"{v[k]['mean']:.2f}" if k != 'f1' else f3(v[k]['mean']))
    for ds in ('UNSW_NB15', 'Edge_IIoT'):
        t = DS_ALL[ds]; d = S.get('pooled_only', {}).get(ds, {})
        for s in ('a0.5', 'a0.1'):
            st = 'Dir' if s == 'a0.5' else 'DirTen'
            eq = [d.get(f'tost_{a}_{s}', {}).get('p_tost') for a in ('fedprox', 'fedadam', 'scaffold', 'fedlc')]
            if any(e is not None for e in eq):
                mac(f'{t}Eq{st}', str(sum(1 for e in eq if e is not None and e < 0.05)))
            for e in ('central', f'fedavg_{s}', f'local_{s}'):
                if d.get(e, {}).get('mean') is not None:
                    mac(t + e.replace('fedavg_', 'FedAvg').replace('local_', 'Local').replace('central', 'Central').replace('a0.5', st).replace('a0.1', st)
                        .replace('.', ''), f3(d[e]['mean']))


def deploy_macros():
    """E8: per-flow CPU latency, memory, model size and communication (results_v3/_deploy/deploy.json)."""
    p = RES / '_deploy' / 'deploy.json'
    if not p.exists():
        return
    D = json.loads(p.read_text())
    S['deploy'] = D
    mac('deployCPU', D.get('cpu', '').replace('_', ' ').replace('(R)', '').replace('(TM)', '').strip())
    for ds, t in DS_ALL.items():
        for kind in ('cnn', 'mlp'):
            r = D.get(ds, {}).get(kind)
            if not r:
                continue
            k = t + kind.upper()
            mac(k + 'LatMed', f"{1000 * r['lat_ms_median']:.0f}"); mac(k + 'LatPnn', f"{1000 * r['lat_ms_p99']:.0f}")   # microseconds
            mac(k + 'Thr', f"{r['flows_per_s_batch256']:,.0f}"); mac(k + 'ModelMem', f"{r['model_mem_mib']:.0f}")
            mac(k + 'PeakMem', f"{r['peak_mem_mib']:.0f}"); mac(k + 'KiB', f"{r['tflite_kib']:.0f}")
            mac(k + 'CommRound', f"{r['comm_kib_per_round']:.0f}"); mac(k + 'CommTotal', f"{r['comm_mib_schedule']:.1f}")
            mac(k + 'Params', f"{r['params']:,}")


def supplement_tables():
    """Counts, selected features, tuned values and the primary family (supplement)."""
    rows_c, rows_f = [], []
    for ds, variant in VAR.items():
        p = RES / '_data' / f'{ds}__{variant}.npz'
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=True)
        meta = json.loads(str(z['meta_json']))
        cls = meta['classes']
        for i, c in enumerate(cls):
            n = [int((z['y'][z[k]] == i).sum()) for k in ('tr', 'va', 'te')]
            rows_c.append(f"{DS_ALL[ds]} & {str(c).replace('_', ' ')} & {n[0]:,} & {n[1]:,} & {n[2]:,} \\\\")
        fe = [f.replace('_', r'\_') for f in meta['info']['pooled_rule_features']]
        rows_f.append(f"{DS_ALL[ds]} & {len(fe)} & \\parbox[t]{{0.75\\linewidth}}{{\\raggedright\\footnotesize {', '.join(fe)}}} \\\\")
    tab('counts', r'\begin{tabular}{llrrr}\toprule' '\n' r'Data & Class & train & val & test \\\midrule' '\n' + '\n'.join(rows_c) + '\n' r'\bottomrule\end{tabular}')
    tab('features', r'\begin{tabular}{lrl}\toprule' '\n' r'Data & $d$ & features (input order) \\\midrule' '\n' + '\n'.join(rows_f) + '\n' r'\bottomrule\end{tabular}')
    rows_t = []
    for ds, T in S.get('secondary', {}).get('tuned', {}).items():
        for sname, algos in T.items():
            for algo, d in algos.items():
                PN = {'lr': r'$\eta$', 'server_lr': r'$\eta_s$', 'mu': r'$\mu$', 'tau': r'$\tau$', 'lam': r'$\lambda$'}
                AN = {'fedavg': 'FedAvg', 'fedprox': 'FedProx', 'fedadam': 'FedAdam', 'scaffold': 'SCAFFOLD', 'fedlc': 'FedLC',
                      'fedbn': 'FedBN', 'ditto': 'Ditto'}
                SN = {'a0.5': r'$\alpha=0.5$', 'a0.1': r'$\alpha=0.1$', 'site': 'site'}
                hp = ', '.join(f"{PN.get(k, k.replace('_', ' '))}={v:g}" if isinstance(v, (int, float)) else f"{PN.get(k, k)}={v}"
                               for k, v in d.items() if k not in ('score', 'edge', 'n'))
                rows_t.append(f"{DS_ALL[ds]} & {SN.get(sname, sname)} & {AN.get(algo, algo)} & {hp}{'*' if d.get('edge') else ''} & {f3(d.get('score'))} \\\\")
    tab('tuned', r'\begin{tabular}{lllll}\toprule' '\n' r'Data & Setting & Algorithm & selected & val. F1 \\\midrule' '\n' + '\n'.join(rows_t) + '\n' r'\bottomrule\end{tabular}')
    # compute time per dataset and kind (sum of per-run wall-clock seconds recorded in the result files)
    rt = {}
    for ds in DS_ALL:
        for f in (RES / ds).glob('*/**/seed*.json'):
            parts = f.relative_to(RES / ds).parts
            kind = 'tuning' if 'tune' in parts else ('DP-SGD (CPU)' if parts[1].startswith('dp') else 'reported runs')
            try:
                sec = float(json.loads(f.read_text()).get('seconds') or 0)
            except Exception:
                continue
            k = (ds, kind); n, t = rt.get(k, (0, 0.0)); rt[k] = (n + 1, t + sec)
    if rt:
        S['runtime'] = {f'{d}/{k}': dict(runs=n, hours=t / 3600) for (d, k), (n, t) in rt.items()}
        rows_r = [f"{DS_ALL[d]} & {k} & {n:,} & {t / 3600:.1f} \\\\" for (d, k), (n, t) in sorted(rt.items())]
        tot = sum(t for _, t in rt.values()) / 3600
        mac('RuntimeTotalH', f'{tot:.0f}'); mac('RuntimeRuns', f"{sum(n for n, _ in rt.values()):,}")
        tab('runtime', r'\begin{tabular}{llrr}\toprule' '\n' r'Data & Kind & runs & hours \\\midrule' '\n' + '\n'.join(rows_r)
            + '\n' r'\bottomrule\end{tabular}')
    P = S.get('primary', {})
    rows_p = [f"{k.replace('_', ' ')} & {f3(v)} & {f3(P['p_holm'].get(k))} \\\\" for k, v in P.get('p_raw', {}).items()]
    tab('family', r'\begin{tabular}{lrr}\toprule' '\n' r'Test & $p$ & $p_{\mathrm{Holm}}$ \\\midrule' '\n' + '\n'.join(rows_p) + '\n' r'\bottomrule\end{tabular}')


# ── output ──────────────────────────────────────────────────────────────────

MACROS = {}


def mac(k, v):
    if v is None or str(v) in ('None', 'nan'):
        return
    MACROS[k] = v


def tab(name, body):
    (TNSM / 'tables').mkdir(parents=True, exist_ok=True)
    (TNSM / 'tables' / f'{name}.tex').write_text(body + '\n', encoding='utf-8')


def main():
    global TNSM, RES
    ap = argparse.ArgumentParser()
    ap.add_argument('--tnsm', default=None)
    ap.add_argument('--skip-graph', action='store_true')
    ap.add_argument('--res', default=None, help='results root (default results_v3)')
    a = ap.parse_args()
    if a.res:
        RES = Path(a.res)
    if a.tnsm:
        TNSM = Path(a.tnsm)
    import sys
    sys.path.insert(0, str(ROOT))
    protocol()
    if not a.skip_graph:
        ton_graph()
    skew(); main_results(); pooled_only(); secondary(); site_macros(); outcome_macros(); deploy_macros(); supplement_tables(); extra_tables()
    S['missing'] = sorted(set(MISSING))
    (RES / 'summary.json').write_text(json.dumps(S, indent=1, default=float))
    lines = [f'\\expandafter\\def\\csname {k}\\endcsname{{{v}}}' for k, v in sorted(MACROS.items())]
    (TNSM / 'tables').mkdir(parents=True, exist_ok=True)
    (TNSM / 'tables' / 'macros.tex').write_text('% written by analyze_p4v3.py\n' + '\n'.join(lines) + '\n', encoding='utf-8')
    print(f'macros {len(MACROS)}; missing result files {len(S["missing"])}; primary tests with p: {S["primary"]["n_tests"]}')


if __name__ == '__main__':
    main()
