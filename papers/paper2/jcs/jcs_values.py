"""P2 (J. Computer Security rewrite, 2026-12-21): every number in the manuscript comes from this script.

Reads the exact-evaluation results (results_exact) and the clean/search results of the same models (results_v3),
writes values_jcs.json and values.tex (LaTeX macros), and prints the tables.

Comparison used throughout: search ASR (union of all searches, 'ev_strongest_b0.5') against the exact ASR over the
same threat model (on UNSW-NB15 the free-TTL exact result). On UNSW-NB15 the stored union lacks the per-flow TTL sweep;
ttl_sweep_union.py recomputes it and it is added here (review R1, 2026-12-21).
Per-flow analyses (pooled ratios, flow bootstrap CIs, same-flow recall before/after hardening) use the status arrays.
"""
import sys
import numpy as np
sys.path.insert(0, __import__('os').path.abspath(__import__('os').path.join(__file__, '..', '..', '..', '..')))
from experiments.paper2_adv_v2.run_adv_r2 import unpack
import glob
import json
import os
import re
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / 'experiments' / 'paper2_adv_v2'
EX, V3 = ROOT / 'results_exact', ROOT / 'results_v3'
HERE = Path(__file__).resolve().parent
DS = {'TON_IoT': 'TON-IoT', 'UNSW_NB15': 'UNSW-NB15'}
TAGS = ['none', 'augment', 'augment2']
ROUNDS = {'none': 0, 'augment': 1, 'augment2': 2}


def load():
    rows = []
    for f in sorted(glob.glob(str(EX / '*' / '*' / 'seed*_n*_feat.json'))):
        d = json.loads(Path(f).read_text())
        ds, tag = d['dataset'], d['tag']
        if ds == 'UNSW_NB15' and d['n_flows'] != 1500:
            continue                                   # earlier 200-flow pilot runs
        kind, hard = tag.split('_', 1)
        free = 'exact_evaded_free_ttl' in d
        ex = d['exact_evaded_free_ttl'] if free else d['exact_evaded']
        unk = d['unknown_free_ttl'] if free else d['unknown']
        c = json.loads((V3 / ds / tag / f"seed{d['seed']}.json").read_text())
        rows.append(dict(ds=ds, kind=kind, hard=hard, rounds=ROUNDS[hard], seed=d['seed'], n=d['n_flows'],
                         n_detected=c['n_detected'], search=d['search_asr'], exact=ex, unknown=unk,
                         exact_grid=d['exact_evaded'] if free else None, certified_but_searched=d['search_evaded_but_certified'],
                         hours=d['seconds'] / 3600, cpu_hours=d.get('cpu_seconds_all_shards', d['seconds']) / 3600,
                         shards=d.get('merged_from_shards', 1), boxes_median=d['boxes_median'], boxes_max=d['boxes_max'],
                         search_full=c['strongest_b0.5'], macro_f1=c['macro_f1'], fpr=c['benign_fpr'], detection=c['attack_detection']))
    return rows


def perflow(ds, tag, seed):
    """per-flow exact status and search success, indexed by position in the attack set"""
    f = sorted(glob.glob(str(EX / ds / tag / f'seed{seed}_n*_feat.json')))
    f = [x for x in f if not (ds == 'UNSW_NB15' and '_n1500_' not in x)][0]
    d = json.loads(Path(f).read_text())
    c = json.loads((V3 / ds / tag / f'seed{seed}.json').read_text())
    det = unpack(c['det_flows'], c['n_attacked'])
    pos = np.where(det)[0][:d['n_flows']]
    st_ = np.array(d.get('status_free_ttl', d['status']))
    srch = unpack(c['ev_strongest_b0.5'], c['n_detected'])[:d['n_flows']]
    sw = Path(f.replace('_feat.json', '_ttlsweep.json'))
    if sw.exists():
        srch = srch | unpack(json.loads(sw.read_text())['ev_sweep'], d['n_flows'])
    return dict(pos=pos, exact=st_ == 1, unknown=st_ == -1, search=srch)


def boot(flows, stat, B=2000, seed=0):
    """percentile CI of stat over a flow bootstrap stratified by seed (flows: list of per-seed dicts)"""
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(B):
        res = []
        for f in flows:
            i = rng.integers(0, len(f['exact']), len(f['exact']))
            res.append({k: f[k][i] for k in ('exact', 'search')})
        v.append(stat(res))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def pooled_missed(fl):
    e = sum(int(f['exact'].sum()) for f in fl)
    m = sum(int((f['exact'] & ~f['search']).sum()) for f in fl)
    return 100 * m / e


def pooled_ratio(fl):
    return sum(int(f['exact'].sum()) for f in fl) / sum(int(f['search'].sum()) for f in fl)


def summ(v):
    return dict(mean=st.mean(v), min=min(v), max=max(v), n=len(v))


def main():
    rows = load()
    PF = {}
    for r in rows:
        tag = f"{r['kind']}_{r['hard']}"
        f = perflow(r['ds'], tag, r['seed'])
        PF[(r['ds'], r['kind'], r['hard'], r['seed'])] = f
        r['search_stored'] = r['search']
        r['search'] = float(f['search'].mean())
        assert abs(float(f['exact'].mean()) - r['exact']) < 1e-12
        r['sound_violations_with_sweep'] = int((f['search'] & ~f['exact'] & ~f['unknown']).sum())
    for r in rows:
        r['gap_pp'] = 100 * (r['exact'] - r['search'])
        r['missed_share'] = 100 * (r['exact'] - r['search']) / r['exact'] if r['exact'] else float('nan')
        r['ratio'] = r['exact'] / r['search'] if r['search'] else float('nan')
    groups = {}
    for r in rows:
        groups.setdefault((r['ds'], r['kind'], r['hard']), []).append(r)
    agg = {}
    for (ds, kind, hard), g in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], ROUNDS[x[0][2]])):
        a = {k: summ([r[k] for r in g]) for k in ('search', 'exact', 'gap_pp', 'missed_share', 'ratio', 'unknown',
                                                    'macro_f1', 'fpr', 'detection', 'hours', 'cpu_hours')}
        a['seeds'] = sorted(r['seed'] for r in g)
        a['n_flows'] = sorted({r['n'] for r in g})
        agg[f'{ds}|{kind}|{hard}'] = a
    # seed-paired change from no hardening to each round: how much each evaluation says hardening lowered evasion
    paired = {}
    for (ds, kind, hard), g in groups.items():
        if hard == 'none':
            continue
        base = {r['seed']: r for r in groups.get((ds, kind, 'none'), [])}
        pr = [(base[r['seed']], r) for r in g if r['seed'] in base]
        if not pr:
            continue
        ds_ = [100 * (b['search'] - h['search']) for b, h in pr]
        de_ = [100 * (b['exact'] - h['exact']) for b, h in pr]
        paired[f'{ds}|{kind}|{hard}'] = dict(
            seeds=[b['seed'] for b, _ in pr], drop_search_pp=ds_, drop_exact_pp=de_,
            overstatement=[s / e if e else float('nan') for s, e in zip(ds_, de_)],
            share_up=[h['missed_share'] - b['missed_share'] for b, h in pr],
            ratio_up=[h['ratio'] / b['ratio'] for b, h in pr])
    sub = [r for r in rows if r['n'] < r['n_detected'] - 20]      # subset runs (UNSW-NB15): subset vs all detected flows
    sub_dev = max(abs(r['search_stored'] - r['search_full']) for r in sub) if sub else 0.0   # same union on both sides
    # pooled (over seeds) missed share and ratio with flow-bootstrap CIs; same-flow search recall before vs after hardening
    pooled, sameflow = {}, {}
    for key in agg:
        ds, kind, hard = key.split('|')
        fl = [PF[k] for k in sorted(PF) if k[:3] == (ds, kind, hard)]
        flu = [dict(exact=f['exact'] | f['unknown'], search=f['search']) for f in fl]
        pooled_unk = pooled_missed(flu)
        pooled[key] = dict(missed_unknown_as_evaded=pooled_unk, missed=pooled_missed(fl), missed_ci=boot(fl, pooled_missed), ratio=pooled_ratio(fl),
                           ratio_ci=boot(fl, pooled_ratio), n_exact=sum(int(f['exact'].sum()) for f in fl),
                           n_missed=sum(int((f['exact'] & ~f['search']).sum()) for f in fl))
        if hard != 'none':
            fb_, fa_ = 0, 0; both = 0; lost = gained = 0
            for k in sorted(PF):
                if k[:3] != (ds, kind, hard) or (ds, kind, 'none', k[3]) not in PF:
                    continue
                a, b = PF[k], PF[(ds, kind, 'none', k[3])]
                common, ia, ib = np.intersect1d(a['pos'], b['pos'], return_indices=True)
                m = a['exact'][ia] & b['exact'][ib]          # flows exactly evadable before and after hardening
                fb, fa = b['search'][ib][m], a['search'][ia][m]
                both += int(m.sum()); fb_ += int(fb.sum()); fa_ += int(fa.sum())
                lost += int((fb & ~fa).sum()); gained += int((~fb & fa).sum())
            if both:
                from math import comb
                nn = lost + gained                            # exact two-sided sign test on discordant flows
                pv = min(1.0, 2 * sum(comb(nn, i) for i in range(0, min(lost, gained) + 1)) / 2 ** nn) if nn else 1.0
                sameflow[key] = dict(n=both, recall_before=100 * fb_ / both, recall_after=100 * fa_ / both,
                                     lost=lost, gained=gained, p_sign=pv)
    # class mix of the UNSW-NB15 subset against all detected flows
    am = json.loads((V3 / 'UNSW_NB15' / 'attack_set.json').read_text())
    ya = np.array(am['yte_attack_set']); mix = 0.0
    for k in PF:
        if k[0] != 'UNSW_NB15':
            continue
        c = json.loads((V3 / 'UNSW_NB15' / f'{k[1]}_{k[2]}' / f'seed{k[3]}.json').read_text())
        det = np.where(unpack(c['det_flows'], c['n_attacked']))[0]
        cl = np.unique(ya)
        pa = np.array([(ya[det] == q).mean() for q in cl]); ps = np.array([(ya[det[:1500]] == q).mean() for q in cl])
        mix = max(mix, float(np.abs(pa - ps).max()))
    out = dict(pooled=pooled, sameflow=sameflow, class_mix_dev_pp=100 * mix, subset_search_dev_pp=100 * sub_dev, rows=rows, agg=agg, paired=paired,
               soundness=dict(certified_but_searched_total=sum(r['certified_but_searched'] + r['sound_violations_with_sweep'] for r in rows),
                              runs=len(rows), max_unknown=max(r['unknown'] for r in rows)))
    (HERE / 'values_jcs.json').write_text(json.dumps(out, indent=1))

    # LaTeX macros: \V{key} style names without digits
    mac = {}
    def put(name, val, fmt):
        mac[name] = fmt.format(val)
    for key, a in agg.items():
        ds, kind, hard = key.split('|')
        p = re.sub(r'[^A-Za-z]', '', ds) + kind.upper() + {'none': 'None', 'augment': 'One', 'augment2': 'Two'}[hard]
        put(p + 'Search', 100 * a['search']['mean'], '{:.1f}')
        put(p + 'Exact', 100 * a['exact']['mean'], '{:.1f}')
        put(p + 'Gap', a['gap_pp']['mean'], '{:.1f}')
        put(p + 'Share', a['missed_share']['mean'], '{:.0f}')
        put(p + 'ShareMin', a['missed_share']['min'], '{:.0f}')
        put(p + 'ShareMax', a['missed_share']['max'], '{:.0f}')
        put(p + 'Ratio', a['ratio']['mean'], '{:.2f}')
        put(p + 'RatioMin', a['ratio']['min'], '{:.2f}')
        put(p + 'RatioMax', a['ratio']['max'], '{:.2f}')
        put(p + 'Seeds', a['search']['n'], '{:d}')
        put(p + 'Fone', a['macro_f1']['mean'], '{:.3f}')
        put(p + 'Fpr', a['fpr']['mean'], '{:.3f}')
        put(p + 'Det', 100 * a['detection']['mean'], '{:.1f}')
    for key, p_ in paired.items():
        ds, kind, hard = key.split('|')
        p = re.sub(r'[^A-Za-z]', '', ds) + kind.upper() + {'augment': 'One', 'augment2': 'Two'}[hard]
        put(p + 'DropSearch', st.mean(p_['drop_search_pp']), '{:.1f}')
        put(p + 'DropExact', st.mean(p_['drop_exact_pp']), '{:.1f}')
        put(p + 'Overstate', st.mean(p_['overstatement']), '{:.2f}')
        put(p + 'OverstateMin', min(p_['overstatement']), '{:.2f}')
        put(p + 'OverstateMax', max(p_['overstatement']), '{:.2f}')
    # model comparison after hardening (TON-IoT): how much more robust GBDT looks than RF, by search and by exact
    for hard, nm in (('augment', 'One'), ('augment2', 'Two')):
        g, r_ = agg.get(f'TON_IoT|gb|{hard}'), agg.get(f'TON_IoT|rf|{hard}')
        if g and r_:
            put('CmpSearch' + nm, r_['search']['mean'] / g['search']['mean'], '{:.1f}')
            put('CmpExact' + nm, r_['exact']['mean'] / g['exact']['mean'], '{:.1f}')
    # main table
    NM = {'gb': 'GBDT', 'rf': 'RF'}; HN = {'none': 'none', 'augment': '1 round', 'augment2': '2 rounds'}
    lines = []
    for key, a in agg.items():
        ds, kind, hard = key.split('|')
        q = pooled[key]
        lines.append(f"{DS[ds]} & {NM[kind]} & {HN[hard]} & {a['search']['n']} & {a['macro_f1']['mean']:.3f} & {a['fpr']['mean']:.3f} & "
                     f"{100*a['search']['mean']:.1f} & {100*a['exact']['mean']:.1f} & "
                     f"{q['missed']:.0f} [{q['missed_ci'][0]:.0f}, {q['missed_ci'][1]:.0f}] & "
                     f"{q['ratio']:.2f} [{q['ratio_ci'][0]:.2f}, {q['ratio_ci'][1]:.2f}] \\\\")
    head = ('\\begin{tabular}{lllrrrrrll}\n\\toprule\nDataset & Model & Augm. & Seeds & Macro-F1 & FPR & Search (\\%) & '
            'Exact (\\%) & Missed (\\%) [95\\% CI] & Ratio [95\\% CI] \\\\\n\\midrule\n')
    (HERE / 'table_main.tex').write_text(head +'\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')
    for key, p_ in pooled.items():
        ds, kind, hard = key.split('|')
        p = re.sub(r'[^A-Za-z]', '', ds) + kind.upper() + {'none': 'None', 'augment': 'One', 'augment2': 'Two'}[hard]
        put(p + 'PShare', p_['missed'], '{:.0f}'); put(p + 'PShareLo', p_['missed_ci'][0], '{:.0f}'); put(p + 'PShareHi', p_['missed_ci'][1], '{:.0f}')
        put(p + 'PRatio', p_['ratio'], '{:.2f}'); put(p + 'PRatioLo', p_['ratio_ci'][0], '{:.2f}'); put(p + 'PRatioHi', p_['ratio_ci'][1], '{:.2f}')
        put(p + 'NMissed', p_['n_missed'], '{:,d}'); put(p + 'NExact', p_['n_exact'], '{:,d}')
    for key, q in sameflow.items():
        ds, kind, hard = key.split('|')
        p = re.sub(r'[^A-Za-z]', '', ds) + kind.upper() + {'augment': 'One', 'augment2': 'Two'}[hard]
        put(p + 'SfN', q['n'], '{:,d}'); put(p + 'SfBefore', q['recall_before'], '{:.0f}'); put(p + 'SfAfter', q['recall_after'], '{:.0f}')
        put(p + 'SfLost', q['lost'], '{:d}'); put(p + 'SfGained', q['gained'], '{:d}')
        put(p + 'SfP', q['p_sign'], '{:.1g}' if q['p_sign'] < 0.001 else '{:.3f}')
    put('ClassMix', 100 * mix, '{:.1f}')
    put('UnkShift', max(abs(v['missed_unknown_as_evaded'] - v['missed']) for v in pooled.values()), '{:.1f}')
    sw = [json.loads(Path(f).read_text()) for f in glob.glob(str(EX / 'UNSW_NB15' / '*' / '*_ttlsweep.json'))]
    put('SweepOnlyMax', max(x['sweep_only'] for x in sw), '{:d}')
    put('SweepRuns', len(sw), '{:d}')
    out['ttl_sweep'] = [{k: v for k, v in x.items() if k != 'ev_sweep'} for x in sw]
    put('SubsetDev', 100 * sub_dev, '{:.1f}')
    put('SoundRuns', out['soundness']['runs'], '{:d}')
    put('SoundViolations', out['soundness']['certified_but_searched_total'], '{:d}')
    put('MaxUnknown', 100 * out['soundness']['max_unknown'], '{:.2f}')
    (HERE / 'values.tex').write_text(''.join(f'\\newcommand{{\\v{k}}}{{{v}}}\n' for k, v in sorted(mac.items())))

    for key, a in agg.items():
        print(f"{key:28s} seeds {a['seeds']} search {100*a['search']['mean']:5.1f} exact {100*a['exact']['mean']:5.1f} "
              f"gap {a['gap_pp']['mean']:5.2f} share {a['missed_share']['mean']:5.1f} [{a['missed_share']['min']:.0f},{a['missed_share']['max']:.0f}] "
              f"ratio {a['ratio']['mean']:.2f} F1 {a['macro_f1']['mean']:.3f} FPR {a['fpr']['mean']:.3f} h {a['hours']['mean']:.1f}")
    for key, p_ in paired.items():
        print(f"{key:28s} drop search {['%.1f' % x for x in p_['drop_search_pp']]} exact {['%.1f' % x for x in p_['drop_exact_pp']]} "
              f"over {['%.2f' % x for x in p_['overstatement']]} share+ {['%.1f' % x for x in p_['share_up']]}")
    for k, v in pooled.items():
        print('POOLED', k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
    for k, v in sameflow.items():
        print('SAMEFLOW', k, v)
    print('class mix dev pp', 100 * mix)
    print(out['soundness'], 'subset dev pp', 100 * sub_dev, [(r['tag'] if 'tag' in r else r['hard'], r['seed'], round(r['search'],3), round(r['search_full'],3)) for r in sub])


if __name__ == '__main__':
    main()
