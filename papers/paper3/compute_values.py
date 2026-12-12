"""Paper 3 v2: every number quoted in the manuscript, computed from the stored run files.

Source: Papers pipeline/experiments/paper3_continual/results_v3 (per-run JSONs with per-stage confusion matrices)
and results_v2 (the invalid earlier protocol, quoted only in Section 5.6).
Output: values.json (scalars and markdown tables, keys used as {{key}} / {{table:key}} in Manuscript.md).
Run analyze_cl_v2.py first only if you want summary.json; this script recomputes everything itself.
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / 'experiments' / 'paper3_continual'   # repository root (authors' tree: <project>/Papers pipeline)
sys.path.insert(0, str(EXP.parents[1]))
from experiments.paper3_continual.analyze_cl_v2 import holm, metrics  # noqa: E402

RES, RES2 = EXP / 'results_v3', EXP / 'results_v2'
# final review round (2026-11-07): corrected A-GEM ('agem2'), replay-weighting ablation ('er2000p'), random forest on
# the replay memory ('rf_er2000', 'rf_joint') and the range-share diagnostic, all in results_p3final (queue
# logs/p3final_queue.sh). Every number that depends on these runs gets a key with the prefix P3F_, created only when
# the runs are complete; until then build.py leaves ⟦P3F_...⟧ visible and verify.py reports it as pending.
# The flawed A-GEM runs in results_v3 ('agem': reference loss with zero weight on earlier attack classes) are never
# reported: until the corrected runs exist, A-GEM is excluded from every aggregate and its table cells are pending.
RESF = Path(os.environ.get('P3F_RESULTS', EXP / 'results_p3final'))   # override only for plumbing tests
OUT_JSON = Path(os.environ.get('P3_VALUES_OUT', HERE / 'values.json'))
DSETS = ('TON_IoT', 'UNSW_NB15', 'N_BaIoT')
DNAME = {'TON_IoT': 'TON-IoT', 'UNSW_NB15': 'UNSW-NB15', 'N_BaIoT': 'N-BaIoT'}
DSHORT = {'TON_IoT': 'TON', 'UNSW_NB15': 'UNSW', 'N_BaIoT': 'NB'}
SHORTNAME = {'TON': 'TON-IoT', 'UNSW': 'UNSW-NB15', 'NB': 'N-BaIoT'}
STRATS_ALL = ('naive', 'ewc', 'lwf', 'agem', 'er500', 'er2000', 'joint')
PENDING_CELL = '⟦P3F_agem⟧'
SNAME = {'naive': 'Fine-tuning', 'ewc': 'Online EWC', 'lwf': 'LwF', 'agem': 'A-GEM', 'er500': 'ER-500',
         'er2000': 'ER-2000', 'er2000p': 'ER-2000-pool', 'joint': 'Joint retraining'}
CNAME = {'normal': 'benign', 'ddos': 'DDoS', 'dos': 'DoS', 'mitm': 'MITM', 'xss': 'XSS', 'dos': 'DoS'}
V = {}


def f3(x):
    return f'{x:.3f}'


def load(ds, group, res=RES):
    out = {}
    for p in sorted((res / ds / group).glob('*.json')):
        r = json.loads(p.read_text())
        out.setdefault(r['strategy'], {})[(r['order'], r['seed'])] = (r, metrics(r))
    return out


def ms(vals):
    vals = np.asarray(vals, float)
    return vals.mean(), (vals.std(ddof=1) if len(vals) > 1 else 0.0)


def rf_f1(ds):
    from sklearn.metrics import f1_score
    vals = []
    for p in sorted((RES / ds / 'rf').glob('*.json')):
        cm = np.array(json.loads(p.read_text())['cm'])
        y = np.repeat(np.arange(len(cm)), cm.sum(1))
        yp = np.concatenate([np.repeat(np.arange(len(cm)), row) for row in cm])
        vals.append(f1_score(y, yp, average='macro'))
    return np.array(vals)


def cname(c):
    return CNAME.get(c, c.replace('_', ' '))


def names(ds_short):
    """['TON', 'NB'] -> 'TON-IoT and N-BaIoT'."""
    n = [SHORTNAME[x] for x in ds_short]
    return n[0] if len(n) == 1 else ', '.join(n[:-1]) + ' and ' + n[-1]


def load_final(ds, group, strategy, n):
    """Runs of one strategy from results_p3final, or None if fewer than n exist."""
    G = load(ds, group, RESF) if (RESF / ds / group).exists() else {}
    runs = G.get(strategy, {})
    return runs if len(runs) >= n else None


def pct(x):
    """Whole-number percentage without a '-0'."""
    return f'{int(round(x))}'


def pfmt(p):
    return 'n/a' if not np.isfinite(p) else (f'{p:.2g}' if p >= 1e-3 else '< 0.001')


def pv_(p):
    """Formatted p-value back to a number ('< 0.001' -> 0.0005, 'n/a' -> 1)."""
    return 0.0005 if p.startswith('<') else (1.0 if p == 'n/a' else float(p))


def ci95(x):
    x = np.asarray(x, float)
    lo, hi = stats.t.interval(0.95, len(x) - 1, x.mean(), stats.sem(x))
    return f'[{lo:+.3f}, {hi:+.3f}]'


AGEM_FIX = {ds: (load_final(ds, 'main', 'agem2', 5), load_final(ds, 'orders', 'agem2', 4)) for ds in DSETS}
AG_DONE = all(m is not None and o is not None for m, o in AGEM_FIX.values())
STRATS = STRATS_ALL if AG_DONE else tuple(s for s in STRATS_ALL if s != 'agem')
NONREPLAY = tuple(s for s in ('naive', 'ewc', 'lwf', 'agem') if s in STRATS)
if AG_DONE:
    V['P3F_agem_done'] = 'yes'

main_rows, task_rows, order_rows, oracle_rows, zd_rows = [], [], [], [], []
GALL, agem_beats = {}, []
for ds in DSETS:
    d = ds.split('_')[0] if ds != 'N_BaIoT' else 'NB'
    G = load(ds, 'main')
    # flawed A-GEM (results_v3) kept only under {d}_agemv1_* for the response letter; corrected runs replace it
    Gv1 = G.pop('agem')
    if AG_DONE:
        G['agem'] = AGEM_FIX[ds][0]
    assert all(len(G[s]) == 5 for s in STRATS), {s: len(G.get(s, {})) for s in STRATS}
    seeds = sorted(G['naive'])
    GALL[d] = (G, seeds)
    # Task-0 identity across strategies
    ident = all(len({round(G[s][k][1]['task0_macro_f1'], 6) for s in STRATS}) == 1 for k in seeds)
    V[f'{d}_task0_identical'] = 'yes' if ident else 'NO'
    V[f'{d}_task0_f1'] = f3(np.mean([G['naive'][k][1]['task0_macro_f1'] for k in seeds]))
    get = lambda s, key: np.array([G[s][k][1][key] for k in seeds])  # noqa: E731

    for s in STRATS:
        m, sd = ms(get(s, 'final_macro_f1'))
        V[f'{d}_{s}_f1'] = f3(m)
        V[f'{d}_{s}_f1_sd'] = f3(sd)
        for key in ('A', 'FM', 'BWT', 'plasticity', 'det_A', 'det_FM', 'det_BWT', 'zero_day_mean'):
            V[f'{d}_{s}_{key}'] = f3(get(s, key).mean())
        fpr = np.array([G[s][k][1]['benign_fpr'] for k in seeds])  # seeds x stages
        V[f'{d}_{s}_fpr_final'] = f3(fpr[:, -1].mean())
        V[f'{d}_{s}_fpr_max'] = f3(fpr.mean(0).max())
        V[f'{d}_{s}_fpr_t1'] = f3(fpr[:, 1].mean())
        # retention of the earlier tasks only (j < T), excluding the task just learned
        V[f'{d}_{s}_old_cls'] = f3(np.mean([np.mean(G[s][k][1]['R'][-1][:-1]) for k in seeds]))
        V[f'{d}_{s}_old_det'] = f3(np.mean([np.mean(G[s][k][1]['Rd'][-1][:-1]) for k in seeds]))
        main_rows.append((ds, s, get(s, 'final_macro_f1'), {k: get(s, k).mean() for k in ('A', 'FM', 'BWT', 'plasticity', 'det_A', 'det_FM')},
                          fpr[:, -1].mean()))
    # retention of each task after the last task, and on the task just learned (plasticity per task)
    for s in STRATS:
        Rm = np.nanmean([G[s][k][1]['R'] for k in seeds], 0)
        for j in range(Rm.shape[0]):
            V[f'{d}_{s}_Rlast_t{j}'] = f3(Rm[-1, j])
    # final per-class recall (semantic order), ER-2000 and joint
    for s in ('er2000', 'joint'):
        rec = []
        for k in seeds:
            cmk = np.array(G[s][k][0]['stages'][-1]['cm'], float); rec.append(np.diag(cmk) / np.maximum(cmk.sum(1), 1))
        for c, v in zip(G[s][seeds[0]][0]['classes'], np.mean(rec, 0)):
            V[f'{d}_{s}_rec_{c}'] = f'{v:.2f}'
    # benign recall of the RF reference (its benign FPR), and its class- and detection-level A at the final stage
    fr, rfA, rfdA = [], [], []
    tasks_idx = [[G['naive'][seeds[0]][0]['classes'].index(c) for c in t if c != 'normal'] for t in G['naive'][seeds[0]][0]['tasks']]
    for p in sorted((RES / ds / 'rf').glob('*.json')):
        r = json.loads(p.read_text()); cmr = np.array(r['cm'], float); n = r['classes'].index('normal')
        fr.append(1 - cmr[n, n] / cmr[n].sum())
        rec = np.diag(cmr) / np.maximum(cmr.sum(1), 1); det = 1 - cmr[:, n] / np.maximum(cmr.sum(1), 1)
        rfA.append(np.mean([np.mean(rec[c]) for c in tasks_idx]))
        rfdA.append(np.mean([np.average(det[c], weights=cmr[c].sum(1)) for c in tasks_idx]))
    V[f'{d}_rf_fpr'] = f3(np.mean(fr))
    V[f'{d}_rf_A'], V[f'{d}_rf_det_A'] = f3(np.mean(rfA)), f3(np.mean(rfdA))
    rf = rf_f1(ds)
    V[f'{d}_rf_f1'] = f3(rf.mean())
    V[f'{d}_rf_f1_sd'] = f3(rf.std(ddof=1))
    main_rows.append((ds, 'rf', rf, dict(A=np.mean(rfA), det_A=np.mean(rfdA)), np.mean(fr)))
    if not AG_DONE:   # pending row for A-GEM, placed where it belongs in the table
        main_rows.insert(len(main_rows) - 1 - (len(STRATS) - STRATS.index('er500')), (ds, 'agem', None, None, None))
    # final replay memory (at most 2,000; fewer where rare classes have fewer records than their quota)
    V[f'{d}_er2000_mem_final'] = f"{G['er2000'][seeds[0]][0]['stages'][-1]['buffer']:,}"
    V[f'{d}_er500_mem_final'] = f"{G['er500'][seeds[0]][0]['stages'][-1]['buffer']:,}"
    # storage: all training data of the sequence (what joint retraining keeps) vs the 2,000-record memory, KiB
    r0_ = G['naive'][seeds[0]][0]
    n_all = sum(s_['n_train'] for s_ in r0_['stages'])
    V[f'{d}_store_all_kib'] = f"{n_all * len(r0_['features']) * 4 / 1024:,.0f}"
    V[f'{d}_store_all_ratio'] = f"{n_all / 2000:.0f}"
    # indicative update cost (shared laptop): median over seeds of the summed training time of Tasks 1-2
    for s in ('er2000', 'joint', 'naive'):
        V[f'{d}_{s}_upd_s'] = f"{np.median([sum(st['train_s'] for st in G[s][k][0]['stages'][1:]) for k in seeds]):.0f}"
    V[f'{d}_joint_rf_gap'] = f3(rf.mean() - get('joint', 'final_macro_f1').mean())

    # confirmatory family: the six strategies vs fine-tuning, paired over seeds, Holm within dataset. Until the corrected
    # A-GEM runs exist, the flawed A-GEM p-value stands in so that the family keeps its size of six (the adjusted
    # p-values of the other five are provisional then; verify.py reports this as pending).
    fam = [s for s in STRATS_ALL if s != 'naive']
    nvf = get('naive', 'final_macro_f1')
    fam_f1 = {s: (get(s, 'final_macro_f1') if s in G else np.array([Gv1[k][1]['final_macro_f1'] for k in seeds])) for s in fam}
    ps = [stats.ttest_rel(fam_f1[s], nvf).pvalue for s in fam]
    for s, p, ph in zip(fam, ps, holm(ps)):
        if s not in G:
            continue
        V[f'{d}_{s}_vs_naive_d'] = f'{np.mean(fam_f1[s] - nvf):+.3f}'
        V[f'{d}_{s}_vs_naive_abs'] = f3(abs(np.mean(fam_f1[s] - nvf)))
        V[f'{d}_{s}_vs_naive_ci'] = ci95(fam_f1[s] - nvf)
        V[f'{d}_{s}_vs_naive_p_raw'] = f'{p:.2g}'
        V[f'{d}_{s}_vs_naive_pholm'] = f'{ph:.2g}' if ph >= 1e-3 else '< 0.001'
        V[f'{d}_{s}_vs_naive_sig'] = 'yes' if ph < 0.05 else 'no'
    if not AG_DONE:
        V['holm_provisional'] = 'yes'
    V[f'{d}_agemv1_f1'] = f3(np.mean([Gv1[k][1]['final_macro_f1'] for k in seeds]))
    V[f'{d}_agemv1_vs_naive_d'] = f"{np.mean(np.array([Gv1[k][1]['final_macro_f1'] for k in seeds]) - nvf):+.3f}"
    # share of the naive-to-joint gap closed by replay
    nv, jt = get('naive', 'final_macro_f1').mean(), get('joint', 'final_macro_f1').mean()
    for s in ('er500', 'er2000', 'ewc', 'lwf', 'agem'):
        if s in G:
            V[f'{d}_{s}_gap_closed'] = pct(100 * (get(s, "final_macro_f1").mean() - nv) / (jt - nv))
    V[f'{d}_er2000_joint_gap'] = f3(jt - get('er2000', 'final_macro_f1').mean())
    V[f'{d}_fpr_all_max'] = f3(max(np.mean([G[s][k][1]['benign_fpr'][t] for k in seeds]) for s in STRATS for t in range(3)))
    V[f'{d}_er2000_vs_er500'] = f'{get("er2000", "final_macro_f1").mean() - get("er500", "final_macro_f1").mean():+.3f}'
    p_buf = stats.ttest_rel(get('er2000', 'final_macro_f1'), get('er500', 'final_macro_f1')).pvalue
    V[f'{d}_er2000_vs_er500_p'] = f'{p_buf:.2g}' if p_buf >= 1e-3 else '< 0.001'
    # gap between class-level and detection-level average retention, fine-tuning
    V[f'{d}_naive_det_minus_cls'] = f3(get('naive', 'det_A').mean() - get('naive', 'A').mean())

    # tasks table: classes, training records (task's own records), test records
    r0 = G['naive'][seeds[0]][0]
    cls = r0['classes']
    cm = np.array(r0['stages'][0]['cm'])
    nte = cm.sum(1)
    for t, (tk, st) in enumerate(zip(r0['tasks'], r0['stages'])):
        atk = [c for c in tk if c != 'normal']
        task_rows.append((ds, t, ', '.join(cname(c) for c in atk), st['n_train'],
                          int(sum(nte[cls.index(c)] for c in atk))))
    V[f'{d}_n_benign_test'] = f"{int(nte[cls.index('normal')]):,}"
    V[f'{d}_n_features'] = str(len(r0['features']))
    V[f'{d}_params'] = f"{r0['params']:,}"
    V[f'{d}_clip_share'] = f"{100 * np.mean([G[s][k][0]['clip_share_te'] for s in STRATS for k in seeds]):.3f}"
    V[f'{d}_buffer_kb_2000'] = f"{2000 * len(r0['features']) * 4 / 1024:.0f}"

    # zero-day: stage 0 (identical across strategies: same Task-0 model) and stage 1 on task 2
    z0 = np.array([G['naive'][k][1]['zero_day'][0][1:] for k in seeds])  # stage 0 on tasks 1, 2
    z1 = {s: np.array([G[s][k][1]['zero_day'][1][2] for k in seeds]) for s in STRATS}
    V[f'{d}_zd_stage0_t1'] = f3(z0[:, 0].mean())
    V[f'{d}_zd_stage0_t2'] = f3(z0[:, 1].mean())
    V[f'{d}_zd_stage0'] = f3(z0.mean())
    V[f'{d}_fpr_t0'] = f3(np.mean([G['naive'][k][1]['benign_fpr'][0] for k in seeds]))
    for s in STRATS:
        V[f'{d}_{s}_zd_stage1'] = f3(z1[s].mean())
    zr = [f'{z1[s].mean():.3f}' for s in STRATS]
    V[f'{d}_zd_stage1_min'] = min(zr)
    V[f'{d}_zd_stage1_max'] = max(zr)
    zd_rows.append((ds, z0[:, 0].mean(), z0[:, 1].mean(), {s: z1[s].mean() for s in STRATS},
                    {s: np.mean([G[s][k][1]['benign_fpr'] for k in seeds], 0) for s in STRATS}))

    # task orders: one seed on each of four random orders
    O = load(ds, 'orders')
    O.pop('agem')
    if AG_DONE:
        O['agem'] = AGEM_FIX[ds][1]
    orders = sorted({o for s in O for o, _ in O[s]})
    V[f'{d}_n_orders'] = str(len(orders))
    best_reg, best_reg_na = [], []
    for o in orders:
        f = {s: np.mean([m['final_macro_f1'] for (oo, _), (_, m) in O[s].items() if oo == o]) for s in STRATS}
        best_reg.append(min(f['er500'], f['er2000']) - max(f[s] for s in NONREPLAY))
        best_reg_na.append(min(f['er500'], f['er2000']) - max(f[s] for s in ('naive', 'ewc', 'lwf')))
        if AG_DONE:
            agem_beats.append(f['agem'] >= min(f['er500'], f['er2000']))
    V[f'{d}_orders_replay_margin_min'] = f3(min(best_reg))
    V[f'{d}_orders_replay_wins'] = f'{sum(b > 0 for b in best_reg)}/{len(orders)}'
    V[f'{d}_orders_replay_wins_noagem'] = f'{sum(b > 0 for b in best_reg_na)}/{len(orders)}'
    V[f'{d}_orders_replay_margin_min_noagem'] = f3(min(best_reg_na))
    for s in STRATS:
        v = [m['final_macro_f1'] for _, (_, m) in O[s].items()]
        V[f'{d}_{s}_orders_f1'] = f3(np.mean(v))
        V[f'{d}_{s}_orders_f1_min'] = f3(np.min(v))
        V[f'{d}_{s}_orders_f1_max'] = f3(np.max(v))
    on, oj = float(V[f'{d}_naive_orders_f1']), float(V[f'{d}_joint_orders_f1'])
    for s in ('er500', 'er2000'):
        V[f'{d}_{s}_orders_gap_closed'] = f"{100 * (float(V[f'{d}_{s}_orders_f1']) - on) / (oj - on):.0f}"
    order_rows.append((ds, {s: [m['final_macro_f1'] for _, (_, m) in O[s].items()] for s in STRATS}))

    # oracle pre-processing ablation (fitted on all training data), paired with main by seed
    OR = load(ds, 'oracle')
    if OR:
        for s in sorted(OR):
            keys = sorted(set(OR[s]) & set(G[s]))
            a = np.array([OR[s][k][1]['final_macro_f1'] for k in keys])
            b = np.array([G[s][k][1]['final_macro_f1'] for k in keys])
            zo = np.array([OR[s][k][1]['zero_day_mean'] for k in keys])
            zm = np.array([G[s][k][1]['zero_day_mean'] for k in keys])
            V[f'{d}_{s}_oracle_d'] = f'{np.mean(a - b):+.3f}'
            V[f'{d}_{s}_oracle_zd_d'] = f'{np.mean(zo - zm):+.3f}'
            V[f'{d}_{s}_oracle_p'] = f'{stats.ttest_rel(a, b).pvalue:.2g}'
            V[f'{d}_{s}_f1_sd'] = f3(np.std(b, ddof=1))
            lo, hi = stats.t.interval(0.95, len(keys) - 1, np.mean(a - b), stats.sem(a - b))
            V[f'{d}_{s}_oracle_ci'] = f'[{lo:+.3f}, {hi:+.3f}]'
            V[f'{d}_{s}_oracle_ci_hw'] = f3((hi - lo) / 2)
            oracle_rows.append((ds, s, len(keys), b.mean(), a.mean(), np.mean(a - b), np.mean(zo - zm)))
        # Holm over the three oracle tests of this dataset (descriptive comparisons; reported next to the raw p)
        o_s = sorted(OR)
        o_p = [float(V[f'{d}_{s}_oracle_p']) for s in o_s]
        for s, ph in zip(o_s, holm([stats.ttest_rel(np.array([OR[s][k][1]['final_macro_f1'] for k in sorted(set(OR[s]) & set(G[s]))]),
                                                    np.array([G[s][k][1]['final_macro_f1'] for k in sorted(set(OR[s]) & set(G[s]))])).pvalue
                                    for s in o_s])):
            V[f'{d}_{s}_oracle_pholm3'] = f'{ph:.2g}'
        V[f'{d}_oracle_n_seeds'] = str(len(keys))
        V[f'{d}_oracle_strats'] = ', '.join(SNAME[s] for s in STRATS if s in OR)

    # ER-2000 with the full (Task-0/joint) budget on every task, paired with main ER-2000 by seed
    BU = load(ds, 'budget')
    if 'er2000' in BU and len(BU['er2000']) == 5:
        fb = BU['er2000']; ks = sorted(set(fb) & set(G['er2000']))
        a = np.array([fb[k][1]['final_macro_f1'] for k in ks]); b = np.array([G['er2000'][k][1]['final_macro_f1'] for k in ks])
        V[f'{d}_er2000fb_f1'] = f3(a.mean())
        V[f'{d}_er2000fb_d'] = f'{np.mean(a - b):+.3f}'
        V[f'{d}_er2000fb_p'] = f'{stats.ttest_rel(a, b).pvalue:.2g}'
        V[f'{d}_er2000fb_Rlast_t2'] = f3(np.mean([fb[k][1]['R'][-1][-1] for k in ks]))
        V[f'{d}_er2000fb_old_cls'] = f3(np.mean([np.mean(fb[k][1]['R'][-1][:-1]) for k in ks]))
        V[f'{d}_er2000_old_cls'] = f3(np.mean([np.mean(G['er2000'][k][1]['R'][-1][:-1]) for k in ks]))
        V[f'{d}_er2000fb_fpr'] = f3(np.mean([fb[k][1]['benign_fpr'][-1] for k in ks]))
        V[f'{d}_er2000fb_gap_closed'] = f'{100 * (a.mean() - nv) / (jt - nv):.0f}'
    # TON-only ablations (2026-11-02): benign-share replay memory and the v2 -> v3 factorial for joint retraining
    BB = load(ds, 'benignbuf')
    if 'er2000b' in BB and len(BB['er2000b']) == 5:
        b = BB['er2000b']; keys = sorted(b)
        for key in ('final_macro_f1', 'A', 'det_A'):
            V[f'{d}_er2000b_{key}'] = f3(np.mean([b[k][1][key] for k in keys]))
        fb = np.array([b[k][1]['benign_fpr'][-1] for k in keys]); fa = np.array([G['er2000'][k][1]['benign_fpr'][-1] for k in keys])
        V[f'{d}_er2000b_fpr_final'] = f3(fb.mean())
        V[f'{d}_er2000b_fpr_d'] = f'{np.mean(fb - fa):+.3f}'
        V[f'{d}_er2000b_fpr_p'] = f'{stats.ttest_rel(fb, fa).pvalue:.2g}'
        fj = np.array([G['joint'][k][1]['benign_fpr'][-1] for k in keys])
        V[f'{d}_er2000b_fpr_excess_removed'] = f'{100 * np.mean(fa - fb) / np.mean(fa - fj):.0f}'
        f1b = np.array([b[k][1]['final_macro_f1'] for k in keys]); f1a = get('er2000', 'final_macro_f1')
        V[f'{d}_er2000b_f1_d'] = f'{np.mean(f1b - f1a):+.3f}'
        V[f'{d}_er2000b_f1_p'] = f'{stats.ttest_rel(f1b, f1a).pvalue:.2g}'
    FA = {}
    for p in sorted((RES / ds / 'factorial').glob('*.json')):
        r = json.loads(p.read_text()); FA.setdefault(r['variant'], []).append(metrics(r)['final_macro_f1'])
    if FA and all(len(v) == 5 for v in FA.values()) and len(FA) == 3:
        FA['asinh_v3'] = list(get('joint', 'final_macro_f1'))
        for v, x in FA.items():
            V[f'{d}_fact_{v}'] = f3(np.mean(x))
            V[f'{d}_fact_{v}_sd'] = f3(np.std(x, ddof=1))
        V[f'{d}_fact_map_effect_v2budget'] = f"{np.mean(FA['asinh_v2']) - np.mean(FA['minmax_v2']):+.3f}"
        V[f'{d}_fact_map_effect_v3budget'] = f"{np.mean(FA['asinh_v3']) - np.mean(FA['minmax_v3']):+.3f}"
        V[f'{d}_fact_budget_effect_asinh'] = f"{np.mean(FA['asinh_v3']) - np.mean(FA['asinh_v2']):+.3f}"
        V[f'{d}_fact_budget_effect_minmax'] = f"{np.mean(FA['minmax_v3']) - np.mean(FA['minmax_v2']):+.3f}"
        # main effects averaged over the other factor
        V[f'{d}_fact_map_effect_avg'] = f"{(np.mean(FA['asinh_v2']) + np.mean(FA['asinh_v3']) - np.mean(FA['minmax_v2']) - np.mean(FA['minmax_v3'])) / 2:+.3f}"
        V[f'{d}_fact_budget_effect_avg'] = f"{(np.mean(FA['asinh_v3']) + np.mean(FA['minmax_v3']) - np.mean(FA['asinh_v2']) - np.mean(FA['minmax_v2'])) / 2:+.3f}"
        # reconstruction check: minmax_v2 against the archived v2 joint runs (same seeds; Task 0 is bit-identical)
        v2 = {json.loads(p.read_text())['seed']: metrics(json.loads(p.read_text()))['final_macro_f1']
              for p in (RES2 / ds / 'main').glob('joint_o0_s*.json')}
        rec = {json.loads(p.read_text())['seed']: metrics(json.loads(p.read_text()))['final_macro_f1']
               for p in (RES / ds / 'factorial').glob('joint_minmax_v2_o0_s*.json')}
        sd = sorted(set(v2) & set(rec))
        if len(sd) == 5:
            a, b = np.array([rec[s] for s in sd]), np.array([v2[s] for s in sd])
            V[f'{d}_fact_vs_v2_d'] = f'{np.mean(a - b):+.3f}'
            V[f'{d}_fact_vs_v2_p'] = f'{stats.ttest_rel(a, b).pvalue:.2g}'
            V[f'{d}_v2_joint_sd'] = f3(np.std(b, ddof=1))
    pre = RES / ds / 'tuned_pre_ext.json'
    if pre.exists():
        V[f'{d}_lwf_alpha_pre_ext'] = f"{json.loads(pre.read_text())['lwf']['value']:g}"

    # tuned regularisation strengths
    tn = json.loads((RES / ds / 'tuned.json').read_text())
    V[f'{d}_ewc_lam'] = f"{tn['ewc']['value']:g}"
    V[f'{d}_lwf_alpha'] = f"{tn['lwf']['value']:g}"
    for a_, sc in tn['lwf']['scores'].items():
        V[f"{d}_lwf_tune_{a_.replace('.', 'p')}"] = f3(sc)
    V[f'{d}_lwf_edge'] = 'yes' if tn['lwf']['edge'] else 'no'
    V[f'{d}_ewc_edge'] = 'yes' if tn['ewc']['edge'] else 'no'

    # earlier invalid protocol (results_v2): min-max inputs without the asinh map, budget 40/5 and 20/5 epochs
    G2 = load(ds, 'main', RES2)
    if G2:
        for s in ('naive', 'joint', 'er2000', 'ewc'):
            if s in G2:
                V[f'{d}_v2_{s}_f1'] = f3(np.mean([m['final_macro_f1'] for _, m in G2[s].values()]))
        if 'joint' in G2:
            V[f'{d}_v2_task0_f1'] = f3(np.mean([m['task0_macro_f1'] for _, m in G2['naive'].values()]))

# ---- final review round: keys waiting for results_p3final (prefix P3F_) ----
D3 = ('TON', 'UNSW', 'NB')
SH2DS = {v: k for k, v in DSHORT.items()}


def fl(k):
    return float(V[k].replace('+', '').replace('%', '').replace(',', ''))


def old_cls(m):
    return float(np.mean(m['R'][-1][:-1]))


def old_det(m):
    return float(np.mean(m['Rd'][-1][:-1]))


if AG_DONE:
    for k in [k for k in V if re.match(r'^(TON|UNSW|NB)_agem_', k)]:
        V['P3F_' + k] = V[k]
    pos = [d for d in D3 if V[f'{d}_agem_vs_naive_sig'] == 'yes' and fl(f'{d}_agem_vs_naive_d') > 0]
    neg = [d for d in D3 if V[f'{d}_agem_vs_naive_sig'] == 'yes' and fl(f'{d}_agem_vs_naive_d') < 0]
    gaps = {d: fl(f'{d}_agem_gap_closed') for d in D3}
    er_gaps = {d: fl(f'{d}_er2000_gap_closed') for d in D3}
    NB_AG = [m[1]['final_macro_f1'] for m in GALL['NB'][0]['agem'].values()]   # per-seed spread (review: SD 0.204)
    if not pos and not neg:
        V['P3F_agem_verdict_short'] = 'did not significantly improve on fine-tuning either'
    elif pos and not neg:
        V['P3F_agem_verdict_short'] = (f'improved on fine-tuning significantly on {names(pos)}, closing at most '
                                      f'{max(gaps[d] for d in pos):.0f}% of the gap')
    else:
        V['P3F_agem_verdict_short'] = (f'improved on fine-tuning significantly on {names(pos)} and was worse on {names(neg)}' if pos
                                      else f'was significantly worse than it on {names(neg)}')
    V['P3F_agem_mechanism'] = (
        'With the same memory, using it as training data closed far more of the gap than using it only to constrain '
        'the gradient direction.' if max(gaps.values()) < 0.5 * min(er_gaps.values()) else
        'Used only to constrain the gradient direction, the memory recovered a sizeable part of what replay recovers on '
        + names([d for d in D3 if gaps[d] >= 0.25 * er_gaps[d]])
        + ', but far less on ' + names([d for d in D3 if gaps[d] < 0.25 * er_gaps[d]])
        + (f'; on N-BaIoT the seeds ranged from {f3(min(NB_AG))} to {f3(max(NB_AG))}.' if 'NB_AG' in dir() else '.'))
    V['P3F_fig1_agem'] = ' A-GEM is the corrected version (Section 4.2).'
    V['P3F_ranges_note'] = 'Ranges cover all seven strategies.'
    n_beat = sum(agem_beats)
    V['P3F_orders_nonreplay'] = 'every non-replay strategy' if n_beat == 0 else 'fine-tuning, online EWC and LwF'
    V['P3F_orders_agem_sentence'] = ('Replay also beat A-GEM in every order.' if n_beat == 0 else
                                     f'A-GEM matched or beat the weaker replay variant in {n_beat} of the {len(agem_beats)} '
                                     'dataset–order combinations.')

# replay-weighting ablation: ER-2000 with the memory added once to the training pool (no 1:1 mixing)
RP = {d: load_final(SH2DS[d], 'replayabl', 'er2000p', 5) for d in D3}
if all(v is not None for v in RP.values()):
    shrunk, moved, persists, worst = [], [], [], []
    SHORT = {'TON': 'TON-IoT', 'UNSW': 'UNSW-NB15', 'NB': 'N-BaIoT'}
    for d in D3:
        G, seeds = GALL[d]; P = RP[d]; ks = sorted(set(P) & set(G['er2000']))
        a = np.array([P[k][1]['final_macro_f1'] for k in ks]); b = np.array([G['er2000'][k][1]['final_macro_f1'] for k in ks])
        V[f'P3F_{d}_er2000p_f1'], V[f'P3F_{d}_er2000p_f1_sd'] = f3(a.mean()), f3(a.std(ddof=1))
        V[f'P3F_{d}_er2000p_d'] = f'{np.mean(a - b):+.3f}'
        V[f'P3F_{d}_er2000p_ci'] = ci95(a - b)
        V[f'P3F_{d}_er2000p_p'] = pfmt(stats.ttest_rel(a, b).pvalue)
        Rm = np.nanmean([P[k][1]['R'] for k in ks], 0)
        for j in range(3):
            V[f'P3F_{d}_er2000p_Rlast_t{j}'] = f3(Rm[-1, j])
        V[f'P3F_{d}_er2000p_old_cls'] = f3(np.mean([old_cls(P[k][1]) for k in ks]))
        V[f'P3F_{d}_er2000p_old_det'] = f3(np.mean([old_det(P[k][1]) for k in ks]))
        V[f'P3F_{d}_er2000p_plasticity'] = f3(np.mean([P[k][1]['plasticity'] for k in ks]))
        V[f'P3F_{d}_er2000p_fpr_final'] = f3(np.mean([P[k][1]['benign_fpr'][-1] for k in ks]))
        fa = np.array([P[k][1]['benign_fpr'][-1] for k in ks]); fb = np.array([G['er2000'][k][1]['benign_fpr'][-1] for k in ks])
        V[f'P3F_{d}_er2000p_fpr_d'] = f'{np.mean(fa - fb):+.3f}'
        V[f'P3F_{d}_er2000p_fpr_p'] = pfmt(stats.ttest_rel(fa, fb).pvalue)
        nv = np.mean([G['naive'][k][1]['final_macro_f1'] for k in seeds]); jt = np.mean([G['joint'][k][1]['final_macro_f1'] for k in seeds])
        V[f'P3F_{d}_er2000p_gap_closed'] = pct(100 * (a.mean() - nv) / (jt - nv))
        sf_er = fl(f'{d}_joint_Rlast_t2') - fl(f'{d}_er2000_Rlast_t2')
        sf_p = fl(f'{d}_joint_Rlast_t2') - Rm[-1, 2]
        early_p = max(fl(f'{d}_joint_Rlast_t{j}') - Rm[-1, j] for j in (0, 1))
        V[f'P3F_{d}_er2000p_shortfall_t2'] = f3(sf_p)
        V[f'{d}_er2000_shortfall_t2'] = f3(sf_er)
        if sf_p < 0.5 * sf_er:
            shrunk.append(d)
        if early_p >= sf_p:
            moved.append(d)
            jw = max((0, 1), key=lambda j: fl(f'{d}_joint_Rlast_t{j}') - Rm[-1, j])
            worst.append(f'{SHORT[d]} Task {jw}: {f3(Rm[-1, jw])} against {fl(f"{d}_joint_Rlast_t{jw}"):.3f}')
        if sf_p > early_p and sf_p >= 0.5 * sf_er:
            persists.append(d)
        fp, fe = fl(f'P3F_{d}_er2000p_fpr_final'), fl(f'{d}_er2000_fpr_final')
        V[f'P3F_{d}_er2000p_fpr_dir'] = 'below' if fp < fe - 0.01 else ('above' if fp > fe + 0.01 else 'close to')
    if len(persists) == 3:
        V['P3F_er2000p_shortfall_verdict'] = ('The shortfall stayed on the newest task on all three datasets, so it does not '
                                              'depend on the double weighting.')
    else:
        parts = []
        nm = lambda L: 'all three datasets' if len(L) == 3 else names(L)
        worst_txt = '; '.join(worst)
        if shrunk:
            parts.append(f'the newest-task shortfall shrank by more than half on {nm(shrunk)}')
        if moved:
            parts.append(f'at least one earlier task now fell as far below the joint level as the newest task, or further, on '
                         f'{nm(moved)} ({worst_txt})')
        s_ = '; '.join(parts) if parts else 'the pattern changed'
        V['P3F_er2000p_shortfall_verdict'] = (s_[0].upper() + s_[1:] + ', so the location of the shortfall depends partly on '
                                              'the double weighting.')
    V['P3F_replayabl_done'] = 'yes'

# random forest retrained after every task on the ER-2000 memory plus the new task, and the all-data forest per stage
RM = {d: load_final(SH2DS[d], 'rfmem', 'rf_er2000', 5) for d in D3}
RJ = {d: load_final(SH2DS[d], 'rfmem', 'rf_joint', 5) for d in D3}
if all(v is not None for v in list(RM.values()) + list(RJ.values())):
    higher, lower = [], []
    for d in D3:
        G, seeds = GALL[d]; M = RM[d]; ks = sorted(set(M) & set(G['er2000']))
        a = np.array([M[k][1]['final_macro_f1'] for k in ks]); b = np.array([G['er2000'][k][1]['final_macro_f1'] for k in ks])
        V[f'P3F_{d}_rfmem_f1'], V[f'P3F_{d}_rfmem_f1_sd'] = f3(a.mean()), f3(a.std(ddof=1))
        V[f'P3F_{d}_rfmem_vs_er2000_d'] = f'{np.mean(a - b):+.3f}'
        V[f'P3F_{d}_rfmem_vs_er2000_ci'] = ci95(a - b)
        p_ = stats.ttest_rel(a, b).pvalue
        V[f'P3F_{d}_rfmem_vs_er2000_p'] = pfmt(p_)
        (higher if np.mean(a - b) > 0 and p_ < 0.05 else lower if np.mean(a - b) < 0 and p_ < 0.05 else []).append(d)
        V[f'P3F_{d}_rfmem_old_cls'] = f3(np.mean([old_cls(M[k][1]) for k in ks]))
        V[f'P3F_{d}_rfmem_old_det'] = f3(np.mean([old_det(M[k][1]) for k in ks]))
        V[f'P3F_{d}_rfmem_Rlast_t2'] = f3(np.mean([M[k][1]['R'][-1][-1] for k in ks]))
        V[f'P3F_{d}_rfmem_fpr_final'] = f3(np.mean([M[k][1]['benign_fpr'][-1] for k in ks]))
        V[f'P3F_{d}_rfmem_train_s'] = f"{np.median([M[k][1]['train_s'] for k in ks]):.0f}"
        J = RJ[d]; kj = sorted(J)
        for t in range(3):
            V[f'P3F_{d}_rfjoint_f1_t{t}'] = f3(np.mean([J[k][1]['macro_f1_stage'][t] for k in kj]))
        V[f'P3F_{d}_rfjoint_FM'] = f3(np.mean([J[k][1]['FM'] for k in kj]))
        V[f'P3F_{d}_rfjoint_last_equals_rf'] = 'yes' if abs(np.mean([J[k][1]['final_macro_f1'] for k in kj]) - fl(f'{d}_rf_f1')) < 6e-4 else 'NO'
    # second comparison (pre-submission review): RF + memory against the CNN with ER-2000-pool (same memory contents)
    hi_p, lo_p = [], []
    for d in D3:
        G, seeds = GALL[d]; M = RM[d]; P = RP[d]; ks = sorted(set(M) & set(P))
        a = np.array([M[k][1]['final_macro_f1'] for k in ks]); b = np.array([P[k][1]['final_macro_f1'] for k in ks])
        p_ = stats.ttest_rel(a, b).pvalue
        V[f'P3F_{d}_rfmem_vs_er2000p_d'] = f'{np.mean(a - b):+.3f}'
        V[f'P3F_{d}_rfmem_vs_er2000p_p'] = pfmt(p_)
        (hi_p if np.mean(a - b) > 0 and p_ < 0.05 else lo_p if np.mean(a - b) < 0 and p_ < 0.05 else []).append(d)
        # detection-level retention of the earlier tasks, and per earlier task (last stage)
        V[f'P3F_{d}_rfmem_old_det_t1'] = f3(np.mean([M[k][1]['Rd'][-1][1] for k in ks]))
        cj = np.array([fl(f'{d}_joint_f1')])
        V[f'P3F_{d}_rfmem_vs_joint_cnn'] = f'{fl(f"P3F_{d}_rfmem_f1") - cj[0]:+.3f}'
    V['P3F_rfmem_hi_er2000'] = names(higher) if higher else 'no dataset'
    V['P3F_rfmem_hi_pool'] = names(hi_p) if hi_p else 'no dataset'
    V['P3F_rfmem_lo_pool'] = names(lo_p) if lo_p else 'no dataset'
    above_joint = [d for d in D3 if fl(f'P3F_{d}_rfmem_f1') > fl(f'{d}_joint_f1')]
    V['P3F_rfmem_above_joint'] = names(above_joint) if above_joint else 'no dataset'
    # phrase completing "A random forest retrained on the same memory was ..." (paired over seeds, uncorrected p < 0.05)
    lab = []
    if higher:
        lab.append(f'better than the CNN with ER-2000 on {"all three datasets" if len(higher) == 3 else names(higher)}')
    if lower:
        lab.append(f'worse than it on {names(lower)}')
    rest = [d for d in D3 if d not in higher + lower]
    if rest:
        lab.append(f'not significantly different on {names(rest)}')
    s_ = lab[0] if len(lab) == 1 else ', '.join(lab[:-1]) + ' and ' + lab[-1]
    if lo_p:
        s_ += f', but worse than the CNN with ER-2000-pool on {names(lo_p)}'
    V['P3F_rfmem_verdict'] = s_
    V['P3F_rfmem_advice'] = (
        f'A random forest retrained on the same memory had a higher macro-F1 and a lower benign FPR than the CNN with '
        f'ER-2000 on {"all three datasets" if len(higher) == 3 else names(higher)}'
        + (f'; on {names(lo_p)} the CNN with ER-2000-pool had the higher macro-F1, and the forest flagged only '
           f'{V[f"P3F_{lo_p[0]}_rfmem_old_det"]} of the earlier attack records, against '
           f'{V[f"P3F_{lo_p[0]}_er2000p_old_det"]} for that network' if lo_p else '')
        + '. Where a tree model fits the deployment, it is a strong alternative to a continually trained network and '
          'should be the reference any such network is compared with.')
    V['P3F_rfmem_done'] = 'yes'

# range share: min-max values outside the Task-0 range [0, 1], before the compression map
RS = {d: RESF / SH2DS[d] / 'rangeshare' / 'rangeshare.json' for d in D3}
RS = {d: (p if p.exists() else RESF / SH2DS[d] / 'rangeshare.json') for d, p in RS.items()}
if all(p.exists() for p in RS.values()):
    for d, p in RS.items():
        r = json.loads(p.read_text())
        x_ = 100 * r['te']['out01']   # small shares keep two significant digits instead of rounding to 0.00
        V[f'P3F_{d}_out01_te'] = f"{x_:.2f}" if x_ >= 0.1 or x_ == 0 else f"{x_:.2g}"
        V[f'P3F_{d}_out01_rows_te'] = f"{100 * r['te']['rows_any_out01']:.1f}"
        y_ = 100 * np.mean(r['tr']['per_task'][1:])
        V[f'P3F_{d}_out01_later_tr'] = f"{y_:.2f}" if y_ >= 0.1 or y_ == 0 else f"{y_:.2g}"
        V[f'P3F_{d}_beyond_clip_te'] = f"{100 * r['te']['beyond_clip']:.3f}"
        if 'n_features_oracle' in r:
            V[f'P3F_{d}_feat_oracle'] = str(r['n_features_oracle'])
            V[f'P3F_{d}_feat_common'] = str(r['n_features_common'])
    V['P3F_rangeshare_done'] = 'yes'

# model size and prediction time (pre-submission review; experiments/paper3_continual/bench_p3_size.py, seed 0)
SZ = RESF / 'size_bench.json'
if SZ.exists():
    zb = json.loads(SZ.read_text())
    for d in D3:
        z = zb[SH2DS[d]]
        assert z['rf_er2000']['matches'] and z['rf_joint']['matches'], f'{d}: rebuilt forest differs from the stored run'
        for m in ('rf_er2000', 'rf_joint'):
            V[f'P3F_{d}_sz_{m}_nodes'] = f"{z[m]['nodes']:,}"
            V[f'P3F_{d}_sz_{m}_kib'] = f"{z[m]['kib']:,.0f}"
            V[f'P3F_{d}_sz_{m}_ms10k'] = f"{1000 * z[m]['pred_s_per_10k']:.0f}"
        V[f'P3F_{d}_sz_cnn_kib'] = f"{z['cnn']['kib']:.0f}"
        V[f'P3F_{d}_sz_cnn_ms10k'] = f"{1000 * z['cnn']['pred_s_per_10k']:.0f}"
    kibs = [zb[SH2DS[d]]['rf_er2000']['kib'] / zb[SH2DS[d]]['cnn']['kib'] for d in D3]
    V['P3F_sz_ratio_min'], V['P3F_sz_ratio_max'] = f'{min(kibs):,.0f}', f'{max(kibs):,.0f}'
    V['P3F_size_done'] = 'yes'


# ---- tables ----
def table_main():
    L = ['| Dataset | Strategy | Final macro-F1 | A (class) | FM (class) | Plasticity (class) | A (detection) | FM (detection) | Benign FPR |',
         '|---|---|---|---|---|---|---|---|---|']
    for ds, s, f, m, fpr in main_rows:
        if f is None:   # A-GEM pending (corrected runs not yet available)
            L.append(f'| {DNAME[ds]} | {SNAME[s]} | ' + ' | '.join([PENDING_CELL] * 7) + ' |')
            continue
        mu, sd = ms(f)
        if s == 'rf':
            L.append(f"| {DNAME[ds]} | Random forest (all data) | {mu:.3f} ± {sd:.3f} | {m['A']:.3f} | | | {m['det_A']:.3f} | | {fpr:.3f} |")
        else:
            L.append(f"| {DNAME[ds]} | {SNAME[s]} | {mu:.3f} ± {sd:.3f} | {m['A']:.3f} | {m['FM']:.3f} | {m['plasticity']:.3f} | "
                     f"{m['det_A']:.3f} | {m['det_FM']:.3f} | {fpr:.3f} |")
            P_ = RP.get(DSHORT[ds]) if s == 'er2000' else None
            if P_ is not None:
                ks_ = sorted(P_)
                f_ = np.array([P_[k][1]['final_macro_f1'] for k in ks_]); mu, sd = ms(f_)
                mm = {q: np.mean([P_[k][1][q] for k in ks_]) for q in ('A', 'FM', 'plasticity', 'det_A', 'det_FM')}
                fp_ = np.mean([P_[k][1]['benign_fpr'][-1] for k in ks_])
                L.append(f"| {DNAME[ds]} | ER-2000-pool | {mu:.3f} ± {sd:.3f} | {mm['A']:.3f} | {mm['FM']:.3f} | {mm['plasticity']:.3f} | "
                         f"{mm['det_A']:.3f} | {mm['det_FM']:.3f} | {fp_:.3f} |")
    return '\n'.join(L)


def table_tasks():
    L = ['| Dataset | Task | Attack classes | Training records | Attack test records |', '|---|---|---|---|---|']
    for ds, t, c, ntr, nte in task_rows:
        L.append(f'| {DNAME[ds]} | {t} | {c} | {ntr:,} | {nte:,} |')
    return '\n'.join(L)


def table_orders():
    L = ['| Dataset | ' + ' | '.join(SNAME[s] for s in STRATS_ALL) + ' |', '|---' * (len(STRATS_ALL) + 1) + '|']
    for ds, O in order_rows:
        L.append(f'| {DNAME[ds]} | ' + ' | '.join(f'{np.mean(O[s]):.3f} ({np.min(O[s]):.3f}–{np.max(O[s]):.3f})' if s in O
                                                  else PENDING_CELL for s in STRATS_ALL) + ' |')
    return '\n'.join(L)


def table_oracle():
    L = ['| Dataset | Strategy | Task-0 pre-processing | All-data pre-processing | Difference | Not-yet-learned flagging difference |',
         '|---|---|---|---|---|---|']
    for ds, s, n, b, a, dd, dz in oracle_rows:
        L.append(f'| {DNAME[ds]} | {SNAME[s]} | {b:.3f} | {a:.3f} | {dd:+.3f} | {dz:+.3f} |')
    return '\n'.join(L)


def table_zeroday():
    L = ['| Dataset | Task 1 before learning it (after Task 0) | Task 2 after Task 0 | Task 2 after Task 1, range over strategies | '
         'Benign FPR after Task 0 | Benign FPR after Task 2, range over strategies |', '|---|---|---|---|---|---|']
    for ds, a, b, z1, fpr in zd_rows:
        f_last = [fpr[s][-1] for s in STRATS]
        L.append(f'| {DNAME[ds]} | {a:.3f} | {b:.3f} | {min(z1.values()):.3f}–{max(z1.values()):.3f} | '
                 f"{fpr['naive'][0]:.3f} | {min(f_last):.3f}–{max(f_last):.3f} |")
    return '\n'.join(L)


# ---- recall at a fixed benign FPR (results_p3fpr, run_p3_fixed_fpr.py; re-run of the primary configuration with
# per-record scores; every re-run reproduced the stored confusion matrices). Final stage, threshold at the (1 - alpha)
# quantile of the current task's benign validation scores. Secondary analysis: paired t-tests over five seeds, Holm
# over the six ER-2000 comparisons of each dataset.
RESX = EXP / 'results_p3fpr' / 'fixed_fpr.json'
if RESX.exists():
    from statsmodels.stats.multitest import multipletests
    JX = json.loads(RESX.read_text())
    PX = JX['per_run']
    DSX = {'TON': 'TON_IoT', 'UNSW': 'UNSW_NB15', 'NB': 'N_BaIoT'}
    MX = ('naive', 'ewc', 'lwf', 'agem2', 'er2000', 'er500', 'joint', 'rf_er2000', 'rf_joint')
    assert all(v['all_cm_match'] and v['n_seeds'] == 5 for M in JX['results'].values() for v in M.values())

    def fx(d, m, key, th='cur', a='1pct'):
        rows = sorted(PX[f'{DSX[d]}/{m}'], key=lambda r: r['seed'])
        st = [r['stages'][-1] for r in rows]
        return np.array([x[key] if key in x else x[f'{th}_{a}'][key] for x in st], float)

    fprs, dev = [], []
    for d in DSX:
        for m in MX:
            for a in ('1pct', '5pct'):
                V[f'P3X_{d}_{m}_r{a[0]}'] = f3(fx(d, m, 'recall_seen', a=a).mean())
            V[f'P3X_{d}_{m}_auc'] = f'{fx(d, m, "auc_seen").mean():.4f}'
            V[f'P3X_{d}_{m}_amx_rec'] = f3(fx(d, m, 'argmax_recall_seen').mean())
            V[f'P3X_{d}_{m}_amx_fpr'] = f3(fx(d, m, 'argmax_fpr').mean())
            fprs.append(fx(d, m, 'test_fpr').mean())
            dev.append(abs(fx(d, m, 'recall_seen').mean() - fx(d, m, 'recall_seen', th='upto').mean()))
        er = fx(d, 'er2000', 'recall_seen')
        comp = ('naive', 'ewc', 'lwf', 'agem2', 'joint', 'rf_er2000')
        pv = [stats.ttest_rel(er, fx(d, o, 'recall_seen')).pvalue for o in comp]
        ph = multipletests(pv, method='holm')[1]
        for o, p_, h_ in zip(comp, pv, ph):
            V[f'P3X_{d}_er_vs_{o}_d'] = f'{np.mean(er - fx(d, o, "recall_seen")):+.3f}'
            V[f'P3X_{d}_er_vs_{o}_p'] = pfmt(p_)
            V[f'P3X_{d}_er_vs_{o}_pholm'] = pfmt(h_)
        cnn = [fx(d, m, 'recall_seen').mean() for m in ('naive', 'ewc', 'lwf', 'agem2', 'er2000')]
        V[f'P3X_{d}_cnn5_r1_min'], V[f'P3X_{d}_cnn5_r1_max'] = f3(min(cnn)), f3(max(cnn))
    V['P3X_fpr1_min'], V['P3X_fpr1_max'] = f3(min(fprs)), f3(max(fprs))
    V['P3X_upto_maxdev'] = f3(max(dev))
    # review fix 2026-12-11 (referee M3): a range of operating points (0.5%, 1%, 2%, 5%) with the realised test FPR,
    # and attribution among alerts at the argmax point (stored confusion matrices of the primary runs)
    LV = {'05': '0.5pct', '1': '1pct', '2': '2pct', '5': '5pct'}
    for d in DSX:
        for lv, a in LV.items():
            for m in MX:
                V[f'P3X_{d}_{m}_rr{lv}'] = f3(fx(d, m, 'recall_seen', a=a).mean())
            tf_ = [fx(d, m, 'test_fpr', a=a).mean() for m in MX]
            V[f'P3X_{d}_tfpr{lv}_min'], V[f'P3X_{d}_tfpr{lv}_max'] = f3(min(tf_)), f3(max(tf_))
            er = fx(d, 'er2000', 'recall_seen', a=a)
            for o in ('naive', 'ewc', 'lwf', 'agem2'):
                x = fx(d, o, 'recall_seen', a=a)
                V[f'P3X_{d}_er_vs_{o}_d{lv}'] = f'{np.mean(er - x):+.3f}'
                V[f'P3X_{d}_er_vs_{o}_p{lv}'] = pfmt(stats.ttest_rel(er, x).pvalue) if np.any(er != x) else 'n/a'
            reg = [fx(d, m, 'recall_seen', a=a).mean() for m in ('naive', 'ewc', 'lwf', 'agem2')]
            V[f'P3X_{d}_er_rank{lv}'] = str(1 + sum(r_ > er.mean() for r_ in reg))   # rank of ER-2000 among the five
    tfa = {lv: [fx(d, m, 'test_fpr', a=a).mean() for d in DSX for m in MX] for lv, a in LV.items()}
    for lv in LV:
        V[f'P3X_tfpr{lv}_min'], V[f'P3X_tfpr{lv}_max'] = f3(min(tfa[lv])), f3(max(tfa[lv]))
    ATTR = ('naive', 'ewc', 'lwf', 'agem2', 'er2000', 'joint')
    for ds in DSETS:
        d = DSHORT[ds]
        G_ = load(ds, 'main')
        for s_ in ATTR:
            runs_ = [AGEM_FIX[ds][0][(0, k)][0] for k in range(5)] if s_ == 'agem2' else [G_[s_][(0, k)][0] for k in range(5)]
            va, vo = [], []
            for r_ in runs_:
                cm_ = np.array(r_['stages'][-1]['cm'], float)
                nrm_ = r_['classes'].index('normal')
                att = [c for c in r_['stages'][-1]['seen'] if c != nrm_]
                old = [c for c in r_['stages'][1]['seen'] if c != nrm_]
                va.append(np.trace(cm_[np.ix_(att, att)]) / cm_[np.ix_(att, att)].sum())
                vo.append(np.trace(cm_[np.ix_(old, old)]) / cm_[np.ix_(old, att)].sum())
            V[f'P3X_{d}_{s_}_attr'] = f3(np.mean(va))        # flagged attack records (seen classes) with the right family
            V[f'P3X_{d}_{s_}_attr_old'] = f3(np.mean(vo))    # same, earlier tasks' records only
    ao = lambda s_: [float(V[f'P3X_{d}_{s_}_attr_old']) for d in ('TON', 'UNSW', 'NB')]  # noqa: E731
    V['P3X_attr_old_er_min'], V['P3X_attr_old_er_max'] = f3(min(ao('er2000'))), f3(max(ao('er2000')))
    V['P3X_attr_old_nonreplay_max'] = f3(max(x for s_ in ('naive', 'ewc', 'lwf', 'agem2') for x in ao(s_)))
    V['P3X_attr_old_reg_max'] = f3(max(x for s_ in ('ewc', 'lwf') for x in ao(s_)))

# ---- rework 2026-12 (run_p3_strongcl.py, summary by analyze_p3_strongcl.py): DER++, ER-2000 with nearest-mean-of-
# exemplars (NCM) and weight-aligning (WA) read-outs on the same trained model, and an MLP in place of the 1D-CNN.
# Keys P3S_*. Exploratory: paired t-tests over the five semantic-order seeds, uncorrected p.
RESS = RESF / 'strongcl_summary.json'
if RESS.exists():
    JS = json.loads(RESS.read_text())['runs']
    SNEW = ('derpp', 'er2000_ncm', 'er2000_wa', 'mlp_naive', 'mlp_er2000', 'mlp_er2000p', 'mlp_joint')
    KEYS = {'derpp': 'derpp', 'er2000_ncm': 'ncm', 'er2000_wa': 'wa', 'er2000_rerun': 'errerun', 'mlp_naive': 'mlp_naive',
            'mlp_er2000': 'mlp_er2000', 'mlp_er2000p': 'mlp_er2000p', 'mlp_joint': 'mlp_joint'}
    gam, mlp_rank_ok, derpp_below, ncm_up = [], True, [], []
    for ds in DSETS:
        d = DSHORT[ds]
        runs = JS[ds]
        n_core = sum(r['strategy'] in SNEW + ('er2000_rerun',) for r in runs)
        assert n_core == 56 and all(all(r['er2000_cm_matches_stored']) for r in runs if r['strategy'] == 'er2000_rerun')

        def sem(s, key=None):
            rr = sorted((r for r in runs if r['strategy'] == s and r['order'] == 0), key=lambda r: r['seed'])
            assert [r['seed'] for r in rr] == [0, 1, 2, 3, 4], (ds, s)
            return rr

        def fin(rr, f=lambda st: st['macro_f1']):
            return np.array([f(r['stages'][-1]) for r in rr], float)

        G = load(ds, 'main')
        ref = {s: np.array([G[s][(0, k)][1]['final_macro_f1'] for k in range(5)]) for s in ('naive', 'er2000', 'joint')}
        erp = load_final(ds, 'replayabl', 'er2000p', 5)
        ref['er2000p'] = np.array([erp[(0, k)][1]['final_macro_f1'] for k in range(5)])
        # the re-run ER-2000 is the stored ER-2000 (identical confusion matrices at every stage)
        assert np.allclose(fin(sem('er2000_rerun')), ref['er2000'], atol=1e-9)
        nv, jt = ref['naive'].mean(), ref['joint'].mean()
        for s in SNEW + ('er2000_rerun',):
            rr, k = sem(s), KEYS[s]
            f1 = fin(rr)
            V[f'P3S_{d}_{k}_f1'] = f3(f1.mean())
            V[f'P3S_{d}_{k}_f1_sd'] = f3(f1.std(ddof=1))
            V[f'P3S_{d}_{k}_fpr_final'] = f3(fin(rr, lambda st: st['fpr']).mean())
            V[f'P3S_{d}_{k}_Rlast_t2'] = f3(fin(rr, lambda st: st['R'][2]).mean())
            V[f'P3S_{d}_{k}_old_cls'] = f3(fin(rr, lambda st: np.mean(st['R'][:2])).mean())
            V[f'P3S_{d}_{k}_old_det'] = f3(fin(rr, lambda st: np.mean(st['Rd'][:2])).mean())
            for a in ('1pct', '5pct'):
                V[f'P3S_{d}_{k}_r{a[0]}'] = f3(fin(rr, lambda st: st[f'cur_{a}']['recall_seen']).mean())
            for lv, a in (('05', '0.5pct'), ('2', '2pct')):
                if f'cur_{a}' in rr[0]['stages'][-1]:
                    V[f'P3S_{d}_{k}_rr{lv}'] = f3(fin(rr, lambda st: st[f'cur_{a}']['recall_seen']).mean())
            V[f'P3S_{d}_{k}_amx_rec'] = f3(fin(rr, lambda st: st['argmax_recall_seen']).mean())
            if not s.startswith('mlp'):
                V[f'P3S_{d}_{k}_gap_closed'] = pct(100 * (f1.mean() - nv) / (jt - nv))
        # DER++, NCM, WA against ER-2000 (same seeds; NCM/WA are read-outs of the same ER-2000 model)
        er = fin(sem('er2000_rerun'))
        er_r1 = fin(sem('er2000_rerun'), lambda st: st['cur_1pct']['recall_seen'])
        er_fpr = fin(sem('er2000_rerun'), lambda st: st['fpr'])
        for s in ('derpp', 'er2000_ncm', 'er2000_wa'):
            k, x = KEYS[s], fin(sem(s))
            V[f'P3S_{d}_{k}_vs_er_d'] = f'{np.mean(x - er):+.3f}'
            V[f'P3S_{d}_{k}_vs_er_ci'] = ci95(x - er)
            V[f'P3S_{d}_{k}_vs_er_p'] = pfmt(stats.ttest_rel(x, er).pvalue)
            xr = fin(sem(s), lambda st: st['cur_1pct']['recall_seen'])
            V[f'P3S_{d}_{k}_r1_vs_er_d'] = f'{np.mean(xr - er_r1):+.3f}'
            V[f'P3S_{d}_{k}_r1_vs_er_p'] = pfmt(stats.ttest_rel(xr, er_r1).pvalue) if np.any(xr != er_r1) else 'n/a'
            xf = fin(sem(s), lambda st: st['fpr'])
            V[f'P3S_{d}_{k}_fpr_vs_er_d'] = f'{np.mean(xf - er_fpr):+.3f}'
            V[f'P3S_{d}_{k}_fpr_vs_er_p'] = pfmt(stats.ttest_rel(xf, er_fpr).pvalue)
        # review fixes 2026-12-11: DER++ ablations (alpha = 0; DER-on-ER; wide beta grid) and NCM with the max-cosine score
        for s, k in (('derpp_a0', 'derppa0'), ('der_er', 'derer'), ('derpp_wide', 'derppw'),
                     ('derpp_a0k', 'derppa0k'), ('der_er0k', 'dererk')):   # round 2: alpha = 0 with the extra pass kept
            if sum(r['strategy'] == s and r['order'] == 0 for r in runs) < 5:   # all five seeds or nothing
                continue
            rr = sem(s); x = fin(rr)
            V[f'P3S_{d}_{k}_f1'], V[f'P3S_{d}_{k}_f1_sd'] = f3(x.mean()), f3(x.std(ddof=1))
            V[f'P3S_{d}_{k}_gap_closed'] = pct(100 * (x.mean() - nv) / (jt - nv))
            V[f'P3S_{d}_{k}_fpr_final'] = f3(fin(rr, lambda st: st['fpr']).mean())
            V[f'P3S_{d}_{k}_old_cls'] = f3(fin(rr, lambda st: np.mean(st['R'][:2])).mean())
            V[f'P3S_{d}_{k}_Rlast_t2'] = f3(fin(rr, lambda st: st['R'][2]).mean())
            V[f'P3S_{d}_{k}_r1'] = f3(fin(rr, lambda st: st['cur_1pct']['recall_seen']).mean())
            refs_ = [('er', er), ('erp', ref['er2000p']), ('derpp', fin(sem('derpp')))]
            if sum(r['strategy'] == 'der_er0k' and r['order'] == 0 for r in runs) == 5:
                refs_.append(('dererk', fin(sem('der_er0k'))))
            for nm, ref_x in refs_:
                V[f'P3S_{d}_{k}_vs_{nm}_d'] = f'{np.mean(x - ref_x):+.3f}'
                V[f'P3S_{d}_{k}_vs_{nm}_ci'] = ci95(x - ref_x)
                V[f'P3S_{d}_{k}_vs_{nm}_p'] = pfmt(stats.ttest_rel(x, ref_x).pvalue)
        x = fin(sem('derpp'))
        V[f'P3S_{d}_derpp_vs_erp_d'] = f'{np.mean(x - ref["er2000p"]):+.3f}'
        V[f'P3S_{d}_derpp_vs_erp_p'] = pfmt(stats.ttest_rel(x, ref['er2000p']).pvalue)
        if any(r['strategy'] == 'er2000_ncmmax' for r in runs):
            rr = sem('er2000_ncmmax')
            assert all(all(json.loads(f.read_text())['ncm_cm_matches_stored'])
                       for f in (RESF / ds / 'strongcl').glob('er2000_ncmmax_o0_s*.json')), ds
            for lv, a in (('05', '0.5pct'), ('1', '1pct'), ('2', '2pct'), ('5', '5pct')):
                xr = fin(rr, lambda st: st[f'cur_{a}']['recall_seen'])
                er_ = fin(sem('er2000_rerun'), lambda st: st[f'cur_{a}']['recall_seen'])
                V[f'P3S_{d}_ncmmax_rr{lv}'] = f3(xr.mean())
                V[f'P3S_{d}_ncmmax_vs_er_d{lv}'] = f'{np.mean(xr - er_):+.3f}'
                V[f'P3S_{d}_ncmmax_vs_er_p{lv}'] = pfmt(stats.ttest_rel(xr, er_).pvalue) if np.any(xr != er_) else 'n/a'
            V[f'P3S_{d}_ncmmax_tfpr1'] = f3(fin(rr, lambda st: st['cur_1pct']['test_fpr']).mean())
        if (RESF / ds / 'strongcl' / 'tuned_derpp_wide.json').exists():
            hw = json.loads((RESF / ds / 'strongcl' / 'tuned_derpp_wide.json').read_text())
            V[f'P3S_{d}_derppw_alpha'], V[f'P3S_{d}_derppw_beta'] = f'{hw["alpha"]:g}', f'{hw["beta"]:g}'
            V[f'P3S_{d}_derer_alpha'] = f'{hw["der_er_alpha"]:g}'
            ho = json.loads((RESF / ds / 'strongcl' / 'tuned_derpp.json').read_text())
            V[f'P3S_{d}_derppw_changed'] = 'no' if (hw['alpha'], hw['beta']) == (ho['alpha'], ho['beta']) else 'yes'
        derpp_below.append(np.mean(fin(sem('derpp')) - er) < 0)
        ncm_up.append(np.mean(fin(sem('er2000_ncm')) - er))
        V[f'P3S_{d}_derpp_vs_naive_d'] = f'{np.mean(fin(sem("derpp")) - ref["naive"]):+.3f}'
        V[f'P3S_{d}_derpp_vs_naive_p'] = pfmt(stats.ttest_rel(fin(sem('derpp')), ref['naive']).pvalue)
        hp = json.loads((RESF / ds / 'strongcl' / 'tuned_derpp.json').read_text())
        V[f'P3S_{d}_derpp_alpha'], V[f'P3S_{d}_derpp_beta'] = f'{hp["alpha"]:g}', f'{hp["beta"]:g}'
        gam += [g for r in runs if r['strategy'] == 'er2000_wa' for g in r.get('wa_gamma', [])[1:] if g is not None]
        # random orders: DER++, NCM, WA (one seed per order) against the stored strategies of the same order
        O = load(ds, 'orders')
        O.pop('agem', None)
        O['agem2'] = AGEM_FIX[ds][1]
        ords = sorted({o for o, _ in O['naive']})
        of = {s: {o: np.mean([m['final_macro_f1'] for (oo, _), (_, m) in O[s].items() if oo == o]) for o in ords}
              for s in ('naive', 'ewc', 'lwf', 'agem2', 'er2000', 'joint')}
        for s in ('derpp', 'er2000_ncm', 'er2000_wa'):
            rr = {r['order']: r['stages'][-1]['macro_f1'] for r in runs if r['strategy'] == s and r['order'] > 0}
            assert sorted(rr) == ords
            k = KEYS[s]
            V[f'P3S_{d}_{k}_orders_f1'] = f3(np.mean(list(rr.values())))
            V[f'P3S_{d}_{k}_orders_beats_er'] = f'{sum(rr[o] > of["er2000"][o] for o in ords)}/{len(ords)}'
            V[f'P3S_{d}_{k}_orders_beats_nonreplay'] = \
                f'{sum(rr[o] > max(of[x][o] for x in ("naive", "ewc", "lwf", "agem2")) for o in ords)}/{len(ords)}'
        # MLP: same strategy ranking? and against the CNN, same seeds
        mf = {s: fin(sem(f'mlp_{s}')).mean() for s in ('naive', 'er2000', 'er2000p', 'joint')}
        mlp_rank_ok &= mf['naive'] < mf['er2000'] < mf['er2000p'] < mf['joint']
        for s in ('naive', 'er2000', 'er2000p', 'joint'):
            x = fin(sem(f'mlp_{s}'))
            V[f'P3S_{d}_mlp_{s}_vs_cnn_d'] = f'{np.mean(x - ref[s]):+.3f}'
            V[f'P3S_{d}_mlp_{s}_vs_cnn_p'] = pfmt(stats.ttest_ind(x, ref[s], equal_var=False).pvalue)   # Welch: seeds not paired across networks
        V[f'P3S_{d}_mlp_er2000_gap_closed'] = pct(100 * (mf['er2000'] - mf['naive']) / (mf['joint'] - mf['naive']))
        V[f'P3S_{d}_mlp_params'] = f"{sem('mlp_joint')[0]['params']:,}"
    V['P3S_derpp_below_er_all'] = 'yes' if all(derpp_below) else 'no'
    V['P3S_ncm_gain_min'], V['P3S_ncm_gain_max'] = f3(min(ncm_up)), f3(max(ncm_up))
    V['P3S_ncmmax_ntests'] = str(sum(V.get(f'P3S_{d}_ncmmax_vs_er_p{lv}', 'n/a') != 'n/a'
                                     for d in ('TON', 'UNSW', 'NB') for lv in ('05', '1', '2', '5')))
    V['P3S_wa_gamma_min'], V['P3S_wa_gamma_max'] = f'{min(gam):.2f}', f'{max(gam):.2f}'
    V['P3S_wa_gamma_all_above1'] = 'yes' if min(gam) > 1 else 'no'
    V['P3S_wa_gamma_n'], V['P3S_wa_gamma_n_above1'] = str(len(gam)), str(sum(g > 1 for g in gam))
    V['P3S_mlp_rank_holds'] = 'yes' if mlp_rank_ok else 'no'
    more = [int(V[f'P3S_{d}_mlp_params'].replace(',', '')) / int(V[f'{d}_params'].replace(',', '')) - 1 for d in ('TON', 'UNSW', 'NB')]
    V['P3S_mlp_params_more_min'], V['P3S_mlp_params_more_max'] = pct(100 * min(more)), pct(100 * max(more))
    V['P3S_done'] = 'yes'

# ---- review round 2 (2026-12-11): keys P3R_*. Both replay configurations reported side by side (ER-2000 = minibatch
# mixing, ER-2000-pool = memory added once to the pool); uncertainty of the gap-closure ratios; per-order closure;
# fixed-FPR recall split into earlier tasks and the newest task; standardised partial AUC (FPR <= 0.05).
BOOT = np.random.default_rng(20261212)
for d in D3:
    G, seeds = GALL[d]
    gf = lambda s_: np.array([G[s_][k][1]['final_macro_f1'] for k in seeds])  # noqa: E731
    nvv, jtv = gf('naive'), gf('joint')
    cands = {'er2000': gf('er2000')}
    if RP[d] is not None:
        cands['er2000p'] = np.array([RP[d][k][1]['final_macro_f1'] for k in seeds])
    for s_, x in cands.items():
        # paired bootstrap over seeds (same resampled seeds for fine-tuning, the strategy and joint retraining)
        bs = []
        for _ in range(10000):
            i = BOOT.integers(0, len(seeds), len(seeds))
            den = jtv[i].mean() - nvv[i].mean()
            if den > 0:
                bs.append(100 * (x[i].mean() - nvv[i].mean()) / den)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        V[f'P3R_{d}_{s_}_gap_ci'] = f'{pct(lo)}–{pct(hi)}'
    V[f'P3R_{d}_er2000p_gap_closed'] = V.get(f'P3F_{d}_er2000p_gap_closed', 'n/a')
    # per-order closure (one run per random order)
    ds_ = SH2DS[d]
    O = load(ds_, 'orders'); O.pop('agem', None)
    OP = load_final(ds_, 'orders', 'er2000p', 4)
    ords = sorted({o for o, _ in O['naive']})
    of = lambda S_, o: np.mean([m['final_macro_f1'] for (oo, _), (_, m) in S_.items() if oo == o])  # noqa: E731
    clo = {s_: [100 * (of(O[s_], o) - of(O['naive'], o)) / (of(O['joint'], o) - of(O['naive'], o)) for o in ords]
           for s_ in ('er2000',)}
    if OP is not None:
        clo['er2000p'] = [100 * (of(OP, o) - of(O['naive'], o)) / (of(O['joint'], o) - of(O['naive'], o)) for o in ords]
        fp_ = [of(OP, o) for o in ords]
        V[f'P3R_{d}_er2000p_orders_f1'] = f3(np.mean(fp_))
        on_, oj_ = np.mean([of(O['naive'], o) for o in ords]), np.mean([of(O['joint'], o) for o in ords])
        V[f'P3R_{d}_er2000p_orders_gap_closed'] = pct(100 * (np.mean(fp_) - on_) / (oj_ - on_))
        nonrep = [max(of(O[s_], o) for s_ in ('naive', 'ewc', 'lwf')) if AGEM_FIX[ds_][1] is None else
                  max([of(O[s_], o) for s_ in ('naive', 'ewc', 'lwf')] + [of(AGEM_FIX[ds_][1], o)]) for o in ords]
        V[f'P3R_{d}_er2000p_orders_beats_nonreplay'] = f'{sum(f > n for f, n in zip(fp_, nonrep))}/{len(ords)}'
        V[f'P3R_{d}_er2000p_orders_beats_er'] = f'{sum(of(OP, o) > of(O["er2000"], o) for o in ords)}/{len(ords)}'
    for s_, c in clo.items():
        V[f'P3R_{d}_{s_}_orders_gap_min'], V[f'P3R_{d}_{s_}_orders_gap_max'] = pct(min(c)), pct(max(c))
for s_ in ('er2000', 'er2000p'):
    ks_ = [f'P3R_{d}_{s_}_orders_gap_min' for d in D3]
    if all(k in V for k in ks_):
        V[f'P3R_{s_}_orders_gap_min'] = pct(min(float(V[k]) for k in ks_))
if all(f'P3F_{d}_er2000p_gap_closed' in V for d in D3):
    g_ = [float(V[f'P3F_{d}_er2000p_gap_closed']) for d in D3]
    V['P3R_er2000p_gap_min'], V['P3R_er2000p_gap_max'] = pct(min(g_)), pct(max(g_))
if all(f'P3R_{d}_er2000p_orders_gap_closed' in V for d in D3):
    g_ = [float(V[f'P3R_{d}_er2000p_orders_gap_closed']) for d in D3]
    V['P3R_er2000p_orders_gap_min'], V['P3R_er2000p_orders_gap_max'] = pct(min(g_)), pct(max(g_))
    V['P3R_er2000p_orders_done'] = 'yes'

if RESX.exists():
    MR = tuple(m for m in MX) + (('er2000p',) if all(f'{DSX[d]}/er2000p' in PX for d in DSX) else ())
    V['P3R_fpr_pool_done'] = 'yes' if 'er2000p' in MR else 'no'
    for lv, a in LV.items():
        V[f'P3R_upto_maxdev{lv}'] = f3(max(abs(fx(d, m, 'recall_seen', a=a).mean() - fx(d, m, 'recall_seen', th='upto', a=a).mean())
                                          for d in DSX for m in MR))
        tf_ = [fx(d, m, 'test_fpr', a=a).mean() for d in DSX for m in MR]
        V[f'P3R_tfpr{lv}_min'], V[f'P3R_tfpr{lv}_max'] = f3(min(tf_)), f3(max(tf_))
    for d in DSX:
        for m in MR:
            V[f'P3R_{d}_{m}_pauc5'] = f3(fx(d, m, 'pauc5_seen').mean())
            V[f'P3R_{d}_{m}_auc'] = f'{fx(d, m, "auc_seen").mean():.3f}'
            for lv, a in LV.items():
                V[f'P3R_{d}_{m}_rr{lv}'] = f3(fx(d, m, 'recall_seen', a=a).mean())
                V[f'P3R_{d}_{m}_ro{lv}'] = f3(fx(d, m, 'recall_old', a=a).mean())
                V[f'P3R_{d}_{m}_rn{lv}'] = f3(fx(d, m, 'recall_new', a=a).mean())
        for rep in [r_ for r_ in ('er2000', 'er2000p') if r_ in MR]:
            for o in ('naive', 'ewc', 'lwf', 'agem2'):
                for key, tag in (('recall_old', 'old'), ('recall_new', 'new'), ('pauc5_seen', 'pauc')):
                    for lv, a in (LV.items() if tag != 'pauc' else [('', '1pct')]):
                        x, y = fx(d, rep, key, a=a), fx(d, o, key, a=a)
                        V[f'P3R_{d}_{rep}_vs_{o}_{tag}_d{lv}'] = f'{np.mean(x - y):+.3f}'
                        V[f'P3R_{d}_{rep}_vs_{o}_{tag}_p{lv}'] = pfmt(stats.ttest_rel(x, y).pvalue) if np.any(x != y) else 'n/a'
        # ranges over the four non-replay CNN strategies
        for lv, a in LV.items():
            ro = [fx(d, o, 'recall_old', a=a).mean() for o in ('naive', 'ewc', 'lwf', 'agem2')]
            rn = [fx(d, o, 'recall_new', a=a).mean() for o in ('naive', 'ewc', 'lwf', 'agem2')]
            V[f'P3R_{d}_nonrep_ro{lv}_min'], V[f'P3R_{d}_nonrep_ro{lv}_max'] = f3(min(ro)), f3(max(ro))
            V[f'P3R_{d}_nonrep_rn{lv}_min'], V[f'P3R_{d}_nonrep_rn{lv}_max'] = f3(min(rn)), f3(max(rn))
        pa = [fx(d, o, 'pauc5_seen').mean() for o in ('naive', 'ewc', 'lwf', 'agem2')]
        V[f'P3R_{d}_nonrep_pauc_min'], V[f'P3R_{d}_nonrep_pauc_max'] = f3(min(pa)), f3(max(pa))
    # attribution among alerts for the pooled configuration (argmax point, stored confusion matrices)
    if all(RP[d] is not None for d in D3):
        for d in D3:
            vo = []
            for k in sorted(RP[d]):
                r_ = RP[d][k][0]
                cm_ = np.array(r_['stages'][-1]['cm'], float); nrm_ = r_['classes'].index('normal')
                att = [c for c in r_['stages'][-1]['seen'] if c != nrm_]
                old = [c for c in r_['stages'][1]['seen'] if c != nrm_]
                vo.append(np.trace(cm_[np.ix_(old, old)]) / cm_[np.ix_(old, att)].sum())
            V[f'P3R_{d}_er2000p_attr_old'] = f3(np.mean(vo))
        ap_ = [float(V[f'P3R_{d}_er2000p_attr_old']) for d in D3]
        V['P3R_attr_old_erp_min'], V['P3R_attr_old_erp_max'] = f3(min(ap_)), f3(max(ap_))
        both = [float(V[f'P3X_{d}_er2000_attr_old']) for d in D3] + ap_
        V['P3R_attr_old_rep_min'], V['P3R_attr_old_rep_max'] = f3(min(both)), f3(max(both))

for d in ('TON', 'UNSW', 'NB'):
    f1 = [float(V[f'{d}_{s}_fpr_t1']) for s in STRATS if s != 'agem']
    V[f'{d}_fpr_t1_min_noagem'], V[f'{d}_fpr_t1_max_noagem'] = f3(min(f1)), f3(max(f1))
V['oracle_ci_bound_TU'] = f3(max(abs(float(b)) for d in ('TON', 'UNSW') for s in ('naive', 'er2000', 'joint')
                                 for b in V[f'{d}_{s}_oracle_ci'].strip('[]').split(', ')))
V['oracle_max_abs'] = f3(max(abs(r[5]) for r in oracle_rows))
V['oracle_zd_max_abs'] = f3(max(abs(r[6]) for r in oracle_rows))
def table_fixedfpr():
    """Round 2: recall after the last task at a matched benign FPR (current-task benign validation quantile)."""
    if not RESX.exists():
        return PENDING_CELL
    L = ['| Dataset | Strategy | Earlier tasks, 1% | Newest task, 1% | All seen, 0.5% | All seen, 1% | All seen, 5% | Partial AUC (FPR ≤ 0.05) |',
         '|---|---|---|---|---|---|---|---|']
    order = ('naive', 'ewc', 'lwf', 'agem2', 'er500', 'er2000', 'er2000p', 'joint', 'rf_er2000')
    nm = dict(SNAME, agem2='A-GEM', rf_er2000='RF + memory')
    for d in DSX:
        for m in order:
            if f'P3R_{d}_{m}_ro1' not in V:
                continue
            L.append(f"| {SHORTNAME[d]} | {nm[m]} | {V[f'P3R_{d}_{m}_ro1']} | {V[f'P3R_{d}_{m}_rn1']} | {V[f'P3R_{d}_{m}_rr05']} | "
                     f"{V[f'P3R_{d}_{m}_rr1']} | {V[f'P3R_{d}_{m}_rr5']} | {V[f'P3R_{d}_{m}_pauc5']} |")
    return '\n'.join(L)


if V.get('P3S_done') == 'yes':
    V['P3S_wa_absmax'] = f3(max(abs(float(V[f'P3S_{d}_wa_vs_er_d'])) for d in D3))
    if all(f'P3S_{d}_derppa0k_vs_derpp_d' in V and f'P3S_{d}_derer_vs_dererk_d' in V for d in D3):
        # verdict on the logit term once the controls with the extra pass kept exist (exploratory, uncorrected p)
        lo_hurt = [d for d in D3 if float(V[f'P3S_{d}_derppa0k_vs_derpp_d']) > 0 and pv_(V[f'P3S_{d}_derppa0k_vs_derpp_p']) < 0.05]
        lo_help = [d for d in D3 if float(V[f'P3S_{d}_derppa0k_vs_derpp_d']) < 0 and pv_(V[f'P3S_{d}_derppa0k_vs_derpp_p']) < 0.05]
        er_help = [d for d in D3 if float(V[f'P3S_{d}_derer_vs_dererk_d']) > 0 and pv_(V[f'P3S_{d}_derer_vs_dererk_p']) < 0.05]
        er_hurt = [d for d in D3 if float(V[f'P3S_{d}_derer_vs_dererk_d']) < 0 and pv_(V[f'P3S_{d}_derer_vs_dererk_p']) < 0.05]
        parts = []
        parts.append('Within DER++ the logit term ' + (f'lowered macro-F1 on {names(lo_hurt)}' if lo_hurt else 'made no clear difference')
                     + (f' and raised it on {names(lo_help)}' if lo_help else ''))
        parts.append('added to the ER-2000 loss it ' + (f'raised macro-F1 on {names(er_help)}' if er_help else
                                                         (f'lowered macro-F1 on {names(er_hurt)}' if er_hurt else 'made no clear difference')))
        if not (lo_hurt or lo_help or er_help or er_hurt):
            V['P3S_derpp_ctrl_verdict'] = ('With the pass held fixed, the logit term made no clear difference either within DER++ or added '
                                           'to the ER-2000 loss, so matching stored outputs added nothing measurable to replaying labelled records.')
        else:
            V['P3S_derpp_ctrl_verdict'] = '; '.join(parts) + '.'
        V['P3S_ctrl_done'] = 'yes'


V['table:main'] = table_main()
V['table:fixedfpr'] = table_fixedfpr()
if 'P3R_TON_er2000p_rn1' in V:
    V['P3R_TON_er2000p_new_gap_max'] = f3(max(float(V[f'P3R_TON_{o}_rn1']) for o in ('naive', 'ewc', 'lwf', 'agem2')) - float(V['P3R_TON_er2000p_rn1']))
V['table:tasks'] = table_tasks()
V['table:orders'] = table_orders()
V['table:oracle'] = table_oracle()
V['table:zeroday'] = table_zeroday()

if __name__ == '__main__':
    OUT_JSON.write_text(json.dumps(V, indent=1, ensure_ascii=False), encoding='utf-8')
    for k, v in V.items():
        if k.startswith('table:'):
            print(f'\n{k}\n{v}')
    print()
    print(json.dumps({k: v for k, v in V.items() if not k.startswith('table:')}, indent=0, ensure_ascii=False))
