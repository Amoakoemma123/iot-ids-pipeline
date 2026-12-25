"""P5 JCST paper: every number in the text comes from here. Reads the analysis summaries of the pipeline
(experiments/paper5_xai/which_summary*.json, dose_summary*.json); summarises CIC-IDS2017 XGBoost from its run files
when all five seeds exist. Writes values.tex (macros), table_main.tex, table_dose.tex, table_clean.tex, values_p5.json.
Run from this folder:  python p5_values.py
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PIPE = HERE.parents[2]          # repository root
X = PIPE / 'experiments' / 'paper5_xai'
sys.path.insert(0, str(X)); sys.path.insert(0, str(PIPE))
import analyse_p5_which as A

RULES = ['min', 'any', 'worst', 'maxk', 'cov']
ALL = ['original'] + RULES
DS = {'TON': 'TON_IoT', 'UNSW': 'UNSW_NB15', 'CIC': 'CICIDS2017_P2', 'NSL': 'NSL_KDD_NAMED'}
NAME = {'TON': 'TON-IoT', 'UNSW': 'UNSW-NB15', 'CIC': 'CIC-IDS2017', 'NSL': 'NSL-KDD'}
RULE_TXT = {'original': 'none', 'min': 'minimal', 'any': 'uniform', 'worst': 'worst-case', 'maxk': 'largest', 'cov': 'coverage'}
ATT = {'Exh': 'exhaustive', 'Gre': 'greedy'}

V = {}
def put(k, v):
    V[k] = v

def pct(x): return f'{100 * x:.1f}'
def pp(x):
    t = f'{100 * x:.1f}'
    return '0.0' if t in ('0.0', '-0.0') else (t if not t.startswith('-') else '$-$' + t[1:])

# ---- stage 1 summaries ---------------------------------------------------------------------------------------
summ = {}
s1 = json.load(open(X / 'which_summary.json'))['cells']
for s in s1:
    code = {v: k for k, v in DS.items()}[s['dataset']]
    summ[(code, s['model'])] = s
for code in ('CIC', 'NSL'):
    summ[(code, 'rf')] = json.load(open(X / f'which_summary_{DS[code]}.json'))
A.ATT = ('exhaustive', 'greedy')
for code in ('CIC', 'NSL'):
    if len(sorted((X / 'results_guided' / DS[code]).glob('seed*/which_xgb.json'))) == 5:
        summ[(code, 'xgb')] = A.summarise(DS[code], 'xgb', np.random.default_rng(0))
put('CICxgbDone', 'yes' if ('CIC', 'xgb') in summ else 'no')

for (code, m), s in summ.items():
    p = f'{code}{m}'
    put(p + 'Nseeds', str(len(s['seeds']))); put(p + 'Nq', f"{s['n_query']:,}")
    put(p + 'Nsig', f"{s['E_diversity']['n_sig']:.0f}")
    for r in ALL:
        R = r.capitalize()
        put(p + 'Fone' + R, f"{s['clean'][r]['macro_f1']:.3f}")
        put(p + 'Fpr' + R, f"{100 * s['clean'][r]['benign_fpr']:.2f}")
        for a, att in ATT.items():
            put(p + a + R, pct(s['success'][att][r]))
    for a, att in ATT.items():
        for r in RULES[1:]:
            d = s['vs_min'][att][r]; R = r.capitalize()
            put(p + a + R + 'VsMin', pp(-d['diff'])); put(p + a + R + 'VsMinLo', pp(-d['hi'])); put(p + a + R + 'VsMinHi', pp(-d['lo']))
        for r in ('worst', 'maxk', 'cov'):
            d = s['vs_any'][att][r]; R = r.capitalize()
            put(p + a + R + 'VsAny', pp(-d['diff'])); put(p + a + R + 'VsAnyLo', pp(-d['hi'])); put(p + a + R + 'VsAnyHi', pp(-d['lo']))
    for r in RULES:
        put(p + 'Kpick' + r.capitalize(), f"{s['k_pick'][r]:.2f}")
    # largest clean macro-F1 drop over the rules
    put(p + 'FoneDropMax', f"{max(s['clean']['original']['macro_f1'] - s['clean'][r]['macro_f1'] for r in RULES):.3f}")

a2 = [s['success']['a2pm']['original'] for (c, m), s in summ.items() if 'a2pm' in s['success']]
put('AtwopmMaxOriginal', pct(max(a2)))

# ---- dose response -------------------------------------------------------------------------------------------
dose = {'TON': json.load(open(X / 'dose_summary.json')),
        'CIC': json.load(open(X / f'dose_summary_{DS["CIC"]}.json')),
        'NSL': json.load(open(X / f'dose_summary_{DS["NSL"]}.json'))}
dose_x = {c + 'x': json.load(open(X / f'dose_summary_{DS[c]}_xgb.json')) for c in ('TON', 'CIC', 'NSL')}
for code, d in list(dose.items()) + list(dose_x.items()):
    for lv, L in d['levels'].items():
        q = f'{code}L{"I" * int(lv)}'
        put(q + 'Nsig', f"{L['n_sig']:.0f}")
        for r in ALL:
            put(q + r.capitalize(), pct(L['exhaustive'][r]))
        put(q + 'Added', f"{L['n_added']:.0f}")
        for r in RULES[1:]:
            put(q + r.capitalize() + 'Gain', pp(L['exhaustive']['min'] - L['exhaustive'][r]))
            m = L['exhaustive']['min']
            put(q + r.capitalize() + 'Rel', f"{100 * (m - L['exhaustive'][r]) / m:.0f}" if m > 0.02 else 'n/a')
    for r in RULES[1:]:
        t = d['trend'][f'exhaustive_{r}']; R = r.capitalize()
        put(f'{code}Rho{R}', f"{t['rho']:+.2f}".replace('+', '$+$').replace('-', '$-$'))
        put(f'{code}P{R}', f"$p={t['p']:.2g}$" if t['p'] >= 1e-3 else '$p<0.001$')
        put(f'{code}Up{R}', f"{t['n_seed_up']}/{t['n_seed']}")

# ---- design constants and dataset facts, read from the code and the data files --------------------------------
import inspect
from experiments.paper5_xai import run_xai_v3 as X3, run_p5_rsa as RSA, run_xai_guided as XG, run_xai_guided_controls as XC
from src.models import random_forest as RFM
put('NGenDonor', str(RSA.N_GEN_DONOR)); put('NDonor', str(XG.N_DONOR)); put('NDonorExh', str(XC.N_DONOR_EXH))
put('NDonorExhTotal', str(XG.N_DONOR + XC.N_DONOR_EXH)); put('NHardGen', str(X3.N_HARD_GEN)); put('NQueryCls', str(2 * X3.N_CF))
put('NBoot', f'{A.B:,}'); put('SupportN', f"{inspect.signature(X3.Support.__init__).parameters['n'].default:,}")
put('QueriesThree', f'{(2 ** 3 - 1) * RSA.N_GEN_DONOR:,}')
rfsig = inspect.signature(RFM.build_rf).parameters
put('RFTrees', str(rfsig['n_estimators'].default))
src = inspect.getsource(RFM.build_rf); import re as _re
put('RFDepth', _re.search(r'max_depth=(\d+)', src).group(1))
put('XGBTrees', str(XC.XGB_PARAMS['n_estimators'])); put('XGBDepth', str(XC.XGB_PARAMS['max_depth']))
cic = json.load(open(HERE / 'cicids2017_p2.json'))
put('CICRows', f"{cic['rows_out']:,}"); put('CICCapBenign', f"{cic['caps']['normal']:,}"); put('CICCapAttack', f"{cic['caps']['attack']:,}")
put('CICDupRemoved', f"{cic['duplicates_removed']:,}"); put('CICAttackClasses', str(len(cic['out_counts']) - 1))
dropped = [c for c in cic['raw_counts'] if c not in cic['out_counts'] and c != 'BENIGN' and not c.startswith('Web Attack')]
put('CICNDropped', str(len(dropped)))
put('CICDropMax', str(max(cic['raw_counts'][c] for c in dropped)))
FACTS = json.load(open(HERE / 'data_facts.json'))   # counts from local files not in the repo
for k, v in FACTS.items():
    if not k.startswith('_'):
        put(k, v)

# ---- comparison with published defences, two rounds, ablation, leaf coverage (compare.json) ------------------
CMP_ARMS = ['cov_min', 'r2_min', 'r2_any', 'r2_worst', 'r2_cov', 'at_greedy', 'a2pm', 'groot']
cmp = {}
for code in ('CIC', 'TON', 'UNSW'):
    root = X / 'results_guided' / DS[code]
    runs = []
    for wf in sorted(root.glob('seed*/which.json')):
        cf = wf.parent / 'compare.json'
        if not cf.exists():
            continue
        w, c = json.load(open(wf)), json.load(open(cf))
        assert w['test_idx'] == c['test_idx']
        runs.append((w, c))
    if not runs:
        continue
    def succ(w, c, arm, att):
        src_ = c if arm in c['detected'] else w
        det = np.array(src_['detected'][arm]); ev = np.array(src_['attacks'][att][arm])
        return ((~det) | (det & ev)).astype(float)
    def bdiff(a, b, att, rng=np.random.default_rng(0)):
        d = [succ(w, c, a, att) - succ(w, c, b, att) for w, c in runs]
        pt = float(np.mean(np.concatenate(d)))
        bs = [np.mean(np.concatenate([x[rng.integers(0, len(x), len(x))] for x in d])) for _ in range(A.B)]
        up = sum(int((np.mean(x) < 0)) for x in d)     # seeds in which a has lower success than b
        return pt, float(np.quantile(bs, .025)), float(np.quantile(bs, .975)), up
    arms = ['original', 'min', 'any', 'worst', 'cov'] + [a for a in CMP_ARMS if all(a in c['detected'] for _, c in runs)]
    S = {(a, att): float(np.mean(np.concatenate([succ(w, c, a, att) for w, c in runs]))) for a in arms for att in ATT.values()}
    def fpr(a):
        return float(np.mean([(c if a in c['clean'] else w)['clean'][a]['benign_fpr'] for w, c in runs]))
    def f1(a):
        v = [(c if a in c['clean'] else w)['clean'][a]['macro_f1'] for w, c in runs]
        return None if v[0] is None else float(np.mean(v))
    cmp[code] = dict(n=len(runs), S=S, arms=arms, fpr={a: fpr(a) for a in arms}, f1={a: f1(a) for a in arms})
    p = f'{code}cmp'
    put(p + 'Nseeds', str(len(runs)))
    for a in arms:
        Rn = a.replace('_', '').capitalize()
        for k, att in ATT.items():
            put(p + k + Rn, pct(S[(a, att)]))
        put(p + 'Fpr' + Rn, f"{100 * fpr(a):.2f}")
        if f1(a) is not None:
            put(p + 'Fone' + Rn, f"{f1(a):.3f}")
    pairs = [('cov', 'at_greedy'), ('cov', 'a2pm'), ('cov', 'groot'), ('cov_min', 'min'), ('r2_cov', 'r2_min'),
             ('r2_min', 'min'), ('r2_cov', 'cov'), ('r2_cov', 'r2_worst'), ('r2_cov', 'r2_any')]
    for a, b in pairs:
        if a in arms and b in arms:
            for k, att in ATT.items():
                pt, lo, hi, up = bdiff(a, b, att)
                q = p + k + a.replace('_', '').capitalize() + 'Vs' + b.replace('_', '').capitalize()
                put(q, pp(-pt)); put(q + 'Lo', pp(-hi)); put(q + 'Hi', pp(-lo)); put(q + 'Seeds', f'{up}/{len(runs)}')
    for r in ('min', 'any', 'worst', 'maxk', 'cov', 'cov_min'):
        L = [c['info']['leaf'][r] for _, c in runs]
        Rn = r.replace('_', '').capitalize()
        put(p + 'LeafDistinct' + Rn, f"{np.mean([x['distinct_per_pick'] for x in L]):.0f}")
        put(p + 'LeafOverlap' + Rn, f"{100 * np.mean([x['within_class_overlap'] for x in L]):.0f}")

# ---- review fix (2026-12-24): cluster bootstrap by query-record ID across seeds (replaces the within-seed record
# bootstrap for every interval in the text), seed agreement, and the paired comparisons the text uses --------------
def _succ(w, arm, att):
    d = np.array(w['detected'][arm]); e = np.array(w['attacks'][att][arm])
    return ((~d) | (d & e)).astype(float)

def cluster_diff(runs, a, b, att='exhaustive', B=None, seed=0):
    """runs: list of dicts (one per seed) holding detected/attacks for arms a and b and test_idx. Returns the mean
    difference a-b over all rows, a 95% interval from resampling record IDs (all seeds' rows of a drawn ID go together),
    and the number of seeds in which a is lower."""
    B = B or A.B
    ids, d = [], []
    for w in runs:
        ids += list(w['test_idx']); d.append(_succ(w, a, att) - _succ(w, b, att))
    ids = np.array(ids); d = np.concatenate(d)
    uniq, inv = np.unique(ids, return_inverse=True)
    S = np.bincount(inv, weights=d, minlength=len(uniq)); N = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    bs = np.empty(B)
    for i in range(B):
        k = rng.integers(0, len(uniq), len(uniq))
        bs[i] = S[k].sum() / N[k].sum()
    up = sum(int(np.mean(_succ(w, a, att) - _succ(w, b, att)) < 0) for w in runs)
    return float(d.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)), up

def put_diff(key, res, n):
    pt, lo, hi, up = res
    put(key, pp(-pt)); put(key + 'Lo', pp(-hi)); put(key + 'Hi', pp(-lo)); put(key + 'Seeds', f'{up}/{n}')

WRUNS = {}
for code in DS:
    for m in ('rf', 'xgb'):
        fs = sorted((X / 'results_guided' / DS[code]).glob('seed*/' + ('which.json' if m == 'rf' else 'which_xgb.json')))
        if fs:
            WRUNS[(code, m)] = [json.load(open(f)) for f in fs]
for (code, m), runs in WRUNS.items():
    p = f'{code}{m}'
    for att, k in (('exhaustive', 'Exh'), ('greedy', 'Gre')):
        for a, b in (('cov', 'min'), ('cov', 'any'), ('cov', 'worst'), ('cov', 'maxk'), ('worst', 'min'), ('any', 'min'), ('maxk', 'min')):
            put_diff(p + k + a.capitalize() + 'Vs' + b.capitalize(), cluster_diff(runs, a, b, att), len(runs))

# comparison arms: merge which.json + compare.json (+ compare_atg400.json when present) per seed
CRUNS = {}
for code in ('CIC', 'TON', 'UNSW'):
    rs = []
    for wf in sorted((X / 'results_guided' / DS[code]).glob('seed*/which.json')):
        cf = wf.parent / 'compare.json'
        if not cf.exists():
            continue
        w = json.load(open(wf)); c = json.load(open(cf))
        merged = dict(test_idx=w['test_idx'], detected={**w['detected'], **c['detected']},
                      attacks={att: {**w['attacks'][att], **c['attacks'][att]} for att in ('exhaustive', 'greedy')},
                      clean={**w['clean'], **c['clean']}, n_added={**w['n_added'], **c['info']['n_added_pub']})
        af = wf.parent / 'compare_atg400.json'
        if af.exists():
            g = json.load(open(af)); assert g['test_idx'] == w['test_idx']
            merged['detected'].update(g['detected']); merged['clean'].update(g['clean']); merged['n_added']['at_greedy400'] = g['n_added']
            for att in ('exhaustive', 'greedy'):
                merged['attacks'][att].update(g['attacks'][att])
        rs.append(merged)
    CRUNS[code] = rs
ATG400 = {code: all('at_greedy400' in r['detected'] for r in rs) and len(rs) > 0 for code, rs in CRUNS.items()}
put('AtgFourDone', 'yes' if all(ATG400.values()) else 'no')
CMP_PAIRS = [('cov', 'at_greedy'), ('cov', 'at_greedy400'), ('cov', 'a2pm'), ('cov', 'groot'), ('cov_min', 'min'),
             ('r2_cov', 'r2_min'), ('r2_cov', 'r2_worst'), ('r2_cov', 'r2_any'), ('r2_min', 'min'), ('r2_worst', 'worst'),
             ('r2_any', 'any'), ('r2_cov', 'cov'), ('maxk', 'worst'), ('at_greedy', 'min')]
for code, rs in CRUNS.items():
    p = f'{code}cmp'
    for a, b in CMP_PAIRS:
        if all(a in r['detected'] and b in r['detected'] for r in rs):
            for att, k in (('exhaustive', 'Exh'), ('greedy', 'Gre')):
                put_diff(p + k + a.replace('_', '').capitalize() + 'Vs' + b.replace('_', '').capitalize(), cluster_diff(rs, a, b, att), len(rs))
    for a in ('at_greedy', 'at_greedy400', 'a2pm', 'min'):
        if all(a in r['n_added'] for r in rs):
            put(p + 'Added' + a.replace('_', '').capitalize(), f"{np.mean([r['n_added'][a] for r in rs]):,.0f}")
    if ATG400[code]:
        sA = np.mean(np.concatenate([_succ(r, 'at_greedy400', 'exhaustive') for r in rs]))
        put(p + 'ExhAtgreedy400', pct(sA))
        put(p + 'GreAtgreedy400', pct(np.mean(np.concatenate([_succ(r, 'at_greedy400', 'greedy') for r in rs]))))
        put(p + 'FprAtgreedy400', f"{100 * np.mean([r['clean']['at_greedy400']['benign_fpr'] for r in rs]):.2f}")
        cmp[code]['S'][('at_greedy400', 'exhaustive')] = sA
        cmp[code]['fpr']['at_greedy400'] = float(np.mean([r['clean']['at_greedy400']['benign_fpr'] for r in rs]))
    for a in ('cov', 'at_greedy', 'a2pm', 'min'):
        put(p + 'Gre' + a.replace('_', '').capitalize(), pct(np.mean(np.concatenate([_succ(r, a, 'greedy') for r in rs]))))
    fpr_rules = {a: np.mean([r['clean'][a]['benign_fpr'] for r in rs]) for a in ('original', 'min', 'any', 'worst', 'maxk', 'cov', 'at_greedy', 'a2pm', 'cov_min', 'r2_min', 'r2_any', 'r2_worst', 'r2_cov')}
    put(p + 'FprMaxMulti', f"{100 * max(fpr_rules.values()):.2f}")
    put(p + 'FprCovRise', f"{100 * (fpr_rules['cov'] - fpr_rules['original']):.2f}")
    put(p + 'FprCovRel', f"{100 * (fpr_rules['cov'] / fpr_rules['original'] - 1):.0f}")

# dose-response: partial Spearman of gain and leaf signatures controlling for the number of added copies
from scipy.stats import rankdata, pearsonr
def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz); ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return pearsonr(ex, ey)
for code, d in list(dose.items()) + list(dose_x.items()):
    cells = d['cells']
    for r in ('any', 'worst', 'maxk', 'cov'):
        rho, pv = partial_spearman([c['n_sig'] for c in cells], [c['exhaustive_gain'][r] for c in cells], [c['n_added'] for c in cells])
        R = r.capitalize()
        put(f'{code}PRho{R}', f"{rho:+.2f}".replace('+', '$+$').replace('-', '$-$'))
        put(f'{code}PP{R}', f"$p={pv:.2g}$" if pv >= 1e-3 else '$p<0.001$')
        put(f'{code}Ncells', str(len(cells)))

# ---- further design facts and derived ratios --------------------------------------------------------------------
from experiments.baseline import config as CFG
from experiments.paper5_xai import run_xai_guided_a2pm as A2
put('SplitTest', f"{round(100 * CFG.SPLIT['test_size'])}"); put('SplitVal', f"{round(100 * CFG.SPLIT['val_size'])}")
put('SplitTrain', f"{100 - round(100 * CFG.SPLIT['test_size']) - round(100 * CFG.SPLIT['val_size'])}")
put('SupportPct', _re.search(r'np\.percentile\(d\[:, 1\], (\d+)\)', inspect.getsource(X3.Support)).group(1))
put('NDonorAT', str(XG.N_DONOR_GEN)); put('AtwopmIter', str(A2.A2PM_ITER)); put('GrootTrees', str(RSA.GROOT_PARAMS['n_estimators']))
put('ATFactor', str(RSA.AT_FACTOR))
for code in ('CIC', 'TON'):
    e = summ[(code, 'rf')]['success']['exhaustive']
    put(code + 'rfRatioMinCov', f"{e['min'] / e['cov']:.1f}")
for code in ('CIC', 'TON', 'UNSW'):
    runs_ = sorted((X / 'results_guided' / DS[code]).glob('seed*/compare.json'))
    put(code + 'cmpGrootBinFone', f"{np.mean([json.load(open(f))['clean']['groot']['binary_f1'] for f in runs_]):.3f}")
    put(code + 'cmpOrigBinFone', f"{np.mean([json.load(open(str(f).replace('compare', 'which')))['clean']['original']['binary_f1'] for f in runs_]):.3f}") if 'binary_f1' in json.load(open(str(runs_[0]).replace('compare', 'which')))['clean']['original'] else None
    put(code + 'cmpFprRatioGroot', f"{cmp[code]['fpr']['groot'] / cmp[code]['fpr']['original']:.1f}")

# ---- tables (compact: only the values the contribution rests on) ---------------------------------------------
order = [('CIC', 'rf'), ('CIC', 'xgb'), ('TON', 'rf'), ('TON', 'xgb'), ('UNSW', 'rf'), ('UNSW', 'xgb'), ('NSL', 'rf'), ('NSL', 'xgb')]
SHOW = ['original', 'min', 'worst', 'any', 'maxk', 'cov']
rows = []
for code, m in order:
    s_ = summ[(code, m)]; e = s_['success']['exhaustive']
    lo = min(round(e[r], 3) for r in RULES)
    best = [r for r in RULES if round(e[r], 3) == lo]
    cells = [f'\\textbf{{{pct(e[r])}}}' if (r in best and len(best) == 1) else pct(e[r]) for r in SHOW]
    pt_, lo_, hi_, up_ = cluster_diff(WRUNS[(code, m)], 'cov', 'min')
    rows.append(f"{NAME[code] if m == 'rf' else ''} & {'RF' if m == 'rf' else 'XGB'} & " + ' & '.join(cells)
                + f" & {pp(-pt_)} [{pp(-hi_)}, {pp(-lo_)}] & {up_}/{len(WRUNS[(code, m)])} \\\\")
(HERE / 'table_main.tex').write_text(
    '\\begin{tabular}{ll rrrrrr lr}\n\\toprule\n'
    'Dataset & Model & None & Minimal & Worst-case & Uniform & Largest & Coverage & Reduction vs.\\ minimal [95\\% CI] & Seeds \\\\\n\\midrule\n'
    + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')

CMP_ROWS = [('at_greedy', 'Greedy adversarial training'), ('at_greedy400', 'Greedy adversarial training, 400 donors'), ('a2pm', 'A2PM'), ('groot', 'GROOT (binary)'),
            ('min', 'Minimal, 1 round'), ('cov', 'Coverage, 1 round'), ('r2_min', 'Minimal, 2 rounds'),
            ('r2_cov', 'Coverage, 2 rounds'), ('cov_min', 'Coverage at minimal size (ablation)')]
rows = []
for a, lab in CMP_ROWS:
    if a == 'at_greedy400' and not all(ATG400.values()):
        continue
    if a == 'min':
        rows.append('\\midrule')
    cells = []
    for code in ('CIC', 'TON', 'UNSW'):
        c = cmp[code]
        cells += [pct(c['S'][(a, 'exhaustive')]), f"{100 * c['fpr'][a]:.2f}"]
    rows.append(lab + ' & ' + ' & '.join(cells) + ' \\\\')
(HERE / 'table_cmp.tex').write_text(
    '\\begin{tabular}{l rr rr rr}\n\\toprule\n'
    ' & \\multicolumn{2}{c}{CIC-IDS2017} & \\multicolumn{2}{c}{TON-IoT} & \\multicolumn{2}{c}{UNSW-NB15} \\\\\n'
    '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n'
    'Defence & Success & FPR & Success & FPR & Success & FPR \\\\\n\\midrule\n'
    + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')

with open(HERE / 'values.tex', 'w') as f:
    f.write('% generated by p5_values.py - do not edit\n')
    for k, v in sorted(V.items()):
        f.write(f'\\expandafter\\def\\csname v@{k}\\endcsname{{{v}}}\n')
json.dump(V, open(HERE / 'values_p5.json', 'w'), indent=1, sort_keys=True)
print(len(V), 'values; CIC xgb', V['CICxgbDone'], '; NSL xgb', ('NSL', 'xgb') in summ)
