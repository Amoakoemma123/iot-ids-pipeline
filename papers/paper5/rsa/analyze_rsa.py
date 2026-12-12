"""P5 rework: analysis of reachable-set augmentation (RSA) against the stored baselines, and the pre-set decision rule.

Inputs (Papers pipeline/experiments/paper5_xai/results_guided/<ds>/seed<s>/):
  rsa.json     arms original, rsa, rsa_min, rsa_m3, rsa_r2, rsa_r3   (run_p5_rsa.py)
  groot.json   arm groot                                             (run_p5_rsa.py --groot-only; optional)
  controls.json, a2pm.json, mech.json, mech2.json                    (stored baselines, same query records/streams)

Pairing (as compute_values.py): the query records are controls.json test_idx; controls outcomes are stored on its
detected_mask records; a record enters the paired set only if EVERY model of every loaded file detected it.

Decision rule (REWORK_RSA_PLAN.md, set 2026-12-09 before any result): RSA is the paper's method only if, on TON-IoT
under the exhaustive attack, it has lower evasion than unguided counterfactuals (cf_random), greedy adversarial training
(at_greedy) AND A2PM (a2pm), each by an exact pooled McNemar test with Holm adjustment over the three (alpha 0.05), and
its clean macro-F1 is within 0.005 of the undefended RF (mean over seeds). Otherwise it is reported as a negative result.

Outputs (next to this script): values_rsa.json, tables/*.tex, decision.md.
  python analyze_rsa.py              real results (datasets/seeds with rsa.json only)
  python analyze_rsa.py --selftest   exercise the code with fake rsa.json built from stored arms (no files written
                                     except under selftest_out/)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, ttest_1samp

HERE = Path(__file__).resolve().parent
RG = HERE.parents[2] / 'experiments' / 'paper5_xai' / 'results_guided'   # repo layout
SEEDS = {'TON_IoT': (42, 43, 44, 45, 46), 'UNSW_NB15': (42, 43, 44)}
PRETTY = {'TON_IoT': 'TON-IoT', 'UNSW_NB15': 'UNSW-NB15'}
ATT = ('random', 'greedy', 'interp', 'shap', 'exhaustive')
ATT_LAB = {'random': 'Random copy', 'greedy': 'Greedy', 'interp': 'Partial moves', 'shap': 'SHAP-ordered',
           'exhaustive': 'Exhaustive', 'union': 'Any'}
EXTRA = ('a2pm.json', 'mech.json', 'mech2.json')            # stored arms on the same records
CTL_ARMS = ('cf_random', 'at_greedy', 'ord_shap', 'ord_occl')
EXTRA_ARMS = {'a2pm.json': ('a2pm', 'a2pm_feas'), 'mech.json': ('ord_random',), 'mech2.json': ('at_exh', 'at_exh_min')}
RSA_ARMS = ('rsa', 'rsa_min', 'rsa_m3', 'rsa_r2', 'rsa_r3')
LAB = {'original': 'None (deployed RF)', 'cf_random': 'Unguided counterfactuals', 'at_greedy': 'Adversarial training, greedy attack',
       'ord_shap': 'SHAP-ordered counterfactuals', 'ord_occl': 'Occlusion-ordered counterfactuals',
       'ord_random': 'Random-order counterfactuals', 'a2pm': 'A2PM', 'a2pm_feas': 'A2PM, feasible only',
       'at_exh': 'AT, exhaustive attack, random evasion', 'at_exh_min': 'AT, exhaustive attack, smallest evasion',
       'rsa': '\\textbf{RSA (ours)}', 'rsa_min': 'RSA, boundary draw', 'rsa_m3': 'RSA, 3 draws', 'rsa_r2': 'RSA, 2 rounds',
       'rsa_r3': 'RSA, 3 rounds', 'groot': 'GROOT robust forest'}
ORDER = ('original', 'cf_random', 'at_greedy', 'a2pm', 'a2pm_feas', 'ord_shap', 'ord_occl', 'ord_random', 'at_exh',
         'at_exh_min', 'groot', 'rsa', 'rsa_min', 'rsa_m3', 'rsa_r2', 'rsa_r3')
DECISION = (('rsa', 'cf_random'), ('rsa', 'at_greedy'), ('rsa', 'a2pm'))
SECONDARY = (('rsa', 'original'), ('rsa', 'ord_random'), ('rsa', 'at_exh'), ('rsa', 'groot'), ('rsa', 'rsa_min'),
             ('rsa_m3', 'rsa'), ('rsa_r2', 'rsa'), ('rsa_r3', 'rsa'), ('rsa_min', 'cf_random'))
F1_TOL, ALPHA, EQ_MARGIN = 0.005, 0.05, 2.0


def load(ds, s, fake=False):
    d = RG / ds / f'seed{s}'
    ctl = json.loads((d / 'controls.json').read_text())
    if fake:
        rsa = fake_rsa(ctl, d)
    else:
        if not (d / 'rsa.json').exists():
            return None
        rsa = json.loads((d / 'rsa.json').read_text())
    files = {'rsa': rsa}
    for f in EXTRA:
        if (d / f).exists():
            files[f] = json.loads((d / f).read_text())
    if (d / 'groot.json').exists() and not fake:
        files['groot'] = json.loads((d / 'groot.json').read_text())
    return ctl, files


def fake_rsa(ctl, d):
    """self-test: an rsa.json-shaped dict whose arms are stored controls arms (rsa := ord_random-like ord_occl, ...)."""
    sub = [i for i, m in enumerate(ctl['detected_mask']) if m]
    n = len(ctl['test_idx'])
    def full(vals):            # controls stores outcomes on mask records only -> spread to all query records
        out = [False] * n
        for i, v in zip(sub, vals):
            out[i] = v
        return out
    pick = dict(original='original', rsa='ord_occl', rsa_min='cf_random', rsa_m3='ord_shap', rsa_r2='at_greedy')
    det_all = [bool(m) for m in ctl['detected_mask']]
    return dict(test_idx=ctl['test_idx'], attacks={a: {k: full(ctl[a][v]['evaded']) for k, v in pick.items()} for a in ATT},
                detected={k: det_all for k in pick}, clean={k: ctl['clean'][v] for k, v in pick.items()},
                info={'repro_original': {a: True for a in ATT}})


def paired_seed(ds, s, fake=False):
    """per-arm, per-attack 0/1 evasion vectors on the common detected records of one seed."""
    got = load(ds, s, fake)
    if got is None:
        return None
    ctl, files = got
    idx = ctl['test_idx']
    for f, X in files.items():
        assert X['test_idx'] == idx, f'{ds} seed {s}: {f} query records differ from controls.json'
    sub = [i for i, m in enumerate(ctl['detected_mask']) if m]
    keep = [all(X['detected'][n][i] for X in files.values() for n in X['detected']) for i in sub]
    rows = [i for i, k in zip(sub, keep) if k]
    E, clean = {}, {}
    for a in ATT:
        E[a] = {}
        for n in ('original',) + CTL_ARMS:
            if n in ctl[a]:
                E[a][n] = np.array([e for e, k in zip(ctl[a][n]['evaded'], keep) if k], bool)
        for f, X in files.items():
            for n, v in X['attacks'].get(a, {}).items():
                if f in EXTRA and n not in EXTRA_ARMS[f]:
                    continue
                if n == 'original' and f == 'rsa':
                    rep = np.array([v[i] for i in rows], bool)
                    assert fake or np.array_equal(rep, E[a]['original']), f'{ds} {s} {a}: rsa original != controls original'
                    continue
                E[a][n] = np.array([v[i] for i in rows], bool)
    arms = set().union(*[set(E[a]) for a in ATT])
    E['union'] = {n: np.any([E[a][n] for a in ATT if n in E[a]], 0) for n in arms}
    for n in arms:
        src = next((X['clean'][n] for X in files.values() if n in X.get('clean', {})), None) or ctl['clean'].get(n)
        clean[n] = src
    return dict(E=E, clean=clean, n=len(rows), n_all=len(sub), info=files['rsa'].get('info', {}),
                budget=files['rsa'].get('budget'), timing=files['rsa'].get('timing', {}))


def boot2(groups, n=2000, seed=42):
    """two-level (seed x record) percentile bootstrap of the mean of per-seed means (as compute_values.py)."""
    groups = [np.asarray(g, float) for g in groups if len(g)]
    rng = np.random.default_rng(seed)
    est = float(np.mean([g.mean() for g in groups]))
    bs = []
    for _ in range(n):
        gs = [groups[i] for i in rng.integers(len(groups), size=len(groups))]
        bs.append(np.mean([g[rng.integers(len(g), size=len(g))].mean() for g in gs]))
    q = lambda p: float(np.percentile(bs, p))
    return dict(mean=est, lo=q(2.5), hi=q(97.5), lo90=q(5), hi90=q(95))


def holm(ps):
    order = np.argsort(ps); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def test(P, x, y, a):
    """x vs y under attack a over the seeds in P. b = only x evaded (x worse), c = only y evaded (x better)."""
    seeds = [s for s in P if x in P[s]['E'][a] and y in P[s]['E'][a]]
    if not seeds:
        return None
    b = c = 0; per = []
    for s in seeds:
        ex, ey = P[s]['E'][a][x], P[s]['E'][a][y]
        b1, c1 = int((ex & ~ey).sum()), int((~ex & ey).sum())
        b, c = b + b1, c + c1
        per.append((b1, c1, binomtest(b1, b1 + c1, 0.5).pvalue if b1 + c1 else 1.0))
    d = boot2([P[s]['E'][a][y].astype(float) - P[s]['E'][a][x].astype(float) for s in seeds])
    dd = [P[s]['E'][a][y].mean() - P[s]['E'][a][x].mean() for s in seeds]
    pseed = ttest_1samp(dd, 0.0).pvalue if len(dd) > 1 and np.std(dd) > 0 else float('nan')
    return dict(x=x, y=y, attack=a, seeds=seeds, x_only=b, y_only=c,
                p=float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0, x_lower=c > b,
                diff=100 * d['mean'], ci=[100 * d['lo'], 100 * d['hi']], ci90=[100 * d['lo90'], 100 * d['hi90']],
                equiv=bool(d['lo90'] > -EQ_MARGIN / 100 and d['hi90'] < EQ_MARGIN / 100), p_seed=float(pseed),
                n_seeds_x_lower=int(sum(v > 0 for v in dd)),
                n_sig_x=int(sum(p < ALPHA and c1 > b1 for b1, c1, p in per)), n_sig_y=int(sum(p < ALPHA and b1 > c1 for b1, c1, p in per)))


def summarise(ds, P):
    S = dict(dataset=ds, seeds=sorted(P), n_records=sum(P[s]['n'] for s in P), n_excluded=sum(P[s]['n_all'] - P[s]['n'] for s in P),
             repro_ok=all(all(P[s]['info'].get('repro_original', {}).values()) for s in P), arms={})
    arms = [n for n in ORDER if all(n in P[s]['E']['exhaustive'] for s in P)]
    for n in arms:
        r = dict()
        cl = [P[s]['clean'][n] for s in P]
        if all(c and 'macro_f1' in c for c in cl):
            r['macro_f1'] = float(np.mean([c['macro_f1'] for c in cl]))
        if all(c and 'benign_fpr' in c for c in cl):
            r['benign_fpr'] = 100 * float(np.mean([c['benign_fpr'] for c in cl]))
        for a in ATT + ('union',):
            if all(n in P[s]['E'][a] for s in P):
                ev = [100 * P[s]['E'][a][n].mean() for s in P]
                r[a] = float(np.mean(ev)); r[a + '_min'], r[a + '_max'] = float(min(ev)), float(max(ev))
        r['union_note'] = 'four attacks (no SHAP attack on GROOT)' if n == 'groot' else 'five attacks'
        S['arms'][n] = r
    S['tests_exhaustive'] = [t for t in (test(P, x, y, 'exhaustive') for x, y in DECISION + SECONDARY) if t]
    S['tests_union'] = [t for t in (test(P, x, y, 'union') for x, y in DECISION) if t]
    dec = [t for t in S['tests_exhaustive'] if (t['x'], t['y']) in DECISION]
    for t, pa in zip(dec, holm([t['p'] for t in dec])):
        t['p_holm'] = pa
    sec = [t for t in S['tests_exhaustive'] if (t['x'], t['y']) not in DECISION]
    for t, pa in zip(sec, holm([t['p'] for t in sec])):
        t['p_holm'] = pa
    for t, pa in zip(S['tests_union'], holm([t['p'] for t in S['tests_union']])):
        t['p_holm'] = pa
    if 'rsa' in S['arms'] and 'macro_f1' in S['arms']['rsa']:
        S['f1_drop'] = S['arms']['original']['macro_f1'] - S['arms']['rsa']['macro_f1']
    return S


def decide(S):
    dec = {(t['x'], t['y']): t for t in S['tests_exhaustive'] if (t['x'], t['y']) in DECISION}
    why = []
    if len(dec) < len(DECISION):
        return dict(verdict='INCOMPLETE', why=[f'missing comparisons: {sorted(set(DECISION) - set(dec))}'])
    for (x, y), t in dec.items():
        ok = t['x_lower'] and t['p_holm'] < ALPHA
        why.append(f"RSA vs {y}: {t['diff']:+.1f} points lower [95% CI {t['ci'][0]:.1f}, {t['ci'][1]:.1f}], "
                   f"Holm p = {t['p_holm']:.2g} -> {'PASS' if ok else 'FAIL'}")
    f1ok = abs(S.get('f1_drop', 1.0)) <= F1_TOL
    why.append(f"macro-F1 change vs undefended: {-S.get('f1_drop', float('nan')):+.4f} (tolerance {F1_TOL}) -> {'PASS' if f1ok else 'FAIL'}")
    if len(S['seeds']) < len(SEEDS[S['dataset']]):
        why.append(f"WARNING: only seeds {S['seeds']} of {SEEDS[S['dataset']]} available")
    passed = all(t['x_lower'] and t['p_holm'] < ALPHA for t in dec.values()) and f1ok
    return dict(verdict='METHOD (rule met)' if passed else 'NEGATIVE RESULT (rule not met)', why=why)


# ---------------------------------------------------------------- LaTeX tables (booktabs) ------------------------------
def esc(s):
    return s.replace('&', '\\&').replace('%', '\\%')


def tab_main(S):
    A = [a for a in ATT + ('union',)]
    head = ' & '.join(['Defence', 'Macro-F1', 'FPR (\\%)'] + [ATT_LAB[a] for a in A])
    L = ['\\begin{tabular}{l' + 'r' * (2 + len(A)) + '}', '\\toprule', head + ' \\\\', '\\midrule']
    for n, r in S['arms'].items():
        f1 = f"{r['macro_f1']:.3f}" if 'macro_f1' in r else '--'
        fpr = f"{r['benign_fpr']:.1f}" if 'benign_fpr' in r else '--'
        cells = [f"{r[a]:.1f}" if a in r else '--' for a in A]
        L.append(' & '.join([LAB[n], f1, fpr] + cells) + ' \\\\')
        if n == 'original':
            L.append('\\midrule')
    L += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(L)


def pfmt(p):
    return '$<$0.001' if p < 0.001 else f'{p:.3f}'


def tab_tests(S, key='tests_exhaustive'):
    L = ['\\begin{tabular}{llrrrrc}', '\\toprule',
         'A & B & A lower by (points) & 95\\% CI & $p$ & $p$ (Holm) & Seeds A lower \\\\', '\\midrule']
    for t in S[key]:
        L.append(f"{LAB[t['x']]} & {LAB[t['y']]} & {t['diff']:.1f} & [{t['ci'][0]:.1f}, {t['ci'][1]:.1f}] & "
                 f"{pfmt(t['p'])} & {pfmt(t['p_holm'])} & {t['n_seeds_x_lower']} of {len(t['seeds'])} \\\\")
        if key == 'tests_exhaustive' and (t['x'], t['y']) == DECISION[-1]:
            L.append('\\midrule')
    L += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(L)


def macros(V):
    """\\newcommand values for the text, e.g. \\TONrsaExh."""
    out = []
    for ds, S in V.items():
        tag = 'TON' if ds == 'TON_IoT' else 'UNSW'
        for n, r in S['arms'].items():
            nm = ''.join(w.capitalize() for w in n.split('_'))
            for dg, wd in (('2', 'Two'), ('3', 'Three')):
                nm = nm.replace(dg, wd)
            for k, f in (('exhaustive', '{:.1f}'), ('union', '{:.1f}'), ('macro_f1', '{:.3f}'), ('benign_fpr', '{:.1f}')):
                if k in r:
                    out.append(f"\\newcommand{{\\{tag}{nm}{ {'exhaustive': 'Exh', 'union': 'Any', 'macro_f1': 'Fone', 'benign_fpr': 'Fpr'}[k]} }}{{{f.format(r[k])}}}".replace(' ', ''))
        # paired tests and clean-F1 changes as macros for the text (2026-12-12), e.g. \TONRsaVsCfRandomDiff
        def mname(n):
            m = ''.join(w.capitalize() for w in n.split('_'))
            return m.replace('2', 'Two').replace('3', 'Three')
        def pstr(p):
            return pfmt(p)
        for t in S['tests_exhaustive']:
            base = f"{tag}{mname(t['x'])}Vs{mname(t['y'])}"
            for k, v in (('Diff', f"{t['diff']:.1f}"), ('Lo', f"{t['ci'][0]:.1f}"), ('Hi', f"{t['ci'][1]:.1f}"),
                         ('P', pstr(t['p'])), ('PHolm', pstr(t['p_holm'])),
                         ('Seeds', f"{t['n_seeds_x_lower']} of {len(t['seeds'])}")):
                out.append(f"\\newcommand{{\\{base}{k}}}{{{v.replace('-', '$-$') if k in ('Diff', 'Lo', 'Hi') else v}}}")
        if 'original' in S['arms']:
            f0 = S['arms']['original'].get('macro_f1')
            for n, r in S['arms'].items():
                if n != 'original' and f0 is not None and 'macro_f1' in r:
                    d = r['macro_f1'] - f0
                    out.append(f"\\newcommand{{\\{tag}{mname(n)}FoneDelta}}{{{'$-$' if d < 0 else '+'}{abs(d):.4f}}}")
        # cost: generation + retraining wall-clock per seed (rsa.json timing), queries per record
        tim = {}
        for sd in S['seeds']:
            for k, v in json.loads((RG / ds / f'seed{sd}' / 'rsa.json').read_text())['timing'].items():
                tim.setdefault(k, []).append(v)
        for k, nm in (('gen_rsa', 'Rsa'), ('gen_rsa_r2', 'RsaRTwo'), ('gen_rsa_r3', 'RsaRThree')):
            if k in tim:
                out.append(f"\\newcommand{{\\{tag}{nm}GenMin}}{{{np.mean(tim[k]) / 60:.1f}}}")
        out.append(f"\\newcommand{{\\{tag}Nseeds}}{{{len(S['seeds'])}}}")
        out.append(f"\\newcommand{{\\{tag}Nrecords}}{{{S['n_records']}}}")
    return '\n'.join(out) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    outdir = HERE / ('selftest_out' if a.selftest else '.')
    (outdir / 'tables').mkdir(parents=True, exist_ok=True)
    V, D = {}, {}
    for ds, seeds in SEEDS.items():
        P = {s: r for s in seeds if (r := paired_seed(ds, s, a.selftest)) is not None}
        if not P:
            print(f'{ds}: no rsa.json yet'); continue
        S = summarise(ds, P); V[ds] = S
        D[ds] = decide(S) if ds == 'TON_IoT' else dict(verdict='secondary (no rule)', why=[
            f"RSA vs {t['y']}: {t['diff']:+.1f} points, Holm p = {t['p_holm']:.2g}" for t in S['tests_exhaustive'] if (t['x'], t['y']) in DECISION])
        tag = 'ton' if ds == 'TON_IoT' else 'unsw'
        (outdir / 'tables' / f'{tag}_main.tex').write_text(tab_main(S), encoding='utf-8')
        (outdir / 'tables' / f'{tag}_tests.tex').write_text(tab_tests(S), encoding='utf-8')
        (outdir / 'tables' / f'{tag}_tests_union.tex').write_text(tab_tests(S, 'tests_union'), encoding='utf-8')
        print(f"{ds}: seeds {S['seeds']}, {S['n_records']} paired records ({S['n_excluded']} excluded), repro {S['repro_ok']}")
        for n, r in S['arms'].items():
            print(f"   {n:11s} F1 {r.get('macro_f1', float('nan')):.4f}  exh {r.get('exhaustive', float('nan')):5.1f}  any {r.get('union', float('nan')):5.1f}")
        print(f"   VERDICT: {D[ds]['verdict']}"); [print('    - ' + w) for w in D[ds]['why']]
    if not V:
        return
    (outdir / 'values_rsa.json').write_text(json.dumps(V, indent=1, default=float), encoding='utf-8')
    (outdir / 'tables' / 'macros.tex').write_text(macros(V), encoding='utf-8')
    md = ['# P5 RSA decision' + (' (SELF-TEST WITH FAKE ARMS, NOT A RESULT)' if a.selftest else ''), '',
          'Rule (set 2026-12-09, REWORK_RSA_PLAN.md): RSA must beat cf_random, at_greedy and A2PM under the exhaustive attack on '
          'TON-IoT (exact pooled McNemar, Holm over the three, alpha 0.05) with macro-F1 within 0.005 of the undefended RF.', '']
    for ds, d in D.items():
        md += [f'## {PRETTY[ds]}: {d["verdict"]}', ''] + [f'- {w}' for w in d['why']] + ['']
    (outdir / 'decision.md').write_text('\n'.join(md), encoding='utf-8')
    print('written:', outdir)


if __name__ == '__main__':
    main()
