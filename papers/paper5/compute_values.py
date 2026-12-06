"""Collect every number the Paper 5 manuscript quotes into values.json (v3 revision).

Sources (all under Papers pipeline/experiments/):
  paper5_xai/results_v3/<ds>/seed<s>/<stage>.json  per-seed v3 stages (seeds 42, 43, 44)
  paper5_xai/results_v3/<ds>/<stage>.json          seedless stages (train_seeds, leakage_decomposition)
  paper5_xai/results_v2/<ds>/{global_shap,ports}.json  global SHAP and port check (corrected data)
  baseline/results (corrected pipeline) and the v1 backup; the raw UNSW CSV for the audit.
Seed 42 gives the reported confidence intervals; seeds 43 and 44 give the 'range over seeds'.
The manuscript only contains {{key}} placeholders that build.py replaces from values.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
PIPE = PROJ / 'Papers pipeline' if (PROJ / 'Papers pipeline').exists() else PROJ   # repository layout: experiments/ at the root
R3 = PIPE / 'experiments' / 'paper5_xai' / 'results_v3'
R2 = PIPE / 'experiments' / 'paper5_xai' / 'results_v2'
V1 = PROJ / '_v1_backup_2026-10-24' / 'experiments' / 'baseline' / 'results'
V2 = PIPE / 'experiments' / 'baseline' / 'results'
DS = {'TON_IoT': 'TON', 'UNSW_NB15': 'UNSW'}
SEEDS = (42, 43, 44)
# LIME ranked by its contribution w*(x-mu)/sigma (primary); the *_raw stages rank by the raw weight
LOCAL, DEL, STAB = 'local_c', 'deletion_c', 'stability_c'
MODELS = ('rf', 'cnn')
V, tables = {}, {}
sys.path.insert(0, str(PIPE))


def ci(d, nd=2, pct=False):
    if d is None or d.get('mean') is None:
        return 'n/a'
    s = 100 if pct else 1
    nd = 0 if pct else nd
    z = lambda x: round(s * x, nd) + 0.0   # no '-0'
    return f"{z(d['mean']):.{nd}f} [{z(d['lo']):.{nd}f}, {z(d['hi']):.{nd}f}]"


def f(x, nd=2):
    return f'{x:.{nd}f}'


def pct(x, nd=0):
    return f'{100 * x:.{nd}f}'


def rng_str(vals, nd=2, scale=1):
    """'a–b' over seeds (or a single value if all equal at this precision)."""
    vals = [scale * v for v in vals if v is not None]
    lo, hi = f(min(vals), nd), f(max(vals), nd)
    return lo if lo == hi else f'{lo}–{hi}'


def andjoin(items):
    items = list(items)
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1]


def cls_name(c):
    return c.replace('_', ' ')


def load3(ds, stage, seed=None):
    p = R3 / ds / (f'{stage}.json' if seed is None else f'seed{seed}/{stage}.json')
    return json.loads(p.read_text()) if p.exists() else None


def load2(ds, stage):
    p = R2 / ds / f'{stage}.json'
    return json.loads(p.read_text()) if p.exists() else None


def per_seed(ds, stage):
    """{seed: result} for the seeds that have finished this stage."""
    return {s: r for s in SEEDS if (r := load3(ds, stage, s)) is not None}


def get(d, path):
    for k in path.split('.'):
        d = d[k]
    return d


# ── final round: results of run_xai_final.py / twin_mask.py (missing → placeholders stay visible) ──
RF_ = PIPE / 'experiments' / 'paper5_xai' / 'results_final'


def loadF(ds, stage, seed=None):
    p = RF_ / ds / (f'{stage}.json' if seed is None else f'seed{seed}/{stage}.json')
    return json.loads(p.read_text()) if p.exists() else None


TWIN = {ds: set((loadF(ds, 'twin_mask') or {}).get('twin_features_idx', [])) for ds in DS}
TWIN_CLS = {ds: (loadF(ds, 'twin_mask') or {}).get('per_class_twin_features', {}) for ds in DS}


def boot2(groups, n=2000, seed=42):
    """Two-level (seed x record) percentile bootstrap of the mean of per-seed means.
    groups: list of per-seed arrays of per-record values."""
    groups = [np.asarray(g, float) for g in groups if len(g)]
    rng = np.random.default_rng(seed)
    est = float(np.mean([g.mean() for g in groups]))
    bs = []
    for _ in range(n):
        gs = [groups[i] for i in rng.integers(len(groups), size=len(groups))]
        bs.append(np.mean([g[rng.integers(len(g), size=len(g))].mean() for g in gs]))
    return dict(mean=est, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=int(sum(len(g) for g in groups)),
                lo90=float(np.percentile(bs, 5)), hi90=float(np.percentile(bs, 95)))


def binvec(per_class, nkey='n', skey='success', counts=None):
    """Per-record 0/1 outcomes reconstructed from per-class shares and sizes (records within a class
    are exchangeable for a mean)."""
    out = []
    for c, d in per_class.items():
        n = counts[c] if counts is not None else d[nkey]
        s = d if counts is not None else d[skey]
        k = int(round(n * s))
        out += [1] * k + [0] * (n - k)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def mcnemar_p(a, b):
    """Exact McNemar p-value for paired binary outcomes a, b."""
    from scipy.stats import binomtest
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    return (binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0), n10, n01


def pfmt(p):
    return '< 0.001' if p < 0.001 else f'{p:.3f}'


def pfull(p):
    return 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'


# ── dataset audit (UNSW duplicates, file order, sttl) ────────────────────────
u = pd.read_csv(PIPE / 'dataset2' / 'UNSW_NB15.csv', low_memory=False)
u.columns = u.columns.str.strip()
V['unsw_rows_raw'] = f"{len(u):,}"
V['unsw_dupes_with_id'] = f"{int(u.duplicated().sum()):,}"
nid = u.drop(columns=['id'])
V['unsw_dupes'] = f"{int(nid.duplicated().sum()):,}"
V['unsw_dupe_pct'] = f"{100 * nid.duplicated().mean():.1f}"
V['unsw_rows_dedup'] = f"{len(nid.drop_duplicates()):,}"
V['unsw_dupe_group_pct'] = f"{100 * nid.duplicated(keep=False).mean():.1f}"
# records whose features occur with more than one label (after removing exact duplicates)
dd = nid.drop_duplicates()
feat_cols = [c for c in dd.columns if c not in ('label', 'attack_cat')]
V['unsw_conflict_rows'] = f"{int(dd.duplicated(subset=feat_cols, keep=False).sum()):,}"
db = dd.drop(columns=['attack_cat']).drop_duplicates()
V['unsw_conflict_binary'] = f"{int(db.duplicated(subset=feat_cols, keep=False).sum()):,}"
vc_raw, vc_dd = u['attack_cat'].str.strip().value_counts(), dd['attack_cat'].str.strip().value_counts()
V['unsw_generic_raw'] = f"{int(vc_raw['Generic']):,}"
V['unsw_generic_dedup'] = f"{int(vc_dd['Generic']):,}"
cat = u['attack_cat'].astype(str).str.strip()
V['unsw_normal_prefix'] = f"{int((cat != 'Normal').values.argmax()):,}"
gen_pos = np.where(cat.values == 'Generic')[0]
V['unsw_generic_first_pct'] = f"{100 * gen_pos.min() / len(u):.1f}"
st = dd.groupby('sttl')['label'].agg(['size', 'mean']).sort_values('size', ascending=False)
V['unsw_sttl_top3_share'] = f"{100 * st['size'].iloc[:3].sum() / len(dd):.1f}"
V['unsw_sttl_top3_values'] = ', '.join(str(int(x)) for x in st.index[:3])
V['unsw_sttl31_rows'] = f"{int(st.loc[31, 'size']):,}"
V['unsw_sttl31_attack_pct'] = f"{100 * st.loc[31, 'mean']:.1f}"
del u, nid, dd

import contextlib, io
from src.data.loader import load_dataset
from experiments.baseline.config import DATASETS as BASE_DATASETS
with contextlib.redirect_stdout(io.StringIO()):
    _raw = load_dataset(*BASE_DATASETS['UNSW_NB15'], seed=42)
V['unsw_rows_pipeline'] = f"{len(_raw['y_train']) + len(_raw['y_val']) + len(_raw['y_test']):,}"
del _raw
import experiments.paper5_xai.run_xai_v3 as X3
import experiments.paper5_xai.run_xai_v2 as X2
boot_ci_ = X2.boot_ci
for k in ('N_LOCAL', 'N_STAB', 'N_RUNS', 'N_SHAP_RUNS', 'N_CF', 'CF_MAX_K', 'CF_TRIES', 'N_HARD_GEN', 'N_BOOT'):
    V[k] = f"{getattr(X3, k):,}"
V['N_GLOBAL'] = f"{X2.N_GLOBAL:,}"
import experiments.paper5_xai.run_xai_final as XF
V['N_SENS'] = str(XF.N_SENS)
for ds, tag in DS.items():
    V[f'{tag}_attacker_groups'] = andjoin(g.replace('_', ' ') for g in X3.ATTACKER_GROUPS[ds])

# ── Table 1: leakage decomposition (UNSW RF) ─────────────────────────────────
Dc = load3('UNSW_NB15', 'leakage_decomposition')
if Dc:
    A, B, C, D = (Dc[k] for k in ('A_original', 'B_id_removed_duplicates_kept', 'C_id_kept_duplicates_removed', 'D_corrected'))
    V['dec_test_seen_pct'] = pct(A['share_test_seen'], 1)
    for key, r in (('A', A['full_test']), ('Aunseen', A['unseen_test']), ('Aseen', A['seen_test']), ('B', B['full_test']),
                   ('Bunseen', B['unseen_test']), ('C', C['full_test']), ('D', D['full_test'])):
        V[f'dec_{key}_f1'] = f(r['macro_f1'], 4)
        V[f'dec_{key}_acc'] = f(r['accuracy'], 4)
        V[f'dec_{key}_n'] = f"{r['n']:,}"
    V['dec_id_effect'] = f(A['full_test']['macro_f1'] - B['full_test']['macro_f1'], 3)
    V['dec_dup_effect'] = f(abs(B['full_test']['macro_f1'] - D['full_test']['macro_f1']), 3)
    V['dec_A_has_id'] = 'yes' if 'id' in A['features'] else 'no'
    V['dec_C_has_id'] = 'yes' if 'id' in C['features'] else 'no'
    tables['decomposition'] = '\n'.join([
        '| Condition | `id` feature | Duplicates | Test set | Test records | Macro-F1 | Accuracy |',
        '|---|---|---|---|---|---|---|',
        f"| A. Original model | kept | kept | original, all | {V['dec_A_n']} | {V['dec_A_f1']} | {V['dec_A_acc']} |",
        f"| A. Original model | kept | kept | original, no copy in training | {V['dec_Aunseen_n']} | {V['dec_Aunseen_f1']} | {V['dec_Aunseen_acc']} |",
        f"| A. Original model | kept | kept | original, copy in training | {V['dec_Aseen_n']} | {V['dec_Aseen_f1']} | {V['dec_Aseen_acc']} |",
        f"| B | removed | kept | own, all | {V['dec_B_n']} | {V['dec_B_f1']} | {V['dec_B_acc']} |",
        f"| B | removed | kept | own, no copy in training | {V['dec_Bunseen_n']} | {V['dec_Bunseen_f1']} | {V['dec_Bunseen_acc']} |",
        f"| C | kept | removed | own | {V['dec_C_n']} | {V['dec_C_f1']} | {V['dec_C_acc']} |",
        f"| D. Corrected pipeline | removed | removed | own | {V['dec_D_n']} | {V['dec_D_f1']} | {V['dec_D_acc']} |",
    ])

# ── baseline v1 vs corrected ─────────────────────────────────────────────────
import joblib
for ds, tag in DS.items():
    for ver, root in (('v1', V1), ('v2', V2)):
        m = json.loads((root / ds / 'metrics.json').read_text())
        for model in ('rf', 'cnn', 'lr', 'lstm', 'aerf'):
            V[f'{tag}_{ver}_{model}_f1'] = f(m[model]['macro_f1'], 4)
            V[f'{tag}_{ver}_{model}_acc'] = f(m[model]['accuracy'], 4)
    V[f'{tag}_v1_nfeat'] = str(joblib.load(V1 / ds / 'pipeline.pkl').n_features_)
    _p = joblib.load(V2 / ds / 'pipeline.pkl')
    V[f'{tag}_nfeat_mi'] = str(int(np.sum(_p.mi_mask_)))
    V['mi_threshold'] = f'{_p.mi_threshold:g}'
    V['rfecv_cv'] = {3: 'three', 5: 'five'}.get(_p.rfecv_cv, str(_p.rfecv_cv))
    V['rfecv_subsample'] = f'{_p.rfecv_subsample:,}'
    if _p.rfecv_ is not None:
        _nf = list(_p.rfecv_.cv_results_['n_features']); V['rfecv_floor'] = str(int(min(_nf)))
        V[f'{tag}_rfecv_at_floor'] = str(_p.n_features_ == min(_nf))

# ── per-dataset XAI results ──────────────────────────────────────────────────
for ds, tag in DS.items():
    P = per_seed(ds, 'performance')
    if 42 not in P:
        continue
    p42 = P[42]
    V[f'{tag}_ntest'] = f"{p42['n_test']:,}"
    V[f'{tag}_nfeat'] = str(p42['n_features'])
    V[f'{tag}_kw'] = f"{0.75 * np.sqrt(p42['n_features']):.2f}"     # LIME default kernel width
    V[f'{tag}_ncls'] = str(len(p42['classes']))
    V[f'{tag}_features'] = ', '.join(f'`{x}`' for x in p42['features'])
    for m in MODELS:
        V[f'{tag}_{m}_f1'] = f(p42[m]['macro_f1'], 4)
        V[f'{tag}_{m}_f1_seeds'] = rng_str([P[s][m]['macro_f1'] for s in P], 4)
        V[f'{tag}_{m}_fpr'] = pct(p42[m]['benign_fpr'], 1)
        V[f'{tag}_{m}_ms1000'] = f"{p42[m]['ms_per_1000']:.0f}"
    V[f'{tag}_rf_mb'] = f"{p42['rf']['pickle_mb']:.0f}"
    V[f'{tag}_rf_nodes'] = f"{p42['rf']['n_nodes']:,}"
    V[f'{tag}_cnn_params'] = f"{p42['cnn']['n_params']:,}"
    V[f'{tag}_cnn_mb'] = f"{p42['cnn']['file_mb']:.2f}"
    V['nseeds_done_' + tag] = str(len(P))

    # global SHAP (seed 42, corrected data)
    g = load2(ds, 'global_shap')
    if g:
        rows = ['| Rank | RF feature | Mean \\|SHAP\\| | 95% rank interval | CNN feature | Mean \\|SHAP\\| | 95% rank interval |',
                '|---|---|---|---|---|---|---|']
        for r in range(min(10, len(g['rf']['ranking']))):
            a, b = g['rf']['ranking'][r], g['cnn']['ranking'][r]
            rows.append(f"| {r + 1} | `{a['feature']}` | {a['mean_abs_shap']:.4f} | {a['rank_lo']}–{a['rank_hi']} "
                        f"| `{b['feature']}` | {b['mean_abs_shap']:.4f} | {b['rank_lo']}–{b['rank_hi']} |")
        tables[f'{tag}_global'] = '\n'.join(rows)
        for m in MODELS:
            V[f'{tag}_{m}_top1'] = g[m]['ranking'][0]['feature']
            V[f'{tag}_{m}_top3'] = andjoin(f"`{x['feature']}`" for x in g[m]['ranking'][:3])
        V[f'{tag}_xmodel_j5'] = f(g['cross_model']['jaccard@5'])
        V[f'{tag}_xmodel_j10'] = f(g['cross_model']['jaccard@10'])
        if 'rf_interactions' in g:
            V[f'{tag}_inter_top'] = andjoin(f"`{p['a']}`×`{p['b']}`" for p in g['rf_interactions']['top_pairs'][:3])

    # local: agreement + deletion
    L = per_seed(ds, LOCAL)
    if 42 in L:
        L42 = L[42]
        V[f'{tag}_chance_j5'] = f(L42['chance_j5'])
        V[f'{tag}_chance_field_j5'] = f(L42['chance_field_j5'])
        V[f'{tag}_nfields_local'] = str(L42['n_fields'])
        for m in MODELS:
            S = L42[m]['summary']
            for k, d in S.items():
                if isinstance(d, dict) and 'lo' in d:
                    V[f'{tag}_{m}_{k}'] = ci(d)
                    V[f'{tag}_{m}_{k}_mean'] = f(d['mean'])
                    V[f'{tag}_{m}_{k}_seeds'] = rng_str([L[s][m]['summary'][k]['mean'] for s in L])
            V[f'{tag}_{m}_shared_ge3'] = pct(S['share_shared_ge3']['mean'])
            V[f'{tag}_{m}_nlocal'] = str(S['j5']['n'])
            for k, d in L42[m]['paired'].items():
                V[f'{tag}_{m}_p_{k}'] = ci(d)
                V[f'{tag}_{m}_p_{k}_lo'] = f(d['lo'])
            # SHAP above LIME at every k under both replacement strategies, in every seed
            cells = [L[s][m]['paired'][f'{pre}_shap_minus_lime_{k}'] for s in L for pre in ('del', 'dels') for k in (1, 3, 5)]
            V[f'{tag}_{m}_shap_gt_lime_all'] = str(all(d['lo'] > 0 for d in cells))
            V[f'{tag}_{m}_shap_gt_lime_sig'] = str(sum(d['lo'] > 0 for d in cells))
            V[f'{tag}_{m}_shap_gt_lime_pos'] = str(sum(d['mean'] > 0 for d in cells))
            V[f'{tag}_{m}_shap_gt_lime_cells'] = str(len(cells))
            cells = [L[s][m]['paired'][f'{pre}_lime_minus_rand_{k}'] for s in L for pre in ('del', 'dels') for k in (1, 3, 5)]
            V[f'{tag}_{m}_lime_gt_rand_sig'] = str(sum(d['lo'] > 0 for d in cells))
            # per-class agreement from the per-record rows (true class)
            rows = L42[m]['rows']
            classes = p42['classes']
            pc = {}
            for r in rows:
                pc.setdefault(classes[r['true']], []).append(r['j5'])
            pc = {c: float(np.mean(v)) for c, v in pc.items()}
            lo, hi = min(pc, key=pc.get), max(pc, key=pc.get)
            V[f'{tag}_{m}_j5_min'] = f"{pc[lo]:.2f} ({cls_name(lo)})"
            V[f'{tag}_{m}_j5_max'] = f"{pc[hi]:.2f} ({cls_name(hi)})"
            # final round: mean over seeds with seed x record bootstrap; local SHAP vs global top-5
            V[f'{tag}_{m}_j5_3s'] = ci(boot2([[r['j5'] for r in L[s][m]['rows']] for s in L]))
            if g:
                gtop = [p42['features'].index(x['feature']) for x in g[m]['ranking'][:5]]
                jg = [len(set(np.argsort(-np.array(r['shap_abs']))[:5]) & set(gtop)) / len(set(np.argsort(-np.array(r['shap_abs']))[:5]) | set(gtop)) for r in rows]
                V[f'{tag}_{m}_j5_shap_global'] = ci(boot_ci_(jg))
                V[f'{tag}_{m}_j5_shap_global_mean'] = f(np.mean(jg))
            # twins excluded (records identical to a training record in the selected features)
            if TWIN.get(ds):
                keep = [r['j5'] for r in rows if r['test_idx'] not in TWIN[ds]]
                V[f'{tag}_{m}_j5_notwin'] = ci(boot_ci_(keep)); V[f'{tag}_{m}_n_notwin'] = str(len(keep))
                V[f'{tag}_{m}_twin_local_pct'] = pct(1 - len(keep) / len(rows))
                V[f'{tag}_{m}_j5_notwin_seeds'] = rng_str([np.mean([r['j5'] for r in L[s][m]['rows'] if r['test_idx'] not in TWIN[ds]]) for s in L])

    # stability (seed 42 only)
    St = load3(ds, STAB, 42)
    if St:
        for m in MODELS:
            S = St[m]['summary']
            for k in ('stab_1000', 'stab_5000', 'single_lime_vs_shap', 'consensus_lime_vs_shap', 'shap_self'):
                V[f'{tag}_{m}_{k}'] = ci(S[k])
                V[f'{tag}_{m}_{k}_mean'] = f(S[k]['mean'])
            for k, v in St[m]['share_ge_075'].items():
                V[f'{tag}_{m}_{k}_share'] = pct(v)
            V[f'{tag}_{m}_consensus_gain'] = ci(St[m]['paired_consensus_minus_single'], 3)
            _j = S['shap_self']['mean']; V[f'{tag}_{m}_shap_self_shared'] = f(10 * _j / (1 + _j), 1)
            V[f'{tag}_{m}_nstab'] = str(S['stab_1000']['n'])

    # counterfactuals: three search modes
    C = per_seed(ds, 'counterfactual')
    if 42 in C:
        C42 = C[42]
        V[f'{tag}_ngroups'] = str(len(C42['groups']))
        if 'protocol_state' in C42['groups']:
            V[f'{tag}_protocol_state_nfeat'] = str(len(C42['groups']['protocol_state']))
        _sz = sorted((len(v) for v in C42['groups'].values()), reverse=True)
        _lo4 = sum(sorted(_sz)[:4]); _hi4 = sum(_sz[:4])
        V[f'{tag}_max4_nfeat'] = str(_hi4) if _lo4 == _hi4 else f'{_lo4}–{_hi4}'
        V[f'{tag}_support_tau'] = f"{C42['support_tau']:.4f}"
        for m in MODELS:
            for mode in ('random', 'shap', 'attacker'):
                r = C42[m][mode]
                V[f'{tag}_{m}_cf_{mode}_succ'] = pct(r['success'])
                V[f'{tag}_{m}_cf_{mode}_succ_seeds'] = rng_str([C[s][m][mode]['success'] for s in C], 0, 100)
                V[f'{tag}_{m}_cf_{mode}_k'] = ci(r['k'])
                V[f'{tag}_{m}_cf_{mode}_k1'] = pct(r['success_within_1'])
                V[f'{tag}_{m}_cf_{mode}_q'] = f"{r['queries_median']:g}"
                V[f'{tag}_{m}_cf_{mode}_infeas'] = pct(r['infeasible_share'])
                gc_ = sorted(r['group_counts'].items(), key=lambda kv: -kv[1])
                n_succ = max(r['k']['n'], 1)
                V[f'{tag}_{m}_cf_{mode}_groups'] = andjoin(f"{g.replace('_', ' ')} ({100 * c / n_succ:.0f}%)" for g, c in gc_[:3])
                if gc_:
                    V[f'{tag}_{m}_cf_{mode}_top_group'] = gc_[0][0].replace('_', ' ')
                    V[f'{tag}_{m}_cf_{mode}_top_share'] = f"{100 * gc_[0][1] / n_succ:.0f}"
        rows = ['| Attack class | n (RF / CNN) | RF, all groups (%) | RF, attacker-controllable (%) [95% CI] | CNN, all groups (%) | CNN, attacker-controllable (%) [95% CI] |',
                '|---|---|---|---|---|---|']
        for c in C42['rf']['random']['per_class']:
            cells = []
            ns = [C42[m]['random']['per_class'].get(c, {}).get('n', 0) for m in MODELS]
            for m in MODELS:
                for mode in ('random', 'attacker'):
                    pcm = C42[m][mode]['per_class'].get(c)
                    if pcm and mode == 'attacker':
                        lo_, hi_ = wilson(round(pcm['n'] * pcm['success']), pcm['n'])
                        cells.append(f"{pct(pcm['success'])} [{pct(max(lo_, 0))}, {pct(min(hi_, 1))}]")
                    else:
                        cells.append(pct(pcm['success']) if pcm else '–')
            flag = '†' if TWIN_CLS.get(ds, {}).get(c, 0) > 0.5 else ''
            rows.append(f"| {cls_name(c)}{flag} | {ns[0]} / {ns[1]} | " + ' | '.join(cells) + ' |')
        tables[f'{tag}_cf'] = '\n'.join(rows)
        # attacker-controllable success: mean over seeds with a seed x record bootstrap; per seed (RF)
        for m in MODELS:
            g = [binvec(C[s][m]['attacker']['per_class']) for s in C]
            _b = boot2(g)
            V[f'{tag}_{m}_cf_attacker_succ_3s'] = f"{pct(_b['mean'])}% [{pct(_b['lo'])}, {pct(_b['hi'])}]"
            V[f'{tag}_{m}_cf_attacker_succ_3s_mean'] = pct(boot2(g)['mean'])
            V[f'{tag}_{m}_cf_attacker_succ_byseed'] = andjoin(f"{pct(C[s][m]['attacker']['success'])}%" for s in sorted(C))
            V[f'{tag}_{m}_cf_shap_succ'] = pct(C42[m]['shap']['success'])
            V[f'{tag}_{m}_cf_random_succ_exact'] = pct(C42[m]['random']['success'])
        if 'worms' in C42['rf']['random']['per_class']:
            V[f'{tag}_worms_ncf'] = f"{C42['rf']['random']['per_class']['worms']['n']} (RF) and {C42['cnn']['random']['per_class']['worms']['n']} (CNN)"

    # hardening: all groups vs attacker-controllable groups, three seeds
    for variant, stage in (('all', 'hardening'), ('att', 'hardening_attacker')):
        H = per_seed(ds, stage)
        if not H:
            continue
        V[f'{tag}_hard_{variant}_nseeds'] = str(len(H))
        for arm in ('original', 'counterfactual', 'control', 'control_copy'):
            if arm not in H[42]:
                continue
            ev = [H[s][arm]['evasion'] for s in H]
            V[f'{tag}_hard_{variant}_{arm}_ev'] = f"{100 * np.mean(ev):.0f}"
            V[f'{tag}_hard_{variant}_{arm}_ev_seeds'] = rng_str(ev, 0, 100)
            V[f'{tag}_hard_{variant}_{arm}_f1'] = f(np.mean([H[s][arm]['macro_f1'] for s in H]), 4)
            V[f'{tag}_hard_{variant}_{arm}_f1_seeds'] = rng_str([H[s][arm]['macro_f1'] for s in H], 4)
            V[f'{tag}_hard_{variant}_{arm}_fpr'] = f"{100 * np.mean([H[s][arm]['benign_fpr'] for s in H]):.2f}"
        V[f'{tag}_hard_{variant}_naug'] = rng_str([H[s]['n_augmented'] for s in H], 0)
        V[f'{tag}_hard_{variant}_nquery'] = rng_str([H[s]['n_query'] for s in H], 0)
        # counterfactual arm below both original and control in every seed (CIs separate)
        V[f'{tag}_hard_{variant}_cf_beats_both'] = str(all(
            H[s]['counterfactual']['evasion_ci']['hi'] < min(H[s][a]['evasion_ci']['lo'] for a in ('original', 'control', 'control_copy') if a in H[s])
            for s in H))
        V[f'{tag}_hard_{variant}_cf_sep_seeds'] = str(sum(
            H[s]['counterfactual']['evasion_ci']['hi'] < min(H[s][a]['evasion_ci']['lo'] for a in ('original', 'control', 'control_copy') if a in H[s])
            for s in H))
        sep = lambda arms_: str(sum(H[s]['counterfactual']['evasion_ci']['hi'] < min(H[s][a]['evasion_ci']['lo'] for a in arms_ if a in H[s]) for s in H))
        V[f'{tag}_hard_{variant}_sep_ctl'] = sep(('original', 'control'))
        V[f'{tag}_hard_{variant}_sep_copy'] = sep(('control_copy',))
        V[f'{tag}_hard_{variant}_ev42'] = {a: ci(H[42][a]['evasion_ci'], pct=True) for a in H[42] if isinstance(H[42][a], dict) and 'evasion_ci' in H[42][a]}
        for a, v in V[f'{tag}_hard_{variant}_ev42'].items():
            V[f'{tag}_hard_{variant}_{a}_ev42'] = v
        del V[f'{tag}_hard_{variant}_ev42']
        # per-class evasion (mean over seeds) for the attacker variant
        for a in ('original', 'counterfactual', 'control', 'control_copy'):
            if a not in H[42]:
                continue
            g = [binvec({c: v for c, v in H[s][a]['evasion_per_class'].items()}, counts=H[s]['query_per_class']) for s in H]
            V[f'{tag}_hard_{variant}_{a}_ev_3s'] = ci(boot2(g), pct=True)
            for c in H[42][a]['evasion_per_class']:
                vals = [H[s][a]['evasion_per_class'].get(c) for s in H]
                vals = [v for v in vals if v is not None]
                V[f'{tag}_hard_{variant}_{a}_cls_{c}'] = f"{100 * np.mean(vals):.0f}"
    # port check (v2 stage, corrected data)
    Pt = load2(ds, 'ports')
    if Pt:
        if Pt.get('ports'):
            V[f'{tag}_ports'] = andjoin(f'`{x}`' for x in Pt['ports'])
            V[f'{tag}_f1_ports'] = f(Pt['macro_f1_with_ports'], 4)
            V[f'{tag}_f1_noports'] = f(Pt['macro_f1_without_ports'], 4)
        else:
            V[f'{tag}_ports'] = 'none'

    # TTL removed before feature selection
    T = load3(ds, 'ttl_reselect', 42)
    if T and 'rf_macro_f1' in T:
        V[f'{tag}_ttl_removed'] = andjoin(f'`{x}`' for x in T['removed_raw'])
        V[f'{tag}_ttl_rf_f1'] = f(T['rf_macro_f1'], 4)
        V[f'{tag}_ttl_cnn_f1'] = f(T['cnn_macro_f1'], 4)
        V[f'{tag}_ttl_nfeat'] = str(len(T['features_selected']))
        V[f'{tag}_ttl_features'] = ', '.join(f'`{x}`' for x in T['features_selected'])
        r = T['sttl_rule_test']
        V[f'{tag}_sttl_rule_bin'] = pct(r['binary_accuracy'], 1)
        V[f'{tag}_sttl_rule_cls'] = pct(r['class_accuracy'], 1)
        V[f'{tag}_sttl_rule_f1'] = f(r['class_macro_f1'], 4)
        V[f'{tag}_majority_test'] = pct(r['majority_class_accuracy'], 1)
        drops = sorted(((c, p42['rf']['per_class_f1'][c] - T['rf_per_class'][c]) for c in T['rf_per_class']), key=lambda kv: -kv[1])
        V[f'{tag}_ttl_worst'] = andjoin(f"{cls_name(c)} {p42['rf']['per_class_f1'][c]:.2f} → {T['rf_per_class'][c]:.2f}" for c, _ in drops[:2])

    # explanation-quality table (seed 42 CIs, seed range for the headline measures)
    if 42 in L and St:
        S = {m: L[42][m]['summary'] for m in MODELS}
        T2 = {m: St[m]['summary'] for m in MODELS}
        rows = ['| Measure | RF | CNN |', '|---|---|---|']
        add = lambda lab, a, b: rows.append(f'| {lab} | {a} | {b} |')
        add('Top-5 Jaccard, SHAP vs LIME (same record)', ci(S['rf']['j5']), ci(S['cnn']['j5']))
        add('Top-5 Jaccard, range of means over three seeds', V[f'{tag}_rf_j5_seeds'], V[f'{tag}_cnn_j5_seeds'])
        add('Shared top-5 features (of 5)', ci(S['rf']['shared5']), ci(S['cnn']['shared5']))
        add(f"Chance-corrected top-5 Jaccard (chance = {V[f'{tag}_chance_j5']})", ci(S['rf']['j5_chance_corrected']), ci(S['cnn']['j5_chance_corrected']))
        add('Top-5 Jaccard on fields (one-hot columns merged)', ci(S['rf']['fj5']), ci(S['cnn']['fj5']))
        add('Spearman ρ of \\|attribution\\|', ci(S['rf']['rho']), ci(S['cnn']['rho']))
        add('LIME surrogate R²', ci(S['rf']['lime_r2']), ci(S['cnn']['lime_r2']))
        add('LIME self-agreement, 1,000 samples', ci(T2['rf']['stab_1000']), ci(T2['cnn']['stab_1000']))
        add('LIME self-agreement, 5,000 samples', ci(T2['rf']['stab_5000']), ci(T2['cnn']['stab_5000']))
        add('SHAP self-agreement', ci(T2['rf']['shap_self']), ci(T2['cnn']['shap_self']))
        add('Consensus LIME (20 runs) vs SHAP', ci(T2['rf']['consensus_lime_vs_shap']), ci(T2['cnn']['consensus_lime_vs_shap']))
        for pre, plab in (('del', 'training mean'), ('dels', 'random training record')):
            for name, lab in (('shap', 'SHAP'), ('lime', 'LIME'), ('rand', 'random')):
                add(f'Confidence drop, top-3 {lab} features → {plab}', ci(S['rf'][f'{pre}_{name}_3']), ci(S['cnn'][f'{pre}_{name}_3']))
            add(f'Paired difference SHAP − LIME, top-3 → {plab}', ci(L[42]['rf']['paired'][f'{pre}_shap_minus_lime_3']),
                ci(L[42]['cnn']['paired'][f'{pre}_shap_minus_lime_3']))
        tables[f'{tag}_quality'] = '\n'.join(rows)


# ── v3.1: fixed-feature decomposition, deletion, SHAP budget, feature-space copies ──
Df = load3('UNSW_NB15', 'leakage_decomposition_fixed')
if Df:
    for pair, tag_ in (('dups_kept', 'kept'), ('dups_removed', 'removed')):
        R_ = Df[pair]['seeds']
        V[f'decf_{tag_}_with_f1'] = f(R_['42']['with_id']['macro_f1'], 4)
        V[f'decf_{tag_}_without_f1'] = f(R_['42']['without_id']['macro_f1'], 4)
        V[f'decf_{tag_}_with_f1_seeds'] = rng_str([r['with_id']['macro_f1'] for r in R_.values()], 4)
        V[f'decf_{tag_}_without_f1_seeds'] = rng_str([r['without_id']['macro_f1'] for r in R_.values()], 4)
        V[f'decf_{tag_}_effect'] = ci(R_['42']['id_effect'], 3)
        V[f'decf_{tag_}_effect_mean'] = f(R_['42']['id_effect']['mean'], 3)
        V[f'decf_{tag_}_effect_seeds'] = rng_str([r['id_effect']['mean'] for r in R_.values()], 3)
        V[f'decf_{tag_}_sig_seeds'] = str(sum(r['id_effect']['lo'] > 0 for r in R_.values()))
        V[f'decf_{tag_}_n_test'] = f"{Df[pair]['n_test']:,}"
        V[f'decf_{tag_}_with_acc'] = f(R_['42']['with_id']['accuracy'], 4)
        V[f'decf_{tag_}_without_acc'] = f(R_['42']['without_id']['accuracy'], 4)
        _ae = [r['with_id']['accuracy'] - r['without_id']['accuracy'] for r in R_.values()]
        V[f'decf_{tag_}_acc_effect_mean'] = f(float(np.mean(_ae)), 3)
        V[f'decf_{tag_}_acc_effect_seeds'] = rng_str(_ae, 3)
    V['decf_nfeat'] = str(len(Df['features']))
    V['dec_reselect_kept'] = f(Dc['A_original']['full_test']['macro_f1'] - Dc['B_id_removed_duplicates_kept']['full_test']['macro_f1'], 3)
    V['dec_reselect_removed'] = f(Dc['C_id_kept_duplicates_removed']['full_test']['macro_f1'] - Dc['D_corrected']['full_test']['macro_f1'], 3)
    tables['decomposition'] = '\n'.join([
        '| Model and features | `id` | Duplicates | Test set | Test records | Macro-F1 (seed 42) | Macro-F1, range over seeds | Accuracy (seed 42) |',
        '|---|---|---|---|---|---|---|---|',
        f"| Original model (earlier pipeline) | kept | kept | original, all | {V['dec_A_n']} | {V['dec_A_f1']} | – | {V['dec_A_acc']} |",
        f"| Original model (earlier pipeline) | kept | kept | original, no copy in training | {V['dec_Aunseen_n']} | {V['dec_Aunseen_f1']} | – | {V['dec_Aunseen_acc']} |",
        f"| Original model (earlier pipeline) | kept | kept | original, copy in training | {V['dec_Aseen_n']} | {V['dec_Aseen_f1']} | – | {V['dec_Aseen_acc']} |",
        f"| RF, {V['decf_nfeat']} corrected features + `id` | kept | kept | split 1 | {V['decf_kept_n_test']} | {V['decf_kept_with_f1']} | {V['decf_kept_with_f1_seeds']} | {V['decf_kept_with_acc']} |",
        f"| RF, {V['decf_nfeat']} corrected features | removed | kept | split 1 | {V['decf_kept_n_test']} | {V['decf_kept_without_f1']} | {V['decf_kept_without_f1_seeds']} | {V['decf_kept_without_acc']} |",
        f"| RF, {V['decf_nfeat']} corrected features + `id` | kept | removed | split 2 | {V['decf_removed_n_test']} | {V['decf_removed_with_f1']} | {V['decf_removed_with_f1_seeds']} | {V['decf_removed_with_acc']} |",
        f"| RF, {V['decf_nfeat']} corrected features (corrected pipeline) | removed | removed | split 2 | {V['decf_removed_n_test']} | {V['decf_removed_without_f1']} | {V['decf_removed_without_f1_seeds']} | {V['decf_removed_without_acc']} |",
    ])

STRATS = (('mean', 'training mean'), ('record', 'random training record'), ('gauss', "Gaussian (LIME's sampling)"),
          ('condx', 'nearest records, conditional'))
for ds, tag in DS.items():
    Dl = per_seed(ds, DEL)
    if 42 not in Dl:
        continue
    for m in MODELS:
        S = Dl[42][m]['summary']; P = Dl[42][m]['paired']
        for st, _ in STRATS:
            for k in (1, 3, 5):
                for name in ('shap', 'lime', 'rand'):
                    V[f'{tag}_{m}_d_{st}_{name}_{k}'] = ci(S[f'{st}_{name}_{k}'])
                    V[f'{tag}_{m}_d_{st}_{name}_{k}_mean'] = f(S[f'{st}_{name}_{k}']['mean'])
                for a, b in (('shap', 'lime'), ('shap', 'rand'), ('lime', 'rand')):
                    V[f'{tag}_{m}_d_{st}_{a}_{b}_{k}'] = ci(P[f'{st}_{a}_minus_{b}_{k}'])
        cells = lambda a, b, sts: [Dl[s][m]['paired'][f'{st}_{a}_minus_{b}_{k}'] for s in Dl for st in sts for k in (1, 3, 5)]
        for a, b in (('shap', 'lime'), ('shap', 'rand'), ('lime', 'rand')):
            c = cells(a, b, [x for x, _ in STRATS])
            V[f'{tag}_{m}_d_{a}_{b}_sig'] = str(sum(d['lo'] > 0 for d in c))
            V[f'{tag}_{m}_d_{a}_{b}_pos'] = str(sum(d['mean'] > 0 for d in c))
            V[f'{tag}_{m}_d_{a}_{b}_cells'] = str(len(c))
            for st, _ in STRATS:
                c = cells(a, b, [st])
                V[f'{tag}_{m}_d_{st}_{a}_{b}_sig'] = str(sum(d['lo'] > 0 for d in c))
                V[f'{tag}_{m}_d_{st}_{a}_{b}_cells'] = str(len(c))
        V[f'{tag}_{m}_d_cond_ratio'] = f(S['condx_shap_3']['mean'] / S['mean_shap_3']['mean'])
    Lq = load3(ds, LOCAL, 42); Stq = load3(ds, STAB, 42)
    if Lq and Stq:
        Sx = {m: Lq[m]['summary'] for m in MODELS}; T2 = {m: Stq[m]['summary'] for m in MODELS}
        rows = ['| Measure | RF | CNN |', '|---|---|---|']
        add = lambda lab, a, b: rows.append(f'| {lab} | {a} | {b} |')
        add('Top-5 Jaccard, SHAP vs LIME (same record)', ci(Sx['rf']['j5']), ci(Sx['cnn']['j5']))
        add('Top-5 Jaccard, range of means over three seeds', V[f'{tag}_rf_j5_seeds'], V[f'{tag}_cnn_j5_seeds'])
        add('Top-5 Jaccard, mean over three seeds [seed × record bootstrap CI]', V[f'{tag}_rf_j5_3s'], V[f'{tag}_cnn_j5_3s'])
        add('Shared top-5 features (of 5)', ci(Sx['rf']['shared5']), ci(Sx['cnn']['shared5']))
        add(f"Chance-corrected top-5 Jaccard (chance = {V[f'{tag}_chance_j5']})", ci(Sx['rf']['j5_chance_corrected']), ci(Sx['cnn']['j5_chance_corrected']))
        if int(V[f'{tag}_nfields_local']) < int(V[f'{tag}_nfeat']):   # identical to the feature level when no feature is one-hot
            add(f"Top-5 Jaccard on fields (chance = {V[f'{tag}_chance_field_j5']})", ci(Sx['rf']['fj5']), ci(Sx['cnn']['fj5']))
        add('Top-5 Jaccard, local SHAP vs global SHAP top-5 (baseline)', V[f'{tag}_rf_j5_shap_global'], V[f'{tag}_cnn_j5_shap_global'])
        add('Spearman ρ of \\|attribution\\|', ci(Sx['rf']['rho']), ci(Sx['cnn']['rho']))
        add('LIME surrogate R²', ci(Sx['rf']['lime_r2']), ci(Sx['cnn']['lime_r2']))
        add('LIME self-agreement, 1,000 samples (20 runs)', ci(T2['rf']['stab_1000']), ci(T2['cnn']['stab_1000']))
        add('LIME self-agreement, 5,000 samples (5 runs)', ci(T2['rf']['stab_5000']), ci(T2['cnn']['stab_5000']))
        add('SHAP self-agreement (new backgrounds)', ci(T2['rf']['shap_self']), ci(T2['cnn']['shap_self']))
        add('Consensus LIME (20 runs) vs SHAP', ci(T2['rf']['consensus_lime_vs_shap']), ci(T2['cnn']['consensus_lime_vs_shap']))
        for st, lab in STRATS:
            Ssr, Ssc = Dl[42]['rf']['summary'], Dl[42]['cnn']['summary']
            trip = lambda S_: ' / '.join(f(S_[f'{st}_{n}_3']['mean']) for n in ('shap', 'lime', 'rand'))
            add(f'Confidence drop, top-3 → {lab}: SHAP / LIME / random', trip(Ssr), trip(Ssc))
            add('  paired difference SHAP − LIME', V[f'{tag}_rf_d_{st}_shap_lime_3'], V[f'{tag}_cnn_d_{st}_shap_lime_3'])
        tables[f'{tag}_quality'] = '\n'.join(rows)
        # correct-only agreement and deletion (misclassified records excluded)
        for m in MODELS:
            sc = Lq[m]['summary_correct_only']
            V[f'{tag}_{m}_n_correct'] = str(Lq[m]['n_correct'])
            V[f'{tag}_{m}_j5_correct'] = ci(sc['j5'])
            V[f'{tag}_{m}_pct_wrong'] = f"{100 * (1 - Lq[m]['n_correct'] / Lq[m]['summary']['j5']['n']):.0f}"

    # robustness: LIME ranked by raw weight (slope per standard deviation), the earlier analysis
    Lr, Dr, Sr = per_seed(ds, 'local'), per_seed(ds, 'deletion'), load3(ds, 'stability', 42)
    if 42 in Lr and 42 in Dr and Sr:
        for m in MODELS:
            S = Lr[42][m]['summary']
            for k in ('j5', 'shared5', 'rho', 'fj5', 'j5_chance_corrected'):
                V[f'{tag}_{m}_raw_{k}'] = ci(S[k]); V[f'{tag}_{m}_raw_{k}_mean'] = f(S[k]['mean'])
                V[f'{tag}_{m}_raw_{k}_seeds'] = rng_str([Lr[s][m]['summary'][k]['mean'] for s in Lr])
            for k in ('stab_1000', 'stab_5000', 'consensus_lime_vs_shap'):
                V[f'{tag}_{m}_raw_{k}'] = ci(Sr[m]['summary'][k]); V[f'{tag}_{m}_raw_{k}_mean'] = f(Sr[m]['summary'][k]['mean'])
            c = [Dr[s][m]['paired'][f'{st}_shap_minus_lime_{k}'] for s in Dr for st in ('mean', 'record', 'gauss', 'cond') for k in (1, 3, 5)]
            V[f'{tag}_{m}_raw_d_shap_lime_sig'] = str(sum(d['lo'] > 0 for d in c))
            V[f'{tag}_{m}_raw_d_lime_shap_sig'] = str(sum(d['hi'] < 0 for d in c))
            V[f'{tag}_{m}_raw_d_cells'] = str(len(c))
            c = [Dr[s][m]['paired'][f'{st}_lime_minus_rand_{k}'] for s in Dr for st in ('mean', 'record', 'gauss', 'cond') for k in (1, 3, 5)]
            V[f'{tag}_{m}_raw_d_lime_rand_sig'] = str(sum(d['lo'] > 0 for d in c))
            V[f'{tag}_{m}_raw_d_mean_lime_3_mean'] = f(Dr[42][m]['summary']['mean_lime_3']['mean'])
            # excluding exact copies of the record from the conditional donors
            Dc_ = per_seed(ds, DEL)
            V[f'{tag}_{m}_condx_vs_cond_max'] = f(max(abs(Dc_[s][m]['summary'][f'condx_{n}_{k}']['mean'] - Dc_[s][m]['summary'][f'cond_{n}_{k}']['mean'])
                                                   for s in Dc_ for n in ('shap', 'lime', 'rand') for k in (1, 3, 5)), 3)
        # LIME significantly above SHAP in any cell, either ranking
        V[f'{tag}_lime_gt_shap_any'] = str(sum(int(V[f'{tag}_{m}_raw_d_lime_shap_sig']) for m in MODELS) +
                                           sum(sum(d['hi'] < 0 for s in Dl for st, _ in STRATS for k in (1, 3, 5)
                                                   for d in [Dl[s][m]['paired'][f'{st}_shap_minus_lime_{k}']]) for m in MODELS))
    Hr = per_seed(ds, 'hardening_attacker_r3')
    if Hr:
        V[f'{tag}_copy_unsupported'] = rng_str([Hr[s]['n_copy_unsupported'] for s in Hr], 0)
        V[f'{tag}_copy_unsupported_pct'] = rng_str([100 * Hr[s]['n_copy_unsupported'] / Hr[s]['n_augmented'] for s in Hr], 0)

    B_ = load3(ds, 'shap_budget', 42)
    if B_:
        for name, r in B_['cnn'].items():
            V[f'{tag}_cnn_sb_{name}'] = ci(r['self_agreement'])
            V[f'{tag}_cnn_sb_{name}_mean'] = f(r['self_agreement']['mean'])
            _j = r['self_agreement']['mean']; V[f'{tag}_cnn_sb_{name}_shared'] = f(10 * _j / (1 + _j), 1)   # J -> shared of 5
        for name, r in B_['rf'].items():
            V[f'{tag}_rf_sb_{name}'] = ci(r['self_agreement'])

    Cp = load3(ds, 'feature_space_copies')
    if Cp:
        V[f'{tag}_fcopy_pct'] = pct(Cp['share_copy_with_label'], 1)
        V[f'{tag}_fcopy_feat_pct'] = pct(Cp['share_copy_features_only'], 1)
        if 'share_copy_with_label_8dp' in Cp:
            V[f'{tag}_fcopy_8dp_pct'] = pct(Cp['share_copy_with_label_8dp'], 1)
        pcc = sorted(Cp['per_class_copy_with_label'].items(), key=lambda kv: -kv[1])
        V[f'{tag}_fcopy_top'] = andjoin(f"{cls_name(c)} {100 * v:.0f}%" for c, v in pcc[:2])
        for m in MODELS:
            V[f'{tag}_{m}_f1_nocopy'] = f(Cp['seeds']['42'][m]['macro_f1_without_copies'], 4)
            V[f'{tag}_{m}_f1_nocopy_seeds'] = rng_str([r[m]['macro_f1_without_copies'] for r in Cp['seeds'].values()], 4)
            V[f'{tag}_{m}_acc_copies'] = f(Cp['seeds']['42'][m]['accuracy_on_copies'] or 0, 3)
            V[f'{tag}_{m}_acc_nocopies'] = f(Cp['seeds']['42'][m]['accuracy_without_copies'], 3)

_r = [float(V[f'{t}_{m}_d_cond_ratio']) for t in ('TON', 'UNSW') for m in MODELS if f'{t}_{m}_d_cond_ratio' in V]
if _r:
    V['d_cond_ratio_range'] = f'{min(_r):.2f}–{max(_r):.2f}'

# ── final review round: re-analysis of saved outputs ─────────────────────────
for ds, tag in DS.items():
    Dl = per_seed(ds, DEL)
    if 42 not in Dl:
        continue
    for m in MODELS:
        S = Dl[42][m]['summary']
        for nm in ('lime', 'rand'):
            V[f'{tag}_{m}_d_cond_ratio_{nm}'] = f(S[f'condx_{nm}_3']['mean'] / S[f'mean_{nm}_3']['mean'])
        # non-significant SHAP - LIME cells and the strategies they fall in
        ns_ = [(st, k) for s in Dl for st, _ in STRATS for k in (1, 3, 5) if Dl[s][m]['paired'][f'{st}_shap_minus_lime_{k}']['lo'] <= 0]
        V[f'{tag}_{m}_d_shap_lime_nonsig'] = str(len(ns_))
        # twins excluded (UNSW: 13.7% of test records have a feature-space twin in training)
        if TWIN.get(ds):
            for st, _ in STRATS:
                c = []
                for s in Dl:
                    rr = [r for r in Dl[s][m]['rows'] if r['test_idx'] not in TWIN[ds]]
                    for k in (1, 3, 5):
                        c.append(X3.paired_ci([r[f'{st}_shap_{k}'] for r in rr], [r[f'{st}_lime_{k}'] for r in rr]))
                    if s == 42:
                        V[f'{tag}_{m}_d_{st}_shap_lime_3_notwin'] = ci(X3.paired_ci([r[f'{st}_shap_3'] for r in rr], [r[f'{st}_lime_3'] for r in rr]))
                V[f'{tag}_{m}_d_{st}_shap_lime_sig_notwin'] = str(sum(d['lo'] > 0 for d in c))
            allc = [X3.paired_ci([r[f'{st}_shap_{k}'] for r in Dl[s][m]['rows'] if r['test_idx'] not in TWIN[ds]],
                                 [r[f'{st}_lime_{k}'] for r in Dl[s][m]['rows'] if r['test_idx'] not in TWIN[ds]])
                    for s in Dl for st, _ in STRATS for k in (1, 3, 5)]
            V[f'{tag}_{m}_d_shap_lime_sig_notwin'] = str(sum(d['lo'] > 0 for d in allc))
            V[f'{tag}_{m}_d_shap_lime_pos_notwin'] = str(sum(d['mean'] > 0 for d in allc))
    # normalised agreement J / sqrt(J_SHAP,self * J_LIME,self) (means; stability subsample for the ceilings)
    St = load3(ds, STAB, 42); Lq = load3(ds, LOCAL, 42)
    if St and Lq:
        for m in MODELS:
            j = Lq[m]['summary']['j5']['mean']; a_ = St[m]['summary']['shap_self']['mean']; b_ = St[m]['summary']['stab_1000']['mean']
            V[f'{tag}_{m}_j5_norm'] = f(j / np.sqrt(a_ * b_))
            V[f'{tag}_{m}_j5_ceiling'] = f(np.sqrt(a_ * b_))
    P42 = load3(ds, 'performance', 42)
    if P42:
        cc = P42['class_counts_test']; n_ = sum(cc.values()); b = cc['normal'] / n_
        V[f'{tag}_majority_bin'] = pct(max(b, 1 - b), 1)
        if 'worms' in cc:
            V[f'{tag}_worms_ntest'] = str(cc['worms'])
    Ha = per_seed(ds, 'hardening_attacker')
    if Ha and 'worms' in Ha[42]['query_per_class']:
        V[f'{tag}_worms_nhard'] = rng_str([Ha[s]['query_per_class']['worms'] for s in Ha], 0)
if 'TON_cnn_d_shap_lime_pos' in V and 'UNSW_cnn_d_shap_lime_pos' in V:
    _t, _u, _c = V['TON_cnn_d_shap_lime_pos'], V['UNSW_cnn_d_shap_lime_pos'], V['TON_cnn_d_shap_lime_cells']
    V['cnn_pos_phrase'] = f'{_t} of {_c} on each dataset' if _t == _u else f'{_t} on TON-IoT and {_u} on UNSW-NB15'
if 'UNSW_hard_att_control_ev' in V:
    _a1, _a2 = V['UNSW_hard_att_control_ev'], V['UNSW_hard_att_control_copy_ev']
    _r1, _r2 = V['UNSW_hard_att_control_ev_seeds'], V['UNSW_hard_att_control_copy_ev_seeds']
    V['UNSW_hard_ctl_phrase'] = (f'both controls give {_a1}% (range over seeds {_r1}% for each)' if (_a1, _r1) == (_a2, _r2) else
                                 f'the interpolation control gives {_a1}% ({_r1}%) and the benign-donor control {_a2}% ({_r2}%)')
_a = [int(V[f'{t}_{m}_cf_attacker_succ_3s_mean']) for t in ('TON', 'UNSW') for m in MODELS if f'{t}_{m}_cf_attacker_succ_3s_mean' in V]
if _a:
    V['cf_att_min'], V['cf_att_max'] = str(min(_a)), str(max(_a))
for nm in ('lime', 'rand'):
    _r = [float(V[f'{t}_{m}_d_cond_ratio_{nm}']) for t in ('TON', 'UNSW') for m in MODELS if f'{t}_{m}_d_cond_ratio_{nm}' in V]
    if _r:
        V[f'd_cond_ratio_range_{nm}'] = f'{min(_r):.2f}–{max(_r):.2f}'
if Df:
    for pair, tag_ in (('dups_kept', 'kept'), ('dups_removed', 'removed')):
        r42 = Df[pair]['seeds']['42']
        V[f'decf_{tag_}_acc_effect42'] = f(r42['with_id']['accuracy'] - r42['without_id']['accuracy'], 3)

# ── final review round: new runs (run_xai_final.py); absent until the queue has finished ──
STR4 = ('mean', 'record', 'gauss', 'condx')
LS_CFG = (('cont_w0.5', 'w05'), ('cont_w1', 'w1'), ('cont_w2', 'w2'), ('disc', 'disc'))   # (json key, placeholder tag)
_lead, _ncell, _posneg, _pos_any = 0, 0, 0, False
for ds, tag in DS.items():
    Ls = loadF(ds, 'lime_sens', 42)
    if not Ls:
        continue
    V[f'{tag}_ls_kw'] = f"{Ls['default_kernel_width']:.2f}"
    V['ls_nper'] = str(Ls['n_per_class'])
    g = load2(ds, 'global_shap'); feats = load3(ds, 'performance', 42)['features']
    for m in MODELS:
        S, P = Ls[m]['summary'], Ls[m]['paired']
        V[f'{tag}_{m}_ls_n'] = str(Ls[m]['n'])
        for cfg, ct in LS_CFG:
            V[f'{tag}_{m}_ls_{ct}_j5'] = ci(S[f'{cfg}_j5'])
            V[f'{tag}_{m}_ls_{ct}_j5cc'] = ci(S[f'{cfg}_j5_chance_corrected'])
            V[f'{tag}_{m}_ls_{ct}_r2'] = f(S[f'{cfg}_r2']['mean'])
            cells = [P[f'{st}_shap_minus_{cfg}_{k}'] for st in STR4 for k in (1, 3, 5)]
            V[f'{tag}_{m}_ls_{ct}_sig'] = str(sum(d['lo'] > 0 for d in cells))
            V[f'{tag}_{m}_ls_{ct}_neg'] = str(sum(d['hi'] < 0 for d in cells))
            V[f'{tag}_{m}_ls_{ct}_d_mean_3'] = ci(P[f'mean_shap_minus_{cfg}_3'])
            V[f'{tag}_{m}_ls_{ct}_d_condx_3'] = ci(P[f'condx_shap_minus_{cfg}_3'])
            k3 = [P[f'{st}_shap_minus_{cfg}_3']['mean'] > 0 for st in STR4]
            _lead += all(k3); _ncell += 1
        cells = [P[f'{st}_shappos_minus_limepos_{k}'] for st in STR4 for k in (1, 3, 5)]
        V[f'{tag}_{m}_pos_sig'] = str(sum(d['lo'] > 0 for d in cells))
        V[f'{tag}_{m}_pos_neg'] = str(sum(d['hi'] < 0 for d in cells))
        _posneg += sum(d['hi'] < 0 for d in cells); _pos_any = True
        V[f'{tag}_{m}_pos_d_mean_3'] = ci(P['mean_shappos_minus_limepos_3'])
        V[f'{tag}_{m}_pos_d_condx_3'] = ci(P['condx_shappos_minus_limepos_3'])
        V[f'{tag}_{m}_abs_d_mean_3_ls'] = ci(P['mean_shap_minus_cont_w1_3'])
        V[f'{tag}_{m}_shap_npos5'] = f(S['shap_npos5']['mean'], 1)
        V[f'{tag}_{m}_lime_npos5'] = f(S['cont_w1_npos5']['mean'], 1)
        if g:
            gtop = set(feats.index(x['feature']) for x in g[m]['ranking'][:5])
            jl = [len(set(r['cont_w1_top5']) & gtop) / len(set(r['cont_w1_top5']) | gtop) for r in Ls[m]['rows']]
            V[f'{tag}_{m}_j5_lime_global'] = ci(boot_ci_(jl))
if _ncell == 16:      # both datasets finished
    V['ls_lead_cells'] = f'{_lead} of {_ncell}'
    V['ls_lead_all'] = str(_lead == _ncell)
    V['ls_conclusion'] = ("SHAP's lead in the deletion test therefore does not depend on LIME's kernel width or representation."
                          if _lead == _ncell else
                          "SHAP's lead in the deletion test therefore holds for LIME in continuous mode at its default kernel width, "
                          "but not for every LIME configuration, and our faithfulness comparison should be read as one of that configuration.")
    V['pos_conclusion'] = ("Ranking by sign does not reverse the comparison in any combination." if _posneg == 0 else
                           "With signed ranking LIME is significantly more faithful in some combinations, so part of SHAP's lead "
                           "under the absolute ranking comes from the ranking itself.")

for ds, tag in DS.items():
    Hp = {s: r for s in SEEDS if (r := loadF(ds, 'hardening_paired', s)) is not None}
    if len(Hp) < 3:
        continue
    for other, lab in (('control_copy', 'copy'), ('original', 'orig'), ('control', 'ctl')):
        ps, d42 = [], None
        for s in SEEDS:
            R_ = Hp[s]['records']
            p_, n10, n01 = mcnemar_p(R_[f'evaded_{other}'], R_['evaded_counterfactual'])   # n10: evaded other but not cf
            ps.append(p_)
            if s == 42:
                V[f'{tag}_mcn_{lab}_diff42'] = ci(X3.paired_ci(np.array(R_[f'evaded_{other}'], float), np.array(R_['evaded_counterfactual'], float)), pct=True)
                V[f'{tag}_mcn_{lab}_disc42'] = f'{n10} against {n01}'
        V[f'{tag}_mcn_{lab}_p_byseed'] = andjoin(pfull(p) for p in ps)
        V[f'{tag}_mcn_{lab}_nsig'] = str(sum(p < 0.05 for p in ps))
        # pooled over seeds: stratified (Mantel-Haenszel) McNemar = exact test on the summed discordant pairs
        from scipy.stats import binomtest
        b_ = sum(mcnemar_p(Hp[s]['records'][f'evaded_{other}'], Hp[s]['records']['evaded_counterfactual'])[1] for s in SEEDS)
        c_ = sum(mcnemar_p(Hp[s]['records'][f'evaded_{other}'], Hp[s]['records']['evaded_counterfactual'])[2] for s in SEEDS)
        V[f'{tag}_mcn_{lab}_pooled_p'] = pfull(binomtest(b_, b_ + c_, 0.5).pvalue) if b_ + c_ else 'p = 1.000'
        V[f'{tag}_mcn_{lab}_diff_3s'] = ci(boot2([np.array(Hp[s]['records'][f'evaded_{other}'], float) - np.array(Hp[s]['records']['evaded_counterfactual'], float) for s in SEEDS]), pct=True)
    _n = int(V[f'{tag}_mcn_copy_nsig']); _pp = V[f'{tag}_mcn_copy_pooled_p']
    _pooled_sig = _pp.startswith('p <') or float(_pp.split('=')[-1]) < 0.05
    V[f'{tag}_mcn_conclusion'] = (
        "With the pairing used, the counterfactuals beat the benign-donor control in every seed on UNSW-NB15." if _n == 3 else
        f"Pooled over seeds the counterfactuals beat the benign-donor control on UNSW-NB15, but per seed the difference is significant in {_n} of 3 seeds, so it should be read as a consistent tendency rather than a robust per-model effect." if _pooled_sig else
        f"On UNSW-NB15 the advantage of the counterfactuals over benign-donor copies is therefore not robust: it holds in the mean over seeds but is significant in {_n} of 3 seeds and not when pooled.")
    # reproduces Table 9 (hardening_attacker_r3)?
    r3 = per_seed(ds, 'hardening_attacker_r3')
    V[f'{tag}_hp_reproduces'] = str(all(abs(Hp[s][a]['evasion'] - r3[s][a]['evasion']) < 1e-9 for s in SEEDS for a in ('original', 'counterfactual', 'control', 'control_copy')))
    V[f'{tag}_hp_maxdiff'] = 100 * max(abs(Hp[s][a]['evasion'] - r3[s][a]['evasion']) for s in SEEDS for a in ('original', 'counterfactual', 'control', 'control_copy'))
    # local FPR near the added records (mean over seeds) and set sizes
    for arm in ('original', 'counterfactual', 'control', 'control_copy'):
        for st in ('cf_knn5', 'copy_knn5', 'cf_tau', 'copy_tau'):
            v = [Hp[s][arm]['local_fpr'][st]['fpr'] for s in SEEDS if Hp[s][arm]['local_fpr'][st]['fpr'] is not None]
            V[f'{tag}_lfpr_{arm}_{st}'] = f"{100 * np.mean(v):.1f}" if v else 'n/a'
    for st in ('cf_knn5', 'copy_knn5', 'cf_tau', 'copy_tau'):
        V[f'{tag}_lfpr_n_{st}'] = rng_str([Hp[s]['near_sets'][st] for s in SEEDS], 0)
    # non-controllable features already within the support radius of a benign training record
    ev, nev = [], []
    for s in SEEDS:
        R_ = Hp[s]['records']
        for e, w in zip(R_['evaded_original'], R_['noncontrollable_within_tau']):
            (ev if e else nev).append(w)
    V[f'{tag}_prox_evaded'] = pct(np.mean(ev)) if ev else 'n/a'
    V[f'{tag}_prox_notevaded'] = pct(np.mean(nev)) if nev else 'n/a'
    # evasion without feature-space twins
    if TWIN.get(ds):
        for arm in ('original', 'counterfactual', 'control_copy'):
            v = [np.mean([e for t, e in zip(Hp[s]['records']['test_idx'], Hp[s]['records'][f'evaded_{arm}']) if t not in TWIN[ds]]) for s in SEEDS]
            V[f'{tag}_hard_notwin_{arm}_ev'] = f"{100 * np.mean(v):.0f}"
        V[f'{tag}_hard_notwin_nquery'] = rng_str([sum(t not in TWIN[ds] for t in Hp[s]['records']['test_idx']) for s in SEEDS], 0)

_md = [V[k] for k in ('TON_hp_maxdiff', 'UNSW_hp_maxdiff') if k in V]
if len(_md) == 2:
    V['hp_note'] = ('' if max(_md) < 1e-7 else
        f" These tests come from a second run of the hardening experiment with the same seeds, which stores the per-record outcomes; it reproduces the evasion rates above for the original and counterfactual models exactly, and those of the two controls to within {max(_md):.1f} points.")
    for k in ('TON_hp_maxdiff', 'UNSW_hp_maxdiff'):
        V[k] = f"{V[k]:.1f}"

Dci = loadF('UNSW_NB15', 'decomp_ci', 42)
if Dci:
    from sklearn.metrics import f1_score as _f1
    rng_ = np.random.default_rng(42)
    eff, acc = {}, {}
    for pair in ('dups_kept', 'dups_removed'):
        y_ = np.array(Dci[pair]['y']); a_ = np.array(Dci[pair]['pred']['with_id']); b_ = np.array(Dci[pair]['pred']['without_id'])
        acc[pair] = X3.paired_ci((a_ == y_).astype(float), (b_ == y_).astype(float))
        bs = []
        for _ in range(2000):
            i = rng_.integers(len(y_), size=len(y_))
            bs.append(_f1(y_[i], a_[i], average='macro') - _f1(y_[i], b_[i], average='macro'))
        eff[pair] = np.array(bs)
        V[f"decf_{'kept' if pair == 'dups_kept' else 'removed'}_acc_ci"] = f"[{acc[pair]['lo']:.3f}, {acc[pair]['hi']:.3f}]"
    full = {p: _f1(np.array(Dci[p]['y']), np.array(Dci[p]['pred']['with_id']), average='macro') -
               _f1(np.array(Dci[p]['y']), np.array(Dci[p]['pred']['without_id']), average='macro') for p in eff}
    d_ = eff['dups_kept'] - eff['dups_removed']
    V['decf_interaction_ci'] = ci(dict(mean=full['dups_kept'] - full['dups_removed'], lo=np.percentile(d_, 2.5), hi=np.percentile(d_, 97.5)), 3)
    # common test population: records (by raw id) in both test sets
    common = set(Dci['dups_kept']['test_id']) & set(Dci['dups_removed']['test_id'])
    V['decf_common_n'] = f'{len(common):,}'
    for pair, t_ in (('dups_kept', 'kept'), ('dups_removed', 'removed')):
        msk = np.array([t in common for t in Dci[pair]['test_id']])
        y_ = np.array(Dci[pair]['y'])[msk]; a_ = np.array(Dci[pair]['pred']['with_id'])[msk]; b_ = np.array(Dci[pair]['pred']['without_id'])[msk]
        bs = []
        for _ in range(2000):
            i = rng_.integers(len(y_), size=len(y_))
            bs.append(_f1(y_[i], a_[i], average='macro') - _f1(y_[i], b_[i], average='macro'))
        V[f'decf_common_{t_}_effect'] = ci(dict(mean=_f1(y_, a_, average='macro') - _f1(y_, b_, average='macro'),
                                                lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)), 3)
        V[f'decf_common_{t_}_acc'] = ci(X3.paired_ci((a_ == y_).astype(float), (b_ == y_).astype(float)), 3)

Cm = loadF('TON_IoT', 'cf_monotone', 42)
if Cm:
    for m in MODELS:
        V[f'TON_{m}_cfmono_free'] = ci(Cm[m]['summary']['free']['success'], pct=True)
        V[f'TON_{m}_cfmono_mono'] = ci(Cm[m]['summary']['monotone']['success'], pct=True)
        V[f'TON_{m}_cfmono_diff'] = ci(Cm[m]['summary']['paired_monotone_minus_free'], pct=True)

# ── combined tables over datasets ────────────────────────────────────────────
PRETTY = {'TON': 'TON-IoT', 'UNSW': 'UNSW-NB15'}
rows = ['| Dataset | Model | Macro-F1 (seed 42) | Range over seeds | Benign FPR (%) | Size | ms per 1,000 records |',
        '|---|---|---|---|---|---|---|']
for tag in PRETTY:
    if f'{tag}_rf_f1' not in V:
        continue
    rows.append(f"| {PRETTY[tag]} | RF | {V[f'{tag}_rf_f1']} | {V[f'{tag}_rf_f1_seeds']} | {V[f'{tag}_rf_fpr']} | "
                f"{V[f'{tag}_rf_mb']} MB ({V[f'{tag}_rf_nodes']} tree nodes) | {V[f'{tag}_rf_ms1000']} |")
    rows.append(f"| {PRETTY[tag]} | CNN | {V[f'{tag}_cnn_f1']} | {V[f'{tag}_cnn_f1_seeds']} | {V[f'{tag}_cnn_fpr']} | "
                f"{V[f'{tag}_cnn_mb']} MB ({V[f'{tag}_cnn_params']} parameters) | {V[f'{tag}_cnn_ms1000']} |")
tables['perf'] = '\n'.join(rows)
tables['perf_rf'] = '\n'.join([rows[0].replace('| Model ', ''), '|---|---|---|---|---|---|'] +
                               [r.replace(' | RF |', ' |', 1) for r in rows[2:] if '| CNN |' not in r])
# ── ESWA revision: transfer of the hardening to two other searches (run_xai_transfer.py) ──
RT = PIPE / 'experiments' / 'paper5_xai' / 'results_transfer'
ATT = ('original_search', 'greedy', 'interp', 'union')
ARMS4 = ('original', 'counterfactual', 'control', 'control_copy')
from scipy.stats import binomtest as _bt
from scipy.stats import ttest_1samp as _tt
EQ_MARGIN = 2.0    # equivalence margin, percentage points of exhaustive-attack evasion (internal review 2026-12-05)
for ds, tag in DS.items():
    T = {s: json.loads((RT / ds / f'seed{s}' / 'hardening_transfer.json').read_text())
         for s in SEEDS if (RT / ds / f'seed{s}' / 'hardening_transfer.json').exists()}
    if len(T) < 3:
        continue
    V[f'{tag}_tr_reproduces'] = str(all(T[s]['reproduces_hardening_paired'] for s in SEEDS))
    V['tr_ndonor'] = f"{T[42]['n_donor']}"
    V['tr_lams'] = andjoin(f'{l:g}' for l in T[42]['lams'])
    EV = {}
    for s in SEEDS:
        for a in ARMS4:
            for att in ATT[:3]:
                EV[(att, a, s)] = np.array(T[s][att][a]['evaded'], bool)
            EV[('union', a, s)] = EV[('original_search', a, s)] | EV[('greedy', a, s)] | EV[('interp', a, s)]
    for att in ATT:
        for a in ARMS4:
            ev = [EV[(att, a, s)].mean() for s in SEEDS]
            V[f'{tag}_tr_{att}_{a}_ev'] = f"{100 * np.mean(ev):.0f}"
            V[f'{tag}_tr_{att}_{a}_ev_seeds'] = rng_str(ev, 0, 100)
        for other, lab in (('control_copy', 'copy'), ('original', 'orig'), ('control', 'ctl')):
            per = []
            b_ = c_ = 0
            for s in SEEDS:
                o, cf_ = EV[(att, other, s)], EV[(att, 'counterfactual', s)]
                b1, c1 = int((o & ~cf_).sum()), int((~o & cf_).sum())
                b_, c_ = b_ + b1, c_ + c1
                per.append((b1, c1, _bt(b1, b1 + c1, 0.5).pvalue if b1 + c1 else 1.0))
            # direction: True = counterfactual model evaded less often than the other model
            V[f'{tag}_tr_{att}_{lab}_cf_better'] = str(b_ > c_)
            V[f'{tag}_tr_{att}_{lab}_pooled_p'] = pfull(_bt(b_, b_ + c_, 0.5).pvalue) if b_ + c_ else 'p = 1.000'
            V[f'{tag}_tr_{att}_{lab}_nsig_cf'] = str(sum(p < 0.05 and b1 > c1 for b1, c1, p in per))
            V[f'{tag}_tr_{att}_{lab}_nsig_other'] = str(sum(p < 0.05 and c1 > b1 for b1, c1, p in per))
            V[f'{tag}_tr_{att}_{lab}_diff_3s'] = ci(boot2([EV[(att, other, s)].astype(float) - EV[(att, 'counterfactual', s)].astype(float) for s in SEEDS]), pct=True)
    # how much the two new searches add to the original one
    V[f'{tag}_tr_union_gain'] = f"{100 * np.mean([EV[('union', 'original', s)].mean() - EV[('original_search', 'original', s)].mean() for s in SEEDS]):.0f}"
    V[f'{tag}_tr_union_gain_cf'] = f"{100 * np.mean([EV[('union', 'counterfactual', s)].mean() - EV[('original_search', 'counterfactual', s)].mean() for s in SEEDS]):.0f}"
    V[f'{tag}_tr_cf_below_orig_all'] = str(all(EV[(att, 'counterfactual', s)].mean() < EV[(att, 'original', s)].mean() for att in ATT for s in SEEDS))
rows = ['| Dataset | RF trained on | Search used in Table 5 | Greedy, new donors | Partial moves, new donors | Any of the three |',
        '|---|---|---|---|---|---|']
for tag in PRETTY:
    if f'{tag}_tr_union_original_ev' not in V:
        continue
    for arm, alab in (('original', 'original data'), ('control', '+ interpolated attacks (control)'),
                      ('control_copy', '+ benign-donor copies (control)'), ('counterfactual', '+ counterfactuals')):
        rows.append(f"| {PRETTY[tag]} | {alab} | " + ' | '.join(f"{V[f'{tag}_tr_{att}_{arm}_ev']} ({V[f'{tag}_tr_{att}_{arm}_ev_seeds']})" for att in ATT) + ' |')
tables['transfer'] = '\n'.join(rows)

rows = ['| Dataset | Counterfactuals may change | RF trained on | Evasion (%), mean (range over seeds) | Evasion (%), seed 42 [95% CI] | Macro-F1 | Benign FPR (%) |',
        '|---|---|---|---|---|---|---|']
for tag in PRETTY:
    for variant, lab in (('all', 'any field group'), ('att', 'attacker-controllable groups')):
        if f'{tag}_hard_{variant}_nseeds' not in V:
            continue
        for arm, alab in (('original', 'original data'), ('control', '+ interpolated attacks (control)'),
                          ('control_copy', '+ benign-donor copies (control)'), ('counterfactual', '+ counterfactuals')):
            if f'{tag}_hard_{variant}_{arm}_ev' not in V:
                continue
            rows.append(f"| {PRETTY[tag]} | {lab} | {alab} | {V[f'{tag}_hard_{variant}_{arm}_ev']} ({V[f'{tag}_hard_{variant}_{arm}_ev_seeds']}) | "
                        f"{V.get(f'{tag}_hard_{variant}_{arm}_ev42', '–')} | {V[f'{tag}_hard_{variant}_{arm}_f1']} | {V[f'{tag}_hard_{variant}_{arm}_fpr']} |")
tables['hard'] = '\n'.join(rows)

# ── TNSM rewrite (2026-11-30): explanation-guided hardening (run_xai_guided.py, analyze_guided.py) ──
RG = PIPE / 'experiments' / 'paper5_xai' / 'results_guided'
V.update(g_nq_class=str(2 * int(V['N_CF'])), g_ncand='300', g_nbg='25', g_ndonor='100', g_ndonor_gen='50')   # constants of run_xai_guided.py
V['a2_max_factor'] = '40'   # A2_MAX_FACTOR of run_xai_guided_mech.py
GM = ('original', 'cf_random', 'cf_guided', 'copy', 'copy_guided', 'at_greedy', 'remove_shap', 'remove_all')
GA = ('random', 'greedy', 'interp', 'shap', 'union')
# order controls (run_xai_guided_controls.py): arms, attacks (union5 = any of the five) and paired comparisons
CM_MECH = ('ord_random', 'top_rand', 'cf_kmatch', 'all_groups', 'cf_random_half', 'ord_shap_half', 'a2pm_feas_full',
           'ord_k1', 'rand_k1', 'ord_k2', 'rand_k2',
           # mech2.json (internal review 2026-12-05): filled exactly-k, exhaustive-attack AT, ordered search on the unguided search's records
           'ord_k1f', 'rand_k1f', 'ord_k2f', 'rand_k2f', 'at_exh', 'at_exh_min', 'ord_shap_same', 'ord_random_same')
CM_ALL = ('original', 'a2pm', 'a2pm_feas', 'cf_random', 'at_greedy', 'ord_reverse', 'ord_global', 'ord_occl', 'ord_shap', 'cf_guided') + CM_MECH
CA = ('random', 'greedy', 'interp', 'shap', 'exhaustive', 'union5')
CPAIRS = [(o, b) for o in ('ord_shap', 'ord_occl', 'ord_global', 'ord_reverse', 'cf_guided') for b in ('cf_random', 'at_greedy', 'original', 'a2pm', 'a2pm_feas')] + \
         [('a2pm', 'cf_random'), ('a2pm', 'at_greedy'), ('cf_random', 'a2pm'), ('at_greedy', 'a2pm'), ('a2pm', 'original'), ('a2pm_feas', 'cf_random'), ('a2pm_feas', 'original'), ('a2pm_feas', 'a2pm')] + \
         [('ord_shap', 'ord_random'), ('ord_occl', 'ord_random'), ('ord_global', 'ord_random'), ('ord_random', 'cf_random'), ('ord_random', 'ord_reverse'),
          ('top_rand', 'cf_random'), ('ord_shap', 'top_rand'), ('cf_kmatch', 'cf_random'), ('ord_shap', 'cf_kmatch'), ('top_rand', 'cf_kmatch'),
          ('all_groups', 'cf_random'), ('ord_shap', 'all_groups'), ('ord_shap_half', 'cf_random'), ('ord_shap_half', 'cf_random_half'),
          ('cf_random', 'cf_random_half'), ('ord_shap', 'ord_shap_half'), ('a2pm_feas_full', 'a2pm'), ('a2pm_feas_full', 'cf_random'),
          ('ord_shap', 'a2pm_feas_full'), ('a2pm_feas_full', 'original'), ('cf_random_half', 'original'), ('cf_random', 'a2pm_feas_full'),
          ('ord_k1', 'rand_k1'), ('ord_k2', 'rand_k2'), ('ord_k2', 'ord_k1'), ('rand_k2', 'rand_k1'), ('all_groups', 'ord_k2'),
          ('all_groups', 'rand_k2'), ('ord_shap', 'ord_k1'), ('ord_shap', 'ord_k2'), ('rand_k1', 'cf_random'), ('ord_k1', 'cf_random'),
          ('ord_random', 'cf_kmatch'), ('ord_random', 'all_groups'), ('all_groups', 'ord_reverse'),
          ('ord_random', 'ord_shap'), ('cf_kmatch', 'ord_shap'), ('ord_random', 'at_greedy'),
          ('cf_random_half', 'rand_k1'), ('rand_k2', 'cf_random'), ('ord_shap_half', 'ord_k2'), ('ord_shap', 'rand_k2'), ('cf_random', 'top_rand'), ('ord_shap', 'ord_occl')] + \
         [('ord_occl', 'ord_shap'), ('ord_global', 'ord_shap'), ('ord_occl', 'ord_global'), ('ord_shap', 'ord_reverse'),
          ('ord_occl', 'ord_reverse'), ('ord_global', 'ord_reverse'), ('ord_shap', 'cf_guided'), ('ord_occl', 'cf_guided'),
          ('cf_random', 'at_greedy'), ('cf_random', 'original'), ('at_greedy', 'original')] + \
         [('ord_random_same', 'cf_random'), ('ord_shap_same', 'cf_random'), ('ord_random_same', 'ord_shap_same'), ('ord_shap_same', 'ord_shap'),
          ('ord_random_same', 'ord_random'), ('ord_k1f', 'rand_k1f'), ('ord_k2f', 'rand_k2f'), ('rand_k2f', 'rand_k1f'), ('ord_k2f', 'ord_k1f'),
          ('all_groups', 'rand_k2f'), ('rand_k1f', 'cf_random'), ('rand_k2f', 'cf_random'), ('ord_k1f', 'cf_random'), ('ord_shap', 'rand_k2f'),
          ('ord_k1f', 'ord_k1'), ('rand_k1f', 'rand_k1'), ('ord_k2f', 'ord_k2'), ('rand_k2f', 'rand_k2'),
          ('at_exh', 'at_greedy'), ('at_exh', 'cf_random'), ('at_exh', 'ord_random'), ('at_exh', 'ord_shap'), ('at_exh', 'at_exh_min'),
          ('at_exh_min', 'cf_random'), ('at_exh_min', 'at_greedy'), ('ord_random', 'at_exh'), ('ord_shap', 'at_exh_min'), ('rand_k2f', 'ord_k2f'), ('cf_random', 'rand_k1f')]
CTL = {}
V.update(c_ndonor_exh='400', c_ndonor_exh_b='300', c_nocc='10')   # constants of run_xai_guided_controls.py (N_DONOR + N_DONOR_EXH, N_OCC)
GSUM = json.loads((RG / 'summary.json').read_text()) if (RG / 'summary.json').exists() else {}
GROUP_PRETTY = {'src_port': 'source port', 'src_volume': 'source volume', 'duration': 'duration', 'sttl': 'source TTL'}
# JISA rewrite (2026-12-01): TON-IoT has five seeds (42-46) for the guided, ablation and control runs, UNSW-NB15 three
SEEDS_G = {'TON_IoT': (42, 43, 44, 45, 46), 'UNSW_NB15': (42, 43, 44)}
NUMW = {3: 'three', 4: 'four', 5: 'five'}
for ds, tag in DS.items():
    SG = SEEDS_G[ds]
    V[f'{tag}_nseeds_w'] = NUMW[len(SG)]
    V[f'{tag}_nseeds'] = str(len(SG))
    Gr = {s: json.loads((RG / ds / f'seed{s}' / 'guided.json').read_text()) for s in SG
          if (RG / ds / f'seed{s}' / 'guided.json').exists()}
    if len(Gr) < len(SG):
        continue
    SEEDS = SG   # inside this block only; restored after the loop
    t = f'{tag}_g'
    V[f'{t}_groups'] = andjoin(GROUP_PRETTY.get(g, g) for g in Gr[42]['groups'])
    V[f'{t}_ngroups'] = str(len(Gr[42]['groups']))
    V[f'{t}_removed'] = GROUP_PRETTY.get(Gr[42]['removed_group'], Gr[42]['removed_group'])
    V[f'{t}_removed_same'] = str(len({Gr[s]['removed_group'] for s in SEEDS}) == 1)
    V[f'{t}_nq'] = rng_str([Gr[s]['n_query'] for s in SEEDS], 0)
    V[f'{t}_nq_total'] = f"{sum(Gr[s]['n_query'] for s in SEEDS):,}"
    V[f'{t}_nadd'] = rng_str([Gr[s]['n_added']['cf_random'] for s in SEEDS], 0)
    V[f'{t}_at_short'] = str(sum(Gr[s]['n_added']['cf_random'] - Gr[s]['n_added']['at_greedy'] for s in SEEDS))
    V[f'{t}_cfg_short'] = str(sum(Gr[s]['n_added']['cf_random'] - Gr[s]['n_added']['cf_guided'] for s in SEEDS))
    for m in GM:
        V[f'{t}_{m}_f1'] = f"{np.mean([Gr[s]['clean'][m]['macro_f1'] for s in SEEDS]):.3f}"
        V[f'{t}_{m}_fpr'] = f"{100 * np.mean([Gr[s]['clean'][m]['benign_fpr'] for s in SEEDS]):.1f}"
        for a in GA:
            ev = [Gr[s][a][m]['evasion'] for s in SEEDS]
            V[f'{t}_{m}_{a}'] = f"{100 * np.mean(ev):.1f}"
            V[f'{t}_{m}_{a}_seeds'] = rng_str(ev, 1, 100)
    for m in ('remove_shap', 'remove_all'):
        V[f'{t}_{m}_cost'] = f"{float(V[f'{t}_original_f1']) - float(V[f'{t}_{m}_f1']):.3f}"
        V[f'{t}_{m}_fpr_up'] = f"{float(V[f'{t}_{m}_fpr']) - float(V[f'{t}_original_fpr']):.1f}"
    V[f'{t}_fpr_maxdiff'] = f"{max(abs(np.mean([Gr[s]['clean'][m]['benign_fpr'] for s in SEEDS]) - np.mean([Gr[s]['clean']['original']['benign_fpr'] for s in SEEDS])) for m in GM[:6]) * 100:.1f}"
    V[f'{t}_f1_maxdiff'] = f"{max(abs(float(V[f'{t}_{m}_f1']) - float(V[f'{t}_original_f1'])) for m in GM[:6]):.3f}"
    V[f'{t}_guided_best_all_seeds'] = str(all(Gr[s]['union']['cf_guided']['evasion'] <
                                              min(Gr[s]['union'][m]['evasion'] for m in GM[:6] if m != 'cf_guided') for s in SEEDS))
    for x, y in (('cf_guided', 'cf_random'), ('cf_guided', 'at_greedy'), ('cf_guided', 'copy'), ('copy_guided', 'copy'),
                 ('copy_guided', 'cf_random'), ('cf_random', 'at_greedy'), ('cf_random', 'original'), ('cf_guided', 'original'),
                 ('at_greedy', 'original')):
        lab = f'{t}_{x}_vs_{y}'
        for a in GA:
            b_ = c_ = 0; per = []
            for s in SEEDS:
                ex, ey = np.array(Gr[s][a][x]['evaded'], bool), np.array(Gr[s][a][y]['evaded'], bool)
                b1, c1 = int((ex & ~ey).sum()), int((~ex & ey).sum())   # b1: only x evaded (x worse)
                b_, c_ = b_ + b1, c_ + c1
                per.append((b1, c1, _bt(b1, b1 + c1, 0.5).pvalue if b1 + c1 else 1.0))
            V[f'{lab}_{a}_p'] = pfull(_bt(b_, b_ + c_, 0.5).pvalue) if b_ + c_ else 'p = 1.000'
            V[f'{lab}_{a}_xonly'], V[f'{lab}_{a}_yonly'] = str(b_), str(c_)
            V[f'{lab}_{a}_xbetter'] = str(c_ > b_)
            V[f'{lab}_{a}_nsig_x'] = str(sum(p < 0.05 and c1 > b1 for b1, c1, p in per))
            V[f'{lab}_{a}_nsig_y'] = str(sum(p < 0.05 and b1 > c1 for b1, c1, p in per))
            V[f'{lab}_{a}_diff'] = ci(boot2([np.array(Gr[s][a][y]['evaded'], float) - np.array(Gr[s][a][x]['evaded'], float)
                                             for s in SEEDS]), pct=True)
    for k in ('cf_random', 'cf_guided', 'copy_guided', 'at_greedy', 'shap_train', 'copy'):
        V[f'{t}_min_{k}'] = f"{np.mean([Gr[s]['timing'][k] for s in SEEDS]) / 60:.0f}"
    V[f'{t}_train_auc_R'] = rng_str([Gr[s]['link']['train_tried']['auc_R_success'] for s in SEEDS], 2)
    V[f'{t}_train_succ'] = rng_str([Gr[s]['link']['train_tried']['success'] for s in SEEDS], 0, 100)
    P = GSUM.get(ds, {}).get('predict_evasion', {}).get('pooled', {})
    if P:
        for k in ('auc_R', 'auc_margin', 'auc_dist'):
            V[f'{t}_{k}'] = f"{P[k]['union']:.2f}"
        V[f'{t}_auc_R_seeds'] = rng_str([GSUM[ds]['predict_evasion']['per_seed'][str(s)]['auc_R']['union'] for s in SEEDS], 2)
        V[f'{t}_auc_comb'] = f"{P['auc_R_plus_margin_union']:.2f}"
        for k, lab in (('union_R_minus_margin', 'Rm'), ('union_R_minus_dist', 'Rd')):
            V[f'{t}_{lab}'] = f"{P[k]['mean']:.2f} [{P[k]['lo']:.2f}, {P[k]['hi']:.2f}]"
        V[f'{t}_terc'] = ', '.join(f'{100 * x:.0f}%' for x in P['union_by_R_tercile'])
    Rv = np.concatenate([Gr[s]['records']['R']['original'] for s in SEEDS])
    V[f'{t}_R_median'] = f'{np.median(Rv):.2f}'
    V[f'{t}_R_iqr'] = f'{np.quantile(Rv, 0.25):.2f}–{np.quantile(Rv, 0.75):.2f}'
    # ablation (run_xai_guided_ablation.py), if finished
    Ab = {s: json.loads((RG / ds / f'seed{s}' / 'ablation.json').read_text()) for s in SEEDS
          if (RG / ds / f'seed{s}' / 'ablation.json').exists()}
    if len(Ab) == len(SEEDS):
        V[f'{t}_abl_nq'] = rng_str([Ab[s]['n_query'] for s in SEEDS], 0)
        for m in ('guided_rec', 'guided_grp', 'cf_random', 'cf_guided', 'at_greedy', 'original'):
            for a in GA:
                V[f'{t}_abl_{m}_{a}'] = f"{100 * np.mean([Ab[s][a][m]['evasion'] for s in SEEDS]):.1f}"
                V[f'{t}_abl_{m}_{a}_seeds'] = rng_str([Ab[s][a][m]['evasion'] for s in SEEDS], 1, 100)
        V[f'{t}_abl_nexcl'] = str(sum(Ab[s]['n_query_all'] - Ab[s]['n_query'] for s in SEEDS))
        V[f'{t}_abl_nall'] = str(sum(Ab[s]['n_query_all'] for s in SEEDS))
        for m in ('guided_rec', 'guided_grp'):
            V[f'{t}_abl_{m}_f1'] = f"{np.mean([Ab[s]['clean'][m]['macro_f1'] for s in SEEDS]):.3f}"
            V[f'{t}_abl_{m}_fpr'] = f"{100 * np.mean([Ab[s]['clean'][m]['benign_fpr'] for s in SEEDS]):.1f}"
            # paired tests recomputed from the per-record outcomes (all models attacked on the same detected query records)
            for y in ('cf_random', 'cf_guided', 'at_greedy'):
                for a in GA:
                    b_ = c_ = 0; per = []
                    for s in SEEDS:
                        ex, ey = np.array(Ab[s][a][m]['evaded'], bool), np.array(Ab[s][a][y]['evaded'], bool)
                        b1, c1 = int((ex & ~ey).sum()), int((~ex & ey).sum())   # b1: only m evaded (m worse)
                        b_, c_ = b_ + b1, c_ + c1
                        per.append((b1, c1, _bt(b1, b1 + c1, 0.5).pvalue if b1 + c1 else 1.0))
                    lab = f'{t}_abl_{m}_vs_{y}_{a}'
                    V[f'{lab}_p'] = pfull(_bt(b_, b_ + c_, 0.5).pvalue) if b_ + c_ else 'p = 1.000'
                    V[f'{lab}_xbetter'] = str(c_ > b_)
                    V[f'{lab}_nsig_x'] = str(sum(p < 0.05 and c1 > b1 for b1, c1, p in per))
                    V[f'{lab}_nbetter_x'] = str(sum(Ab[s][a][m]['evasion'] < Ab[s][a][y]['evasion'] for s in SEEDS))
                    V[f'{lab}_diff'] = ci(boot2([np.array(Ab[s][a][y]['evaded'], float) - np.array(Ab[s][a][m]['evaded'], float)
                                                 for s in SEEDS]), pct=True)
        # smallest pooled p of either single part against unguided counterfactuals, over all attacks
        _ps = [V[f'{t}_abl_{m}_vs_cf_random_{a}_p'] for m in ('guided_rec', 'guided_grp') for a in GA]
        V[f'{t}_abl_minp_vs_cf_random'] = min(_ps, key=lambda x: 0.0 if x == 'p < 0.001' else float(x.split('= ')[1]))
    # order controls + exhaustive attack (run_xai_guided_controls.py), if finished
    for fname, c in (('controls.json', f'{tag}_c'), ('controls_2grp.json', f'{tag}_c2'), ('controls_xgb.json', f'{tag}_cx')):
        Cr = {s: json.loads((RG / ds / f'seed{s}' / fname).read_text()) for s in SEEDS
              if (RG / ds / f'seed{s}' / fname).exists()}
        CS = tuple(s for s in SEEDS if s in Cr)
        if not CS or (fname == 'controls.json' and len(CS) < len(SEEDS)):
            continue
        # extra arms from separate scripts with the same query records (a2pm.json: A2PM baseline; mech.json: mechanism
        # ablation, review round 2026-12-02): merged; records that ANY of their models misses are dropped for all arms
        EX = {}
        if fname in ('controls.json', 'controls_xgb.json'):    # mech_xgb.json: mechanism arms for XGBoost (2026-12-04)
            for xf in (('a2pm.json', 'mech.json', 'mech_k.json', 'mech2.json') if fname == 'controls.json' else ('mech_xgb.json',)):
                got = {s: json.loads((RG / ds / f'seed{s}' / xf).read_text()) for s in CS if (RG / ds / f'seed{s}' / xf).exists()}
                if len(got) == len(CS):
                    EX[xf] = got
        A2 = EX.get('a2pm.json', {})
        if EX:
            for s in CS:
                d = Cr[s]
                for xf, X_ in EX.items():
                    assert X_[s]['test_idx'] == d['test_idx'], f'{ds} seed {s}: {xf} query records differ from controls'
                sub = [i for i, m in enumerate(d['detected_mask']) if m]
                keep = [all(X_[s]['detected'][n][i] for X_ in EX.values() for n in X_[s]['detected']) for i in sub]
                for att in CA[:-1]:
                    for n in list(d[att]):
                        ev_ = [e for e, k in zip(d[att][n]['evaded'], keep) if k]
                        d[att][n] = dict(evasion=float(np.mean(ev_)), evaded=ev_)
                    for X_ in EX.values():
                        for n in X_[s]['attacks'][att]:
                            ev_ = [X_[s]['attacks'][att][n][i] for i, k in zip(sub, keep) if k]
                            d[att][n] = dict(evasion=float(np.mean(ev_)), evaded=ev_)
                for n in d['exhaustive']:
                    ev_ = list(np.any([d[att][n]['evaded'] for att in CA[:-1]], 0))
                    d['union5'][n] = dict(evasion=float(np.mean(ev_)), evaded=ev_)
                for X_ in EX.values():
                    for n in X_[s]['clean']:
                        d['clean'][n] = X_[s]['clean'][n]; d['n_added'][n] = X_[s]['n_added'][n]
                    for n, kk in X_[s].get('k', {}).items():
                        d['k'][n] = kk
                d['n_query_all'], d['n_query'] = d['n_query_all'], int(sum(keep))
                if A2:
                    d['a2pm_attack'] = {n: [v[i] for i, k in zip(sub, keep) if k] for n, v in A2[s]['a2pm_attack'].items()}
            V[f'{c}_ex_nexcl'] = str(sum(Cr[s]['n_query_all'] - Cr[s]['n_query'] for s in CS))
        if A2:
            V[f'{tag}_a2_nexcl'] = str(sum(len(keep) - sum(keep) for keep in
                                           [[all(A2[s]['detected'][n][i] for n in A2[s]['detected']) for i, m in enumerate(Cr[s]['detected_mask']) if m] for s in CS]))
            V[f'{tag}_a2_feas_n'] = rng_str([A2[s]['n_added']['a2pm_feas'] for s in CS], 0)
            V[f'{tag}_a2_feas_pct'] = f"{100 * np.mean([A2[s]['n_added']['a2pm_feas'] / A2[s]['n_added']['a2pm'] for s in CS]):.0f}"
            V[f'{tag}_a2_ev_supp_pct'] = f"{100 * sum(c['evaded_in_support'] for s in CS for c in A2[s]['per_class'].values()) / max(1, sum(c['evaded'] for s in CS for c in A2[s]['per_class'].values())):.0f}"
            for n in ('original', 'a2pm', 'a2pm_feas'):
                V[f'{tag}_a2att_{n}'] = f"{100 * np.mean([np.mean(Cr[s]['a2pm_attack'][n]) for s in CS]):.1f}"
            V[f'{tag}_a2_min_gen'] = f"{np.mean([A2[s]['timing']['gen'] for s in CS]) / 60:.1f}"
        MX = EX.get('mech_xgb.json', {})
        if MX:
            V[f'{c}_m_kmatch_maxdiff'] = str(max(len(Cr[s]['k']['ord_shap']) - len(MX[s]['k']['cf_kmatch']) for s in CS))
        M2 = EX.get('mech2.json', {})
        if M2:   # training-record overlap of unguided, SHAP-order and random-order counterfactuals (Jaccard, mean over seeds)
            for k_, lab_ in (('cf_random__ord_shap', 'cf_shap'), ('cf_random__ord_random', 'cf_rand'), ('ord_shap__ord_random', 'shap_rand')):
                V[f'{tag}_m2_jacc_{lab_}'] = f"{np.mean([M2[s]['info']['overlap'][k_]['jaccard'] for s in CS]):.2f}"
            V[f'{tag}_m2_exh_tried'] = rng_str([sum(M2[s]['info']['at_exh_tried'].values()) for s in CS], 0)
            V[f'{tag}_m2_min_at_exh'] = f"{np.mean([M2[s]['timing']['gen_at_exh'] for s in CS]) / 60:.1f}"
        ME = EX.get('mech.json', {})
        if ME:
            V[f'{tag}_m_a2full_n'] = rng_str([ME[s]['n_added']['a2pm_feas_full'] for s in CS], 0)
            V[f'{tag}_m_a2full_pct'] = f"{100 * np.mean([ME[s]['n_added']['a2pm_feas_full'] / sum(ME[s]['budget'].values()) for s in CS]):.0f}"
            V[f'{tag}_m_a2full_tried'] = rng_str([sum(c['tried'] for c in ME[s]['a2pm_full'].values()) for s in CS], 0)
            if 'cf_kmatch' in ME[CS[0]]['k']:
                V[f'{tag}_m_kmatch_equal'] = str(all(sorted(ME[s]['k']['cf_kmatch']) == sorted(Cr[s]['k']['ord_shap']) for s in CS))
                # records by which the k-matched arm's quota fell short of the SHAP order's k distribution (max over seeds)
                V[f'{tag}_m_kmatch_maxdiff'] = str(max(len(Cr[s]['k']['ord_shap']) - len(ME[s]['k']['cf_kmatch']) for s in CS))
        CTL[(ds, fname)] = Cr
        V[f'{c}_nseeds'] = str(len(CS))
        V[f'{c}_nseeds_w'] = NUMW.get(len(CS), str(len(CS)))
        CMs = [m for m in CM_ALL if m in Cr[CS[0]]['clean']]
        V[f'{c}_nq'] = rng_str([Cr[s]['n_query'] for s in CS], 0)
        V[f'{c}_nq_total'] = f"{sum(Cr[s]['n_query'] for s in CS):,}"
        V[f'{c}_nexcl'] = str(sum(Cr[s]['n_query_all'] - Cr[s]['n_query'] for s in CS))
        V[f'{c}_nadd'] = rng_str([Cr[s]['n_added']['cf_random'] for s in CS], 0)
        _NB = lambda s: [m for m in Cr[s]['n_added'] if not m.startswith('a2pm') and not m.endswith('_half')
                         and m[:-1] not in ('ord_k', 'rand_k') and m[:-2] not in ('ord_k', 'rand_k') and not m.endswith('_same')]   # A2PM / half-budget / fixed-k arms: reported separately
        for m in ('ord_k1', 'rand_k1', 'ord_k2', 'rand_k2', 'ord_k1f', 'rand_k1f', 'ord_k2f', 'rand_k2f', 'ord_shap_same', 'ord_random_same'):
            if m in Cr[CS[0]]['n_added']:
                V[f'{c}_{m}_fill'] = f"{100 * np.mean([Cr[s]['n_added'][m] / Cr[s]['n_added']['cf_random'] for s in CS]):.0f}"
        _sh = [Cr[s]['n_added']['cf_random'] - Cr[s]['n_added'][m] for s in CS for m in _NB(s)]
        V[f'{c}_short_max'] = str(max(_sh))
        V[f'{c}_short_maxpct'] = f"{100 * max((Cr[s]['n_added']['cf_random'] - Cr[s]['n_added'][m]) / Cr[s]['n_added']['cf_random'] for s in CS for m in _NB(s)):.1f}"
        V[f'{c}_groups'] = '; '.join(f"seed {s}: {andjoin(GROUP_PRETTY.get(g, g) for g in Cr[s]['groups'])}" for s in CS)
        V[f'{c}_ngroups'] = str(len(Cr[CS[0]]['groups']))
        V[f'{c}_nsubsets'] = str(2 ** len(Cr[CS[0]]['groups']) - 1)
        for s in CS:
            for m in CM_ALL:
                if m in Cr[s]['exhaustive']:
                    V[f'{c}_{m}_exhaustive_s{s}'] = f"{100 * Cr[s]['exhaustive'][m]['evasion']:.1f}"
        if Cr[CS[0]]['dropped']:
            V[f'{c}_dropped'] = '; '.join(f"seed {s}: {GROUP_PRETTY.get(Cr[s]['dropped'], Cr[s]['dropped'])}" for s in CS)
        for m in CMs:
            V[f'{c}_{m}_f1'] = f"{np.mean([Cr[s]['clean'][m]['macro_f1'] for s in CS]):.3f}"
            V[f'{c}_{m}_fpr'] = f"{100 * np.mean([Cr[s]['clean'][m]['benign_fpr'] for s in CS]):.1f}"
            if m in Cr[CS[0]]['k']:
                V[f'{c}_{m}_k'] = f"{np.mean([np.mean(Cr[s]['k'][m]) for s in CS]):.2f}"
                V[f'{c}_{m}_k1'] = f"{100 * np.mean(np.concatenate([np.array(Cr[s]['k'][m]) == 1 for s in CS])):.0f}"
                # share of counterfactuals that change every controllable group (mechanism review, 2026-12-03)
                V[f'{c}_{m}_kall'] = f"{100 * np.mean(np.concatenate([np.array(Cr[s]['k'][m]) == len(Cr[s]['groups']) for s in CS])):.0f}"
            for a in CA:
                ev = [Cr[s][a][m]['evasion'] for s in CS]
                V[f'{c}_{m}_{a}'] = f"{100 * np.mean(ev):.1f}"
                V[f'{c}_{m}_{a}_seeds'] = rng_str(ev, 1, 100)
        V[f'{c}_f1_maxdiff'] = f"{max(abs(float(V[f'{c}_{m}_f1']) - float(V[f'{c}_original_f1'])) for m in CMs):.3f}"
        V[f'{c}_fpr_maxdiff'] = f"{max(abs(float(V[f'{c}_{m}_fpr']) - float(V[f'{c}_original_fpr'])) for m in CMs):.1f}"
        V[f'{c}_repro_ok'] = str(all(all(v.values()) for s in CS for v in Cr[s]['repro'].values()))
        V[f'{c}_repro_n'] = str(sum(len(Cr[s]['repro']) for s in CS))
        ORD = [m for m in ('ord_reverse', 'ord_global', 'ord_occl', 'ord_shap') if m in CMs]
        for a in CA:
            # seeds in which each ordered arm was the lowest of the ordered arms; all ordered arms below both baselines?
            for m in ORD:
                V[f'{c}_{m}_{a}_nbest'] = str(sum(Cr[s][a][m]['evasion'] == min(Cr[s][a][o]['evasion'] for o in ORD) for s in CS))
            V[f'{c}_ord_below_base_{a}'] = str(all(Cr[s][a][o]['evasion'] < min(Cr[s][a]['cf_random']['evasion'], Cr[s][a]['at_greedy']['evasion'])
                                                   for s in CS for o in ORD))
        if 'orders' in Cr[CS[0]]:
            for k in ('occl_vs_shap_top1', 'occl_vs_shap_same', 'global_vs_shap_top1'):
                V[f'{c}_{k}'] = f"{100 * np.mean([Cr[s]['orders'][k] for s in CS]):.0f}"
            go = [tuple(Cr[s]['orders']['global_order']) for s in CS]
            V[f'{c}_global_order'] = ' > '.join(GROUP_PRETTY.get(g, g) for g in max(set(go), key=go.count))
            V[f'{c}_global_order_nsame'] = str(go.count(max(set(go), key=go.count)))
        for k in ('shap_train', 'occl_order', 'cf_random') + tuple(f'gen_{m}' for m in CMs if m != 'original'):
            if k in Cr[CS[0]]['timing']:
                V[f'{c}_min_{k}'] = f"{np.mean([Cr[s]['timing'][k] for s in CS]) / 60:.1f}"
        for x, y in CPAIRS:
            if x not in CMs or y not in CMs:
                continue
            for a in CA:
                b_ = c_ = 0; per = []
                for s in CS:
                    ex, ey = np.array(Cr[s][a][x]['evaded'], bool), np.array(Cr[s][a][y]['evaded'], bool)
                    b1, c1 = int((ex & ~ey).sum()), int((~ex & ey).sum())   # b1: only x evaded (x worse)
                    b_, c_ = b_ + b1, c_ + c1
                    per.append((b1, c1, _bt(b1, b1 + c1, 0.5).pvalue if b1 + c1 else 1.0))
                lab = f'{c}_{x}_vs_{y}_{a}'
                V[f'{lab}_p'] = pfull(_bt(b_, b_ + c_, 0.5).pvalue) if b_ + c_ else 'p = 1.000'
                V[f'{lab}_pval'] = float(_bt(b_, b_ + c_, 0.5).pvalue) if b_ + c_ else 1.0
                V[f'{lab}_xonly'], V[f'{lab}_yonly'] = str(b_), str(c_)
                V[f'{lab}_xbetter'] = str(c_ > b_)
                V[f'{lab}_nsig_x'] = str(sum(p < 0.05 and c1 > b1 for b1, c1, p in per))
                V[f'{lab}_nsig_y'] = str(sum(p < 0.05 and b1 > c1 for b1, c1, p in per))
                V[f'{lab}_nbetter_x'] = str(sum(Cr[s][a][x]['evasion'] < Cr[s][a][y]['evasion'] for s in CS))
                d = boot2([np.array(Cr[s][a][y]['evaded'], float) - np.array(Cr[s][a][x]['evaded'], float) for s in CS])
                V[f'{lab}_diff'] = ci(d, pct=True)
                V[f'{lab}_diff1'] = f"{100 * d['mean']:.1f} [{100 * d['lo']:.1f}, {100 * d['hi']:.1f}]".replace('-0.0', '0.0')   # no '-0.0'
                V[f'{lab}_ci_excl0'] = str(d['lo'] > 0 or d['hi'] < 0)
                # internal review 2026-12-05: equivalence (TOST via the 90% two-level interval, margin EQ_MARGIN points)
                # and a seed-level paired t-test on the per-seed evasion rates
                V[f'{lab}_ci90'] = f"[{100 * d['lo90']:.1f}, {100 * d['hi90']:.1f}]".replace('-0.0', '0.0')
                V[f'{lab}_equiv'] = str(d['lo90'] > -EQ_MARGIN / 100 and d['hi90'] < EQ_MARGIN / 100)
                _dd = [Cr[s][a][y]['evasion'] - Cr[s][a][x]['evasion'] for s in CS]
                _pt = _tt(_dd, 0.0).pvalue if np.std(_dd) > 0 else (0.0 if np.mean(_dd) != 0 else 1.0)
                V[f'{lab}_pseed'] = pfull(_pt)
    SEEDS = (42, 43, 44)
GLAB = {'original': 'none (deployed RF)', 'cf_random': 'unguided counterfactuals', 'cf_guided': '**explanation-guided counterfactuals**',
        'copy': 'benign-copy control', 'copy_guided': 'explanation-guided copies (query-free)', 'at_greedy': 'adversarial training (greedy attack)',
        'remove_shap': 'remove top-attributed group', 'remove_all': 'remove all controllable features'}
rows = ['| Dataset | Defence | Macro-F1 | Benign FPR (%) | Random copy | Greedy | Partial moves | SHAP-guided (adaptive) | Any of the four |',
        '|---|---|---|---|---|---|---|---|---|']
for tag in PRETTY:
    t = f'{tag}_g'
    if f'{t}_original_f1' not in V:
        continue
    for m in GM:
        rows.append(f"| {PRETTY[tag]} | {GLAB[m]} | {V[f'{t}_{m}_f1']} | {V[f'{t}_{m}_fpr']} | " +
                    ' | '.join(V[f'{t}_{m}_{a}'] for a in GA) + ' |')
tables['guided'] = '\n'.join(rows)
rows = ['| Dataset | A vs B | Only A evaded | Only B evaded | p (pooled) | B − A, points [95% CI] | Seeds with A significantly better |',
        '|---|---|---|---|---|---|---|']
PAIRLAB = {('cf_guided', 'cf_random'): 'guided vs unguided counterfactuals', ('cf_guided', 'at_greedy'): 'guided counterfactuals vs adversarial training',
           ('cf_guided', 'copy'): 'guided counterfactuals vs benign-copy control', ('copy_guided', 'copy'): 'guided vs random copies (query-free)',
           ('cf_random', 'at_greedy'): 'unguided counterfactuals vs adversarial training'}
for tag in PRETTY:
    t = f'{tag}_g'
    if f'{t}_original_f1' not in V:
        continue
    for (x, y), lab in PAIRLAB.items():
        k = f'{t}_{x}_vs_{y}_union'
        rows.append(f"| {PRETTY[tag]} | {lab} | {V[k + '_xonly']} | {V[k + '_yonly']} | {V[k + '_p'].replace('p = ', '').replace('p ', '')} | {V[k + '_diff']} | {V[k + '_nsig_x']} of {V[f'{tag}_nseeds']} |")
tables['guided_tests'] = '\n'.join(rows)
# supplement S8: per-attack paired tests and per-seed evasion
ATTLAB = {'random': 'random copy', 'greedy': 'greedy', 'interp': 'partial moves', 'shap': 'SHAP-guided (adaptive)', 'union': 'any of the four'}
rows = ['| Dataset | Attack | Guided vs unguided counterfactuals: B − A [95% CI] | p (pooled) | Guided counterfactuals vs adversarial training: B − A [95% CI] | p (pooled) |',
        '|---|---|---|---|---|---|']
for tag in PRETTY:
    t = f'{tag}_g'
    if f'{t}_original_f1' not in V:
        continue
    for a in GA:
        k1, k2 = f'{t}_cf_guided_vs_cf_random_{a}', f'{t}_cf_guided_vs_at_greedy_{a}'
        rows.append(f"| {PRETTY[tag]} | {ATTLAB[a]} | {V[k1 + '_diff']} | {V[k1 + '_p'].replace('p = ', '').replace('p ', '')} | "
                    f"{V[k2 + '_diff']} | {V[k2 + '_p'].replace('p = ', '').replace('p ', '')} |")
tables['guided_attack_tests'] = '\n'.join(rows)
_SP = [(ds, s) for ds in DS for s in SEEDS_G[ds]]
rows = ['| Defence | ' + ' | '.join(f"{PRETTY[DS[ds]]} seed {s}" if s == SEEDS_G[ds][0] else str(s) for ds, s in _SP) + ' |',
        '|---|' + '---|' * len(_SP)]
_G = {ds: {s: json.loads((RG / ds / f'seed{s}' / 'guided.json').read_text()) for s in SEEDS_G[ds]} for ds in DS
      if all((RG / ds / f'seed{s}' / 'guided.json').exists() for s in SEEDS_G[ds])}
if len(_G) == 2:
    for m in GM:
        rows.append(f"| {GLAB[m]} | " + ' | '.join(f"{100 * _G[ds][s]['union'][m]['evasion']:.1f}" for ds, s in _SP) + ' |')
    rows.append('| query records | ' + ' | '.join(str(_G[ds][s]['n_query']) for ds, s in _SP) + ' |')
    rows.append('| added records per augmentation | ' + ' | '.join(str(_G[ds][s]['n_added']['cf_random']) for ds, s in _SP) + ' |')
    tables['guided_seeds'] = '\n'.join(rows)
    _b = {ds: {c: [_G[ds][s]['budget'][c] for s in SEEDS_G[ds]] for c in _G[ds][42]['budget']} for ds in DS}
    for ds, tag in DS.items():
        V[f'{tag}_g_budget_classes'] = '; '.join(f"{cls_name(c)} {rng_str(v, 0)}" for c, v in _b[ds].items())
# ablation table (Table S13): which part of the guidance matters
ABLAB = {'original': 'none (deployed RF)', 'cf_random': 'unguided counterfactuals', 'at_greedy': 'adversarial training (greedy attack)',
         'guided_rec': 'R ranking only (random groups)', 'guided_grp': 'attribution group order only (random records)',
         'cf_guided': 'full guided method (R ranking + group order)'}
_Ab = {ds: {s: json.loads((RG / ds / f'seed{s}' / 'ablation.json').read_text()) for s in SEEDS_G[ds]} for ds in DS
       if all((RG / ds / f'seed{s}' / 'ablation.json').exists() for s in SEEDS_G[ds])}
if _Ab:
    rows = ['| Dataset | Hardening | Macro-F1 | Random copy | Greedy | Partial moves | SHAP-ordered | Any of the four |',
            '|---|---|---|---|---|---|---|---|']
    for ds, A in _Ab.items():
        SS = SEEDS_G[ds]
        for m, lab in ABLAB.items():
            src = A if m in A[SS[0]]['clean'] else _G[ds]   # same retrained models as the main experiment
            f1 = f"{np.mean([src[s]['clean'][m]['macro_f1'] for s in SS]):.3f}"
            rows.append(f"| {PRETTY[DS[ds]]} | {lab} | {f1} | " + ' | '.join(
                f"{100 * np.mean([A[s][a][m]['evasion'] for s in SS]):.1f} ({rng_str([A[s][a][m]['evasion'] for s in SS], 1, 100)})"
                for a in GA) + ' |')
    tables['guided_ablation'] = '\n'.join(rows)
def test_cols(k, c):
    """common columns of the paired-test tables (internal review 2026-12-05): pooled / Holm / seed-level p, difference,
    equivalence within EQ_MARGIN, seeds lower, seeds significant either way."""
    st = lambda v: v.replace('p = ', '').replace('p ', '')
    return (f"{st(V[k + '_p'])} | {st(V[k + '_pholm'])} | {st(V[k + '_pseed'])} | {V[k + '_diff1']} | "
            f"{'yes' if V[k + '_equiv'] == 'True' else 'no'} | {V[k + '_nbetter_x']} of {V[c + '_nseeds']} | "
            f"{V[k + '_nsig_x']} / {V[k + '_nsig_y']} of {V[c + '_nseeds']}")


# ── JISA: order-control tables ──
CLAB = {'original': 'none (deployed RF)', 'a2pm': 'A2PM adversarial training (as published)',
        'a2pm_feas': 'A2PM, feasible evasions only', 'cf_random': 'unguided counterfactuals', 'at_greedy': 'adversarial training (greedy attack)',
        'ord_reverse': 'reverse SHAP order (control)', 'ord_global': 'global importance order', 'ord_occl': 'occlusion order (queries only)',
        'ord_shap': 'SHAP order', 'ord_random': 'random fixed order per record', 'cf_guided': 'SHAP order + R ranking'}
CALAB = {'random': 'Random copy', 'greedy': 'Greedy', 'interp': 'Partial moves', 'shap': 'SHAP-ordered', 'exhaustive': 'Exhaustive', 'union5': 'Any of the five'}
rows = ['| Dataset | Hardening | Groups changed (mean) | Macro-F1 | Benign FPR (%) | ' + ' | '.join(CALAB[a] for a in CA) + ' |',
        '|---|---|---|---|---|' + '---|' * len(CA)]
for (ds, fname), Cr in CTL.items():
    if fname != 'controls.json':
        continue
    c = f'{DS[ds]}_c'
    for m in CLAB:
        if f'{c}_{m}_f1' not in V:
            continue
        rows.append(f"| {PRETTY[DS[ds]]} | {CLAB[m]} | {V.get(f'{c}_{m}_k', '–')} | {V[f'{c}_{m}_f1']} | {V[f'{c}_{m}_fpr']} | " +
                    ' | '.join(V[f'{c}_{m}_{a}'] for a in CA) + ' |')
if len(rows) > 2:
    tables['controls'] = '\n'.join(rows)
CPLAB = [('ord_shap', 'a2pm'), ('ord_occl', 'a2pm'), ('cf_random', 'a2pm'),
         ('ord_shap', 'cf_random'), ('ord_shap', 'at_greedy'), ('ord_occl', 'cf_random'), ('ord_occl', 'at_greedy'),
         ('ord_global', 'cf_random'), ('ord_reverse', 'cf_random'), ('ord_occl', 'ord_shap'), ('ord_global', 'ord_shap'),
         ('ord_shap', 'ord_reverse'), ('ord_shap', 'cf_guided'), ('cf_random', 'at_greedy'),
         ('ord_random', 'cf_random'), ('ord_random', 'at_greedy'), ('ord_random', 'ord_shap')]
for att, key in (('exhaustive', 'controls_tests'), ('union5', 'controls_tests_union5')):
    rows = ['| Dataset | A vs B | p (pooled) | p (Holm) | p (seeds) | A lower by, points [95% CI] | Equivalent (±2) | Seeds with A lower | Seeds significant, A / B better |',
            '|---|---|---|---|---|---|---|---|---|']
    for (ds, fname), Cr in CTL.items():
        if fname != 'controls.json':
            continue
        c = f'{DS[ds]}_c'
        fam = [(x, y) for x, y in CPLAB if f'{c}_{x}_vs_{y}_{att}_p' in V]
        # Holm step-down adjustment within the family of comparisons in this table and dataset
        ps = [V[f'{c}_{x}_vs_{y}_{att}_pval'] for x, y in fam]
        order = np.argsort(ps); adj = [0.0] * len(ps); run_max = 0.0
        for r, i in enumerate(order):
            run_max = max(run_max, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run_max
        for (x, y), pa in zip(fam, adj):
            k = f'{c}_{x}_vs_{y}_{att}'
            V[k + '_pholm'] = pfull(pa)
            rows.append(f"| {PRETTY[DS[ds]]} | {CLAB[x]} vs {CLAB[y]} | " + test_cols(k, c) + ' |')
    if len(rows) > 2:
        tables[key] = '\n'.join(rows)
# mechanism ablation (mech.json, review round 2026-12-02) and XGBoost order controls (controls_xgb.json)
MLAB = dict(CLAB, ord_random='random fixed order per record', top_rand='SHAP top group + random others',
            cf_kmatch='random groups, k matched to SHAP order', all_groups='all controllable groups',
            cf_random_half='unguided counterfactuals, half budget', ord_shap_half='SHAP order, half budget',
            a2pm_feas_full='A2PM, feasible evasions, full budget', ord_k1='exactly 1 group: SHAP top group (unfilled)',
            rand_k1='exactly 1 group: random (unfilled)', ord_k2='exactly 2 groups: SHAP top two (unfilled)', rand_k2='exactly 2 groups: random (unfilled)',
            ord_k1f='exactly 1 group: SHAP top group', rand_k1f='exactly 1 group: random', ord_k2f='exactly 2 groups: SHAP top two',
            rand_k2f='exactly 2 groups: random', at_exh='adversarial training, exhaustive attack', at_exh_min='adversarial training, exhaustive attack, smallest subset',
            ord_shap_same='SHAP order, unguided records', ord_random_same='random order, unguided records')
MROWS = ('original', 'cf_random', 'cf_random_half', 'at_greedy', 'at_exh', 'at_exh_min', 'ord_shap', 'ord_shap_half', 'ord_shap_same', 'ord_occl', 'ord_global',
         'ord_random', 'ord_random_same', 'ord_reverse', 'top_rand', 'cf_kmatch', 'ord_k1f', 'rand_k1f', 'ord_k2f', 'rand_k2f', 'all_groups',
         'a2pm', 'a2pm_feas', 'a2pm_feas_full')
MPL = [('ord_random', 'ord_shap'), ('ord_occl', 'ord_random'), ('ord_random', 'cf_random'), ('ord_random', 'ord_reverse'),
       ('top_rand', 'cf_random'), ('ord_shap', 'top_rand'), ('cf_kmatch', 'cf_random'), ('cf_kmatch', 'ord_shap'),
       ('all_groups', 'cf_random'), ('ord_shap', 'all_groups'), ('all_groups', 'ord_reverse'),('ord_shap_half', 'cf_random'), ('ord_shap_half', 'cf_random_half'),
       ('a2pm_feas_full', 'original'), ('a2pm_feas_full', 'a2pm'), ('cf_random', 'a2pm_feas_full'),
       ('ord_k1f', 'rand_k1f'), ('ord_k2f', 'rand_k2f'), ('rand_k2f', 'rand_k1f'), ('rand_k1f', 'cf_random'), ('rand_k2f', 'cf_random'), ('all_groups', 'rand_k2f'),
       ('ord_random_same', 'cf_random'), ('ord_shap_same', 'cf_random'), ('ord_random_same', 'ord_shap_same'),
       ('at_exh', 'cf_random'), ('at_exh', 'at_greedy'), ('at_exh', 'ord_random'), ('at_exh', 'ord_shap'), ('at_exh', 'at_exh_min'), ('at_exh_min', 'cf_random')]


def holm(ps):
    order = np.argsort(ps); adj = [0.0] * len(ps); run_max = 0.0
    for r, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run_max
    return adj


for (ds, fname), Cr in CTL.items():
    c = f'{DS[ds]}_c'
    if fname == 'controls.json' and f'{c}_ord_shap_half_f1' in V:
        CS_ = sorted(Cr)
        rows = ['| Hardening | Records added (mean) | Groups changed (mean) | One group (%) | All groups (%) | Macro-F1 | Exhaustive (%) | Range over seeds | Any of the five (%) |',
                '|---|---|---|---|---|---|---|---|---|']
        for m in MROWS:
            if f'{c}_{m}_f1' not in V:
                continue
            nadd = 0 if m == 'original' else np.mean([Cr[s]['n_added'][m] for s in CS_])
            rows.append(f"| {MLAB[m]} | {nadd:.0f} | {V.get(f'{c}_{m}_k', '–')} | {V.get(f'{c}_{m}_k1', '–')} | {V.get(f'{c}_{m}_kall', '–')} | {V[f'{c}_{m}_f1']} | "
                        f"{V[f'{c}_{m}_exhaustive']} | {V[f'{c}_{m}_exhaustive_seeds']} | {V[f'{c}_{m}_union5']} |")
        tables[f'controls_mech_{DS[ds]}'] = '\n'.join(rows)
        fam = [(x, y) for x, y in MPL if f'{c}_{x}_vs_{y}_exhaustive_p' in V]
        rows = ['| A vs B | p (pooled) | p (Holm) | p (seeds) | A lower by, points [95% CI] | Equivalent (±2) | Seeds with A lower | Seeds significant, A / B better |',
                '|---|---|---|---|---|---|---|---|']
        for (x, y), pa in zip(fam, holm([V[f'{c}_{x}_vs_{y}_exhaustive_pval'] for x, y in fam])):
            k = f'{c}_{x}_vs_{y}_exhaustive'
            V[k + '_pholm'] = pfull(pa)
            rows.append(f"| {MLAB[x]} vs {MLAB[y]} | " + test_cols(k, c) + ' |')
        if fam:
            tables[f'controls_mech_tests_{DS[ds]}'] = '\n'.join(rows)
    if fname == 'controls_xgb.json':
        cx = f'{DS[ds]}_cx'
        rows = ['| Hardening | Groups changed (mean) | One group (%) | All groups (%) | Macro-F1 | Benign FPR (%) | Exhaustive (%) | Range over seeds | Any of the five (%) |',
                '|---|---|---|---|---|---|---|---|---|']
        for m in ('original', 'cf_random', 'at_greedy', 'ord_shap', 'ord_occl', 'ord_global', 'ord_random', 'ord_reverse',
                  'top_rand', 'cf_kmatch', 'all_groups', 'cf_guided'):
            if f'{cx}_{m}_f1' in V:
                lab = 'none (deployed XGBoost)' if m == 'original' else MLAB[m]
                rows.append(f"| {lab} | {V.get(f'{cx}_{m}_k', '–')} | {V.get(f'{cx}_{m}_k1', '–')} | {V.get(f'{cx}_{m}_kall', '–')} | "
                            f"{V[f'{cx}_{m}_f1']} | {V[f'{cx}_{m}_fpr']} | "
                            f"{V[f'{cx}_{m}_exhaustive']} | {V[f'{cx}_{m}_exhaustive_seeds']} | {V[f'{cx}_{m}_union5']} |")
        tables[f'controls_xgb_{DS[ds]}'] = '\n'.join(rows)
        # paired tests for XGBoost (Holm within the table), 2026-12-04
        XPL = [('ord_shap', 'cf_random'), ('ord_occl', 'ord_shap'), ('ord_shap', 'ord_reverse'), ('ord_shap', 'ord_random'),
               ('ord_random', 'cf_random'), ('ord_shap', 'cf_kmatch'), ('cf_kmatch', 'cf_random'), ('ord_shap', 'top_rand'),
               ('top_rand', 'cf_random'), ('ord_shap', 'all_groups'), ('all_groups', 'cf_random')]
        fam = [(x, y) for x, y in XPL if f'{cx}_{x}_vs_{y}_exhaustive_p' in V]
        rows = ['| A vs B | p (pooled) | p (Holm) | p (seeds) | A lower by, points [95% CI] | Equivalent (±2) | Seeds with A lower | Seeds significant, A / B better |',
                '|---|---|---|---|---|---|---|---|']
        for (x, y), pa in zip(fam, holm([V[f'{cx}_{x}_vs_{y}_exhaustive_pval'] for x, y in fam])):
            k = f'{cx}_{x}_vs_{y}_exhaustive'
            V[k + '_pholm'] = pfull(pa)
            rows.append(f"| {MLAB[x]} vs {MLAB[y]} | " + test_cols(k, cx) + ' |')
        if fam:
            tables[f'controls_xgb_tests_{DS[ds]}'] = '\n'.join(rows)
# other defences of the main experiment (guided.json; any of the four searches)
OLAB = {'original': 'none (deployed RF)', 'cf_random': 'unguided counterfactuals (reference)', 'copy': 'benign-copy control',
        'copy_guided': 'SHAP-ordered copies (query-free)', 'remove_shap': 'remove top-attributed group', 'remove_all': 'remove all controllable features'}
rows = ['| Dataset | Defence | Macro-F1 | Benign FPR (%) | Evasion, any of the four searches (%) (range over seeds) |', '|---|---|---|---|---|']
for tag in PRETTY:
    t = f'{tag}_g'
    if f'{t}_original_f1' not in V:
        continue
    for m, lab in OLAB.items():
        rows.append(f"| {PRETTY[tag]} | {lab} | {V[f'{t}_{m}_f1']} | {V[f'{t}_{m}_fpr']} | {V[f'{t}_{m}_union']} ({V[f'{t}_{m}_union_seeds']}) |")
tables['other_defences'] = '\n'.join(rows)
# per-seed exhaustive evasion (supplement)
for (ds, fname), Cr in CTL.items():
    CS = sorted(Cr)
    tg = {'controls.json': 'controls_seeds', 'controls_2grp.json': 'controls_2grp', 'controls_xgb.json': 'controls_xgb_seeds'}[fname]   # fix 2026-12-05: XGBoost per-seed table overwrote the two-group table (S15)
    rows = [f'| Hardening | ' + ' | '.join(f'seed {s}' for s in CS) + ' |', '|---|' + '---|' * len(CS)]
    if fname != 'controls.json':
        rows.append('| controllable groups kept | ' + ' | '.join(andjoin(GROUP_PRETTY.get(g, g) for g in Cr[s]['groups']) for s in CS) + ' |')
    for m in MLAB:   # includes the mechanism arms (2026-12-03)
        if m in Cr[CS[0]]['clean']:
            rows.append(f'| {MLAB[m]} | ' + ' | '.join(f"{100 * Cr[s]['exhaustive'][m]['evasion']:.1f}" for s in CS) + ' |')
    rows.append('| query records | ' + ' | '.join(str(Cr[s]['n_query']) for s in CS) + ' |')
    tables[f'{tg}_{DS[ds]}'] = '\n'.join(rows)

# SHAP background check (run_xai_guided_mech --bgcheck, TON-IoT seed 42): the per-record group order from the background
# used in the paper against two other random backgrounds of the same size (25) and one of 200 records
_bf = RG / 'TON_IoT' / 'seed42' / 'bgcheck.json'
if _bf.exists():
    _B = json.loads(_bf.read_text())
    V['TON_bg_n'] = f"{_B['n']:,}"
    _alt = [_B['agree'][k] for k in ('alt1_25', 'alt2_25')]
    V['TON_bg_top1_alt'] = rng_str([100 * a['top1'] for a in _alt], 1)
    V['TON_bg_same_alt'] = rng_str([100 * a['same'] for a in _alt], 0)
    V['TON_bg_top1_200'] = f"{100 * _B['agree']['bg_200']['top1']:.1f}"
    V['TON_bg_same_200'] = f"{100 * _B['agree']['bg_200']['same']:.0f}"
# size vs evasion across the full-budget arms whose counterfactuals copy whole groups (internal review 2026-12-05)
from scipy.stats import spearmanr as _sp
V['eq_margin'] = f'{EQ_MARGIN:.0f}'
for _c, _arms in (('TON_c', ('cf_random', 'ord_shap', 'ord_occl', 'ord_global', 'ord_random', 'ord_reverse', 'top_rand', 'cf_kmatch', 'all_groups', 'cf_guided',
                             'at_exh', 'at_exh_min')),
                  ('TON_cx', ('cf_random', 'ord_shap', 'ord_occl', 'ord_global', 'ord_random', 'ord_reverse', 'top_rand', 'cf_kmatch', 'all_groups', 'cf_guided'))):
    _a = [m for m in _arms if f'{_c}_{m}_k' in V and f'{_c}_{m}_exhaustive' in V]
    if len(_a) >= 5:
        _r = _sp([float(V[f'{_c}_{m}_k']) for m in _a], [float(V[f'{_c}_{m}_exhaustive']) for m in _a])
        V[f'{_c}_size_rho'] = f'{_r.correlation:.2f}'.replace('-', '−')
        V[f'{_c}_size_rho_p'] = pfull(_r.pvalue)
        V[f'{_c}_size_narms'] = str(len(_a))
V['tables'] = tables
# phrasing of all-zero counts (final review)
_neg = [V.get(k) for k in ('TON_rf_ls_disc_neg', 'TON_cnn_ls_disc_neg', 'UNSW_rf_ls_disc_neg', 'UNSW_cnn_ls_disc_neg')]
V['ls_disc_neg_phrase'] = ('significantly negative in none of the four for the discretised mode' if all(str(x) == '0' for x in _neg)
                           else 'significantly negative for the discretised mode: ' + ', '.join(map(str, _neg[:3])) + ' and ' + str(_neg[3]))
_neg = [V.get(k) for k in ('TON_rf_pos_neg', 'TON_cnn_pos_neg', 'UNSW_rf_pos_neg', 'UNSW_cnn_pos_neg')]
V['pos_neg_phrase'] = ('and significantly negative in none' if all(str(x) == '0' for x in _neg)
                       else 'and significantly negative in ' + ', '.join(map(str, _neg[:3])) + ' and ' + str(_neg[3]))
(HERE / 'values.json').write_text(json.dumps(V, indent=1, ensure_ascii=False), encoding='utf-8')
print(f'{len(V) - 1} values, {len(tables)} tables → values.json')
