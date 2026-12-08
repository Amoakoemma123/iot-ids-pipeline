"""Check Paper 2 v4 (after review round 2): documents, methods text against run_adv_v3.py, and (once results exist) every quantitative claim.
Exit code = number of failures; checks needing results not yet produced are PEND.
Order: compute_values.py -> make_figures.py -> build.py [--anon] -> verify.py"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

from docx import Document

HERE = Path(__file__).resolve().parent
PIPE = HERE.parents[1]
RES = PIPE / 'experiments' / 'paper2_adv_v2' / 'results_v3'
CODE = (PIPE / 'experiments' / 'paper2_adv_v2' / 'run_adv_v3.py').read_text(encoding='utf-8')
R2CODE = (PIPE / 'experiments' / 'paper2_adv_v2' / 'run_adv_r2.py').read_text(encoding='utf-8')
import os  # noqa: E402
V = json.loads((HERE / os.environ.get('P2_VALUES', 'values.json')).read_text(encoding='utf-8'))   # P2_VALUES=values_merge.json for a preview
src = (HERE / 'Manuscript.md').read_text(encoding='utf-8')
src += '\n' + (HERE / 'Supplement.md').read_text(encoding='utf-8')   # final review round 2: method details moved to S18
filled = HERE / 'Manuscript_filled.md'
text = filled.read_text(encoding='utf-8') if filled.exists() else src
DSS = ('TON_IoT', 'UNSW_NB15')
BASE = ('cnn_none', 'mlp_none', 'rf_none', 'gb_none')
DEF = ('cnn_clean_loop', 'cnn_at_all', 'cnn_ccat', 'cnn_at_threat', 'cnn_trades', 'mlp_at_threat', 'rf_augment', 'gb_augment',
       'rf_augment2', 'gb_augment2', 'rf_augment_nodelay', 'gb_augment_nodelay')
FIVE = {'cnn_at_threat', 'rf_augment', 'gb_augment', 'cnn_clean_loop', 'cnn_at_all', 'cnn_ccat', 'cnn_trades'}
fails, pending = [], []


def check(ok, msg):
    print(('  ok   ' if ok else '  FAIL ') + msg)
    if not ok:
        fails.append(msg)


def pend(msg):
    print('  PEND ' + msg)
    pending.append(msg)


def const(name):
    for node in ast.parse(CODE).body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return ast.literal_eval(node.value)
                if isinstance(t, ast.Tuple) and name in [e.id for e in t.elts]:
                    return ast.literal_eval(node.value)[[e.id for e in t.elts].index(name)]
    raise KeyError(name)


def done(models):
    return all((RES / ds / m / f'seed{s}.json').exists() for ds in DSS for m in models for s in (range(5) if m.endswith('_none') or m in FIVE else range(3)))


BASE_DONE, DEF_DONE = done(BASE), done(DEF)
NOTTL_DONE = all((RES / 'UNSW_NB15' / f'{m}_nottl' / f'seed{s}.json').exists() for m in ('cnn_none', 'rf_none', 'gb_none') for s in range(3))
SPLITS_DONE = all((RES / ds / f'{m}_split{k}' / 'seed0.json').exists() for ds in DSS for m in BASE for k in (1, 2))
ALL_DONE = BASE_DONE and DEF_DONE and NOTTL_DONE and SPLITS_DONE

print('Documents')
for name in ('Manuscript_v2.docx', 'Manuscript_v2_anon.docx'):
    p = HERE / name
    if not p.exists():
        pend(f'{name} not built yet'); continue
    d = Document(p)
    body = '\n'.join(x.text for x in d.paragraphs) + '\n'.join(c.text for t in d.tables for r in t.rows for c in r.cells)
    if ALL_DONE:
        check('⟦' not in body and '{{' not in body, f'{name}: no unfilled placeholders')
    else:
        pend(f'{name}: {body.count(chr(10214))} unfilled placeholders until all runs are done')
    if 'anon' in name:
        check(not any(n in body for n in ('Amoako', 'Amadu', 'Quayson', 'Donkor', 'Apraku', 'amoakopuyol'))
              and not d.core_properties.author, f'{name}: anonymous')
todo = re.findall(r'⟦([^⟧]{0,50})', src)
(check(not todo, 'Manuscript.md: no ⟦…⟧ to-do markers') if ALL_DONE else pend(f'{len(todo)} ⟦…⟧ to-do markers in Manuscript.md'))
check('companion stud' not in src, 'no uncitable references to companion studies')
out = subprocess.run([sys.executable, str(HERE / 'check_citations.py')], capture_output=True, text=True).stdout
check('not in references: []' in out and 'but not cited: []' in out, f'every citation has a reference and vice versa {out.strip()[:200]}')
refs = (HERE / 'Manuscript.md').read_text(encoding='utf-8').split('## References')[1]
nodoi = [r[:60] for r in refs.strip().split('\n\n') if r.strip() and 'doi.org' not in r
         and not re.search(r'USENIX|PMLR|NeurIPS|Neural Information Processing|ICLR|arXiv|Proceedings|http', r)]
check(not nodoi, f'every reference has a DOI or a recognised venue/URL ({nodoi[:3]})')
import build  # noqa: E402
(check(3 <= len(build.HIGHLIGHTS) <= 5 and all(len(build.fill(h, V)[0]) <= 85 for h in build.HIGHLIGHTS),
       'highlights: 3–5, each ≤ 85 characters') if build.HIGHLIGHTS else pend('highlights not written yet'))
abstract = text.split('## Abstract')[1].split('**Keywords')[0]
(pend('abstract not written yet') if '⟦' in abstract else
 check(len(abstract.split()) <= build.ABSTRACT_MAX_WORDS, f'abstract ≤ {build.ABSTRACT_MAX_WORDS} words ({len(abstract.split())})'))
for n, f in ((1, 'fig1_asr_budget.png'), (2, 'fig2_defences.png'), (3, 'fig3_tree_defences.png'), (4, 'fig4_ttl_sweep.png')):
    check(f'Figure {n}' in src or f'Figures {n} ' in src or f'and {n} ' in src, f'Figure {n} referenced')
    (check((HERE / 'figures' / f).exists(), f'Figure {n} file exists') if ALL_DONE else pend(f'Figure {n} needs results'))

print('§3–4 methods text against the code')
check(const('BETAS') == (0.1, 0.25, 0.5, 1.0, 2.0) and 'β ∈ {0.1, 0.25, 0.5, 1, 2}' in src, 'budgets β as in the code')
check('np.array([1000.0, 10.0, 1.0])' in CODE and 'np.array([1000.0, 10.0, 1.0, 0.1])' in CODE
      and 'β(b + 1,000) payload bytes, β(p + 10) packets, β(d + 1 s) seconds of delay and β(k + 0.1 s) of ACK delay' in src,
      'budget floors as in the code')
check(const('N_EVAL') == 5000 and const('N_TTL') == 4, 'attack set 5,000 flows, 4 TTL candidates (code)')
check("120 if sp.k == 3 else 48" in CODE and '120 (TON-IoT, CIC-IDS2017) or 48 (UNSW-NB15) random points' in src
      and '128 queries per flow and budget on TON-IoT and CIC-IDS2017 and 320 on UNSW-NB15' in src, 'black-box candidate counts stated as in the code')
check('u + 0.05 * tf.sign(action(' in CODE and 'steps=50' in CODE and '50 steps of 5% of the box' in src, 'white-box action PGD: 50 steps of 0.05')
check(const('EPS_UNC') == (0.01, 0.05, 0.1) and 'ε ∈ {0.01, 0.05, 0.1}, 50 steps' in src, 'basic unconstrained ε grid and steps')
check("for beta in (0.5, 1.0)" in CODE and '(β = 0.5 and 1;' in src, 'transfer budgets')
check(const('BETA_TRAIN') == 0.5 and const('EPS_TRAIN') == 0.05 and 'ε = 0.05, 7 steps of ε/4' in src and '(β = 0.5, 7 sign steps of 0.05 of the box from a uniform random start)' in src,
      'adversarial-training budgets')
check("ROBUST = dict(epochs=30, steps=200, patience=5, bs=256)" in CODE and 'at most 30 epochs of 200 steps' in src
      and 'patience 5' in src and 'clean oversampled batch of 256 records and 128 further records' in src, 'robust training loop as in the code')
check(const('RARE_SHARE') == 0.02 and 'fewer than 2% of the training records' in src, 'CCAT rare threshold 2%')
check('6.0 * tf.reduce_mean' in CODE and '6 × the KL divergence' in src, 'TRADES weight 6')
check(const('AUG_N') == 20000 and 'unit_grid(sp.k, 24, grid_seed, drop)' in CODE and 'up to 20,000 real training attack flows' in src
      and 'box corners and 24 random points' in src, 'tree augmentation as in the code')
check('rng.random(n) >= 0.5' in CODE and 'each flow keeps its TTL with probability 0.5' in src, 'augmentation TTL per flow (fixed 2026-11-02)')
check("n_estimators=100, max_depth=16" in CODE and "max_leaf_nodes=31, learning_rate=0.05" in CODE
      and '100 trees of maximum depth 16' in src and 'at most 31 leaves per tree, learning rate 0.05' in src, 'tree models as in the code')
check("('mlp', 'at_threat', DEF_SEEDS)" in CODE and 'applied to both the CNN and the MLP' in src, 'MLP gets AT-threat only')

print('§4 round-2 methods text against run_adv_r2.py')
check(R2CODE.count('EPS_R2 = (0.005, 0.01, 0.02, 0.05, 0.1)') == 1 and 'ε ∈ {0.005, 0.01, 0.02, 0.05, 0.1}' in src, 'feature-space reference ε grid (r2)')
check('for _ in range(128)' in R2CODE and '128 random corners of the full ball' in src, 'r2: 128 corners of the full ball')
check('MAX_PATTERNS = 3 ** 8' in R2CODE and 'return np.array(list(itertools.product(vals, repeat=m)), float)' in R2CODE
      and 'sign_patterns(len(mut), (-1.0, 0.0, 1.0), seed + 4150)' in R2CODE and 'a fixed sample of 6,561 patterns' in src and '{−ε, 0, +ε}' in src and '{0, +ε}' in src, 'r2: exhaustive mutable patterns, increase-only subset')
check('a = eps * 0.25 * 0.1 ** (s / (steps - 1))' in CODE and 'step decaying from 0.25ε to 0.025ε' in src, 'BPDA PGD step schedule')
check('iters=150, pop=32' in R2CODE and '150 rounds of 32 proposals' in src, 'tree saturation: long adaptive search')
check('(5, 9, 17) if sp.k == 3 else (3, 5, 7)' in R2CODE and '17³ points on TON-IoT and 7⁴ on UNSW-NB15' in src, 'tree saturation grids')
check('min(500, n)' in R2CODE and '500 detected flows per seed' in src, 'tree saturation subsample 500')
check('1460.0' in R2CODE and '1500.0' in R2CODE and '1,460 payload bytes per packet' in src and '1,500 bytes per packet including headers' in src, 'MTU bound as in the code')
check('np.round(A[:, 1])' in R2CODE and 'rounded to an integer' in src, 'integer packets')
check("ops['fpr1'] = Thresh(model, normal, tau_for(model, D, 0.01))" in R2CODE and "val_fpr(undef_model, D)" in R2CODE
      and 'vf = val_fpr(model, D)' in R2CODE and 'mdl = Thresh(model, normal, tau_for(model, D, vf))' in R2CODE
      and "it gives the undefended model's FPR (and, separately, 1%)" in src and 'For the undefended model the threshold gives its own validation FPR' in src, 'matched operating point as in the code (undefended under the threshold rule)')
check("ada=kind in ('cnn', 'mlp')" in R2CODE and 'with the grid search and, for the networks, the adaptive search' in src, 'op attack: adaptive for networks only')
check("mn_(mx(b / mx(p, 1.0), 28.0 + zero), 40.0 + zero)" in CODE and "adds 40 bytes, or the flow's mean packet size if that is smaller (but at least 28 bytes)" in src,
      'UNSW header-byte rule described as in the code (W7)')
P6CODE = (PIPE / 'experiments' / 'paper6_multimodal' / 'run_p6_v2.py').read_text(encoding='utf-8')
check('early_stopping=True, validation_fraction=0.1' in P6CODE and "'gb': ('gb'," in CODE, 'GBDT internal early stopping in code (shared make_tree)')
# early-stopping collapse (keeps 20 iterations past the best; seen in Papers 1 and 6): no P2 GBDT seed may fall far below its group
import glob, statistics as _st
bad = []
for ds in DSS:
    for d in sorted((RES / ds).glob('gb_*')):
        f1 = [json.loads(Path(x).read_text())['macro_f1'] for x in sorted(d.glob('seed*.json'))]
        if len(f1) > 1 and min(f1) < _st.median(f1) - 0.03:
            bad.append((ds, d.name, round(min(f1), 3), round(_st.median(f1), 3)))
check(not bad, f'no GBDT seed collapsed (every seed within 0.03 macro-F1 of its median) {bad}')
check("internal early stopping on 10% of the training data" in src, 'GBDT early stopping stated (minor 7)')

print('§5 results')
P = lambda k: float(V[k].rstrip('%'))                       # noqa: E731  percent value
F = lambda k: float(V[k].replace('−', '-').split()[0])      # noqa: E731  signed value (pp or F1)
pv = lambda k: 0.0 if V[k].startswith('<') else float(V[k])  # noqa: E731  p-value
T, U = 'TON_IoT', 'UNSW_NB15'
# 5.1
check(min(float(V[f'{T}_{m}_f1']) for m in ('rf_none', 'gb_none')) > max(float(V[f'{T}_{m}_f1']) for m in ('cnn_none', 'mlp_none')), 'TON: trees most accurate')
check(V[f'{U}_mlp_none_f1'] == min(V[f'{U}_{m}_f1'] for m in BASE) and V[f'{U}_gb_none_f1'] == max(V[f'{U}_{m}_f1'] for m in BASE), 'UNSW F1 range MLP..GBDT')
check(V[f'{U}_gb_none_fpr'] == min(V[f'{U}_{m}_fpr'] for m in BASE) and V[f'{U}_cnn_none_fpr'] == max(V[f'{U}_{m}_fpr'] for m in BASE), 'UNSW FPR range GBDT..CNN')
check(all(P(f'{T}_{m}_fs_strongest_e0.01') >= 99.95 and P(f'{T}_{m}_bb_corners_e0.01') >= 99.95 for m in BASE), 'TON: corners of the full ball evade every detected flow at 0.01')
check(P(f'{T}_cnn_none_wb_unconstrained_e0.01') < 99, 'TON CNN: white-box eps-PGD below the corner search')
for ds in DSS:
    for m in BASE:
        exp = '≤ 0.005' if not (ds == U and m in ('rf_none', 'gb_none')) else None
        if exp:
            check(V[f'{ds}_{m}_cross_mut'] == exp and V[f'{ds}_{m}_cross_inc'] == (V[f'{U}_cnn_none_cross_inc'] if (ds, m) == (U, 'cnn_none') else exp)
                  and (V[f'{U}_cnn_none_cross_inc'] != '≤ 0.005' and '(increases only: from ε = {{UNSW_NB15_cnn_none_cross_inc}} for the CNN)' in src if (ds, m) == (U, 'cnn_none') else True), f'{ds} {m}: mutable and increase-only eps attack above realistic at 0.005')
check(V[f'{U}_rf_none_cross_mut'] not in ('≤ 0.005',) and V[f'{U}_gb_none_cross_mut'] not in ('≤ 0.005',), 'UNSW trees need a larger ball')
check(V[f'{U}_rf_none_cross_inc'] == '> 0.1', 'UNSW RF increases only: never up to 0.1')
check(float(V['union_plus_gain_max'].split()[0]) < 2.0, 'omitted attacks add < 2 pp to the union (stated as a number)')
check(all(F(f'{ds}_{m}_wbs_minus_bb_b0.5') < 0 for ds, m in ((T, 'cnn_none'), (T, 'mlp_none'), (U, 'cnn_none'))) and F(f'{U}_mlp_none_wbs_minus_bb_b0.5') > 0
      and F(f'{T}_cnn_none_wbs_minus_wb_b0.5') > 0, 'strong PGD below grid except UNSW MLP (as worded), above basic PGD')
check(float(V[f'{T}_sat_gain_max'].split()[0]) < 5 and float(V[f'{U}_dense_gain_max'].split()[0]) > 8, 'saturation: small on TON, UNSW strongest attack a loose lower bound')
check(max(((F(f'{U}_{m}_sat_gain'), m) for m in ('rf_none', 'rf_augment', 'gb_none', 'gb_augment')))[1] == 'gb_augment', 'UNSW: largest saturation gap is the augmented GBDT')
check(float(V['feas_loss_max'].split()[0]) <= 2.5 and float(V['feas_gain_max'].split()[0]) > 0
      and 'lowered no grid ASR by more than {{feas_loss_max}} and raised some, by up to {{feas_gain_max}} ({{feas_gain_max_model}})' in src,
      'feasibility: losses small, the gain stated with its model (review 3, H1)')
for ds in DSS:
    for m in BASE:
        up = P(f'{ds}_{m}_bb_volume_b2.0') > P(f'{ds}_{m}_bb_volume_b0.1')
        check(up if (ds, m) != (U, 'rf_none') else True, f'{ds} {m}: ASR grows with budget')
rf = [P(f'{U}_rf_none_bb_volume_b{b}') for b in (0.1, 0.25, 0.5, 1.0, 2.0)]
check(max(rf) == rf[1] and rf[-1] < rf[1], 'UNSW RF peaks at beta 0.25 (W1 sentence)')
check(P(f'{T}_cnn_none_bb_volume_b0.5') > P(f'{T}_cnn_none_bb_only_bytes_pkts_b0.5') > max(P(f'{T}_cnn_none_bb_only_{a}_b0.5') for a in ('bytes', 'pkts', 'delay')),
      'TON CNN: no single action suffices')
check(all(P(f'{T}_{m}_bb_volume_b0.5_floor0.0') < 10 for m in BASE), 'TON: floors x0 -> under 10%')
check(V[f'{U}_cnn_none_queries_median'] == '65', 'UNSW CNN: 65th query, the first with a TTL candidate (S3)')
check(abs(P(f'{U}_cnn_none_strongest_volume_b0.5_overall') - P(f'{U}_cnn_none_strongest_volume_b0.5')) < 1 and P(f'{U}_min_det') > 95,
      'UNSW: every model detects > 95%, overall ~ ASR (S3 "nearly coincide")')
# 5.2
# f32 rerun (2026-11-30): on TON the CNN and the GBDT are level; the other three net-tree pairs are significant
check(all(F(f'{T}_{n}_vs_{t}_strongest_b0.5') > 0 and pv(f'{T}_{n}_vs_{t}_strongest_b0.5_p') < 0.05
          for n, t in (('mlp_none', 'gb_none'), ('mlp_none', 'rf_none'), ('cnn_none', 'rf_none'))),
      'TON: MLP above both trees, CNN above RF, significant')
check(abs(F(f'{T}_cnn_none_vs_gb_none_strongest_b0.5')) < 3 and pv(f'{T}_cnn_none_vs_gb_none_strongest_b0.5_p') > 0.5,
      'TON: CNN and GBDT about equal ("about equally often")')
check(all(F(f'{U}_{n}_vs_rf_none_strongest_volume_b0.5') > 0 and pv(f'{U}_{n}_vs_rf_none_strongest_volume_b0.5_p') < 0.05
          and F(f'{U}_{n}_vs_gb_none_strongest_volume_b0.5') < -20 and pv(f'{U}_{n}_vs_gb_none_strongest_volume_b0.5_p') < 0.05 for n in ('cnn_none', 'mlp_none')),
      'UNSW volume: both nets above RF, far below GBDT, significant (5.3)')
d = {(n, t): F(f'{U}_{n}_vs_{t}_strongest_volume_b0.5') for n in ('cnn_none', 'mlp_none') for t in ('rf_none', 'gb_none')}
check(all(P(f'{ds}_rf_none_strongest{v}_b0.5') < min(P(f'{ds}_{m}_strongest{v}_b0.5') for m in ('cnn_none', 'mlp_none', 'gb_none')) for ds, v in ((T, ''), (U, '_volume'))),
      'RF the hardest undefended model on both datasets (5.3 opening)')
check(min(float(V[f'{T}_{m}_strongest_b0.5_sdpp']) for m in ('cnn_none', 'gb_none')) > 3 and float(V[f'{T}_rf_none_strongest_b0.5_sdpp']) < 1
      and float(V[f'{U}_rf_none_strongest_volume_b0.5_sdpp']) <= 2 and min(float(V[f'{U}_{m}_strongest_volume_b0.5_sdpp']) for m in ('cnn_none', 'mlp_none', 'gb_none')) > 3,
      'seeds: CNN/GBDT SD several pp, RF one or two (5.3, Table 10)')
for ds in DSS:
    for m in ('mlp_none', 'rf_none', 'gb_none'):
        check(P(f'{ds}_{m}_transfer_action_b0.5') < P(f'{ds}_{m}_bb_both_b0.5'), f'{ds} {m}: transfer below query attack')
    print(f'  info {ds}: nets above trees on {V.get(f"{ds}_splits_nets_above_trees", "?")} further splits (Table S5; no claim in the text)')
# 5.3 (Table S6)
pc = lambda m, c, ds=T: P(f'{ds}_{m}_pc_{c}')  # noqa: E731
check(all(pc(m, c) > 70 for m in BASE for c in ('ransomware', 'scanning')), 'TON: ransomware and scanning evade every model')
four = ('backdoor', 'injection', 'password', 'xss')
check(max(pc('rf_none', c) for c in four) == pc('rf_none', 'password') and min(pc('rf_none', c) for c in four) == pc('rf_none', 'backdoor')
      and pc('rf_none', 'password') < 2, 'TON: RF range backdoor..password, < 2%')
# (f32 rerun: the GBDT per-class claims were dropped with the text that made them)
cls = [k.split('_pc_')[1] for k in V if k.startswith(f'{U}_rf_none_pc_')]
lo = min(pc(m, c, U) for m in ('cnn_none', 'mlp_none', 'rf_none') for c in cls)
# 5.4 defences
print('§5.4 defences')
NETS = ('cnn_clean_loop', 'cnn_at_all', 'cnn_ccat', 'cnn_at_threat', 'cnn_trades')
for ds in DSS:
    check(all(V[f'{ds}_{m}_nseeds'] == '5' for m in NETS + ('rf_augment', 'gb_augment')), f'{ds}: CNN defences and augmented trees have 5 seeds')
    check(all(float(V[f'{ds}_{m}_op_own_test_fpr']) > float(V[f'{ds}_cnn_none_op_own_test_fpr']) for m in NETS), f'{ds}: every CNN defence raises the FPR')
# review round 3: reference = undefended model under the threshold rule at its own FPR; endpoint = missed or evaded
check(all(P(f'{T}_{m}_op_matched_e2e') > P(f'{T}_cnn_none_op_thr_e2e') for m in ('cnn_clean_loop', 'cnn_at_all', 'cnn_ccat', 'cnn_trades')),
      'TON matched: loop, AT-all, CCAT, TRADES missed/evaded more than undefended')
check(all(pv(f'{T}_{m}_prim_p') < 0.05 and F(f'{T}_{m}_prim') > 0 for m in ('cnn_trades', 'cnn_at_all', 'cnn_ccat')),
      'TON: TRADES, AT-all, CCAT significantly worse at matched FPR')
check(all(pv(f'{T}_{m}_prim_p') > 0.05 for m in ('cnn_clean_loop', 'cnn_at_threat', 'mlp_at_threat')),
      'TON: loop, AT-threat, MLP AT-threat not significant vs undefended')
check(P(f'{T}_cnn_trades_op_matched_detected') > 80 and all(P(f'{T}_{m}_op_matched_asr') > P(f'{T}_cnn_none_op_thr_asr') + 20
                                                         for m in ('cnn_trades', 'cnn_at_all', 'cnn_ccat')),
      'TON: e-ball defences detect most flows at matched threshold but are evaded far more')
check(P(f'{T}_cnn_at_threat_op_matched_e2e') < P(f'{T}_cnn_none_op_thr_e2e'), 'TON: AT-threat missed/evaded lower (n.s.)')
check(P(f'{T}_mlp_at_threat_op_matched_e2e') < P(f'{T}_mlp_none_op_thr_e2e'), 'TON: MLP AT-threat lower (n.s.)')
check(all(pv(f'{T}_cnn_at_threat_prim_vs_{o}_p') < 0.05 and F(f'{T}_cnn_at_threat_prim_vs_{o}') < 0 for o in ('cnn_trades', 'cnn_at_all', 'cnn_ccat'))
      and pv(f'{T}_cnn_at_threat_prim_vs_cnn_clean_loop_p') > 0.05,
      'TON: AT-threat significantly better than TRADES, AT-all, CCAT; not the loop')
check(all(F(f'{T}_{m}_none_rule_d_e2e') < 0 for m in ('cnn', 'rf', 'gb')) and F(f'{T}_rf_none_rule_d_e2e') < F(f'{T}_cnn_none_rule_d_e2e')
      and F(f'{T}_gb_none_rule_d_e2e') < F(f'{T}_cnn_none_rule_d_e2e'), 'TON: threshold rule lowers undefended evasion, trees most')
check(all(F(f'{U}_{m}_none_rule_d_e2e_volume') < 0 for m in ('cnn', 'mlp', 'rf')), 'UNSW: rule lowers volume evasion too (lesson 2)')
check((P(f'{T}_cnn_none_op_thr_asr') - P(f'{T}_rf_none_op_thr_asr')) > (P(f'{T}_cnn_none_op_own_asr') - P(f'{T}_rf_none_op_own_asr'))
      and (P(f'{T}_cnn_none_op_thr_asr') - P(f'{T}_gb_none_op_thr_asr')) > (P(f'{T}_cnn_none_op_own_asr') - P(f'{T}_gb_none_op_own_asr'))
      and (P(f'{T}_mlp_none_op_thr_asr') - P(f'{T}_rf_none_op_thr_asr')) > (P(f'{T}_mlp_none_op_own_asr') - P(f'{T}_rf_none_op_own_asr'))
      and (P(f'{T}_mlp_none_op_thr_asr') - P(f'{T}_gb_none_op_thr_asr')) > (P(f'{T}_mlp_none_op_own_asr') - P(f'{T}_gb_none_op_own_asr')),
      'TON: net-tree gap widens under the threshold rule')
check(pv(f'{U}_cnn_at_threat_prim_p') < 0.05 and F(f'{U}_cnn_at_threat_prim') < 0
      and all(pv(f'{U}_{m}_prim_p') > 0.05 for m in ('cnn_trades', 'cnn_clean_loop', 'cnn_at_all', 'cnn_ccat', 'mlp_at_threat')),
      'UNSW matched FPR: only AT-threat significant among network defences')
check(min(P(f'{U}_{m}_op_matched_e2e') for m in ('cnn_at_all', 'cnn_ccat')) > 30 + max(P(f'{U}_{m}_op_matched_e2e') for m in ('cnn_at_threat', 'cnn_trades', 'cnn_at_threat_cs', 'mlp_at_threat'))
      and P(f'{U}_cnn_none_op_thr_e2e') - min(P(f'{U}_{m}_op_matched_e2e') for m in ('cnn_at_all', 'cnn_ccat')) < 15,
      'UNSW with TTL at matched FPR: AT-all, CCAT among the most evaded, close to undefended (5.4, intro 1, S18.4)')
check(int(V[f'{T}_n_primary_sig']) == 8 and 'TRADES, AT-all and CCAT raised the share significantly' in src and '(three of them towards more evasion)' in src
      and all(V[f'{T}_cnn_{d}_prim'].startswith('+') and float(str(V[f'{T}_cnn_{d}_prim_p']).lstrip('<= ')) < 0.05 for d in ('trades', 'at_all', 'ccat')),
      'TON primary family: 8 significant, 3 towards more evasion (as worded)')
check(int(V[f'{U}_n_primary_sig']) == 3, 'UNSW primary family: 3 significant (AT-threat and both augmentations)')
check(P(f'{U}_cnn_none_roc_s1_pauc') > 50 and P(f'{U}_cnn_at_threat_roc_s1_pauc') > 50,
      'UNSW ROC: most attack flows missed or evaded at FPR <= 5%, no significant AT-threat gain')
check(P('bpda_new_max') <= 0.5, 'BPDA action PGD adds at most a fraction of a percent')
check(F(f'{T}_cnn_none_relax_gain') > 5 and abs(F(f'{T}_rf_none_relax_gain')) < 2 and abs(F(f'{U}_rf_none_relax_gain')) < 2
      and all(F(f'{ds}_{m}_relax_gain') <= F('relax_gain_max') + 1e-9 for ds in DSS for m in ('cnn_none', 'mlp_none') if f'{ds}_{m}_relax_gain' in V),
      'relax: networks gain much, RF little')
mx = max((F(f'{ds}_{m}_relax_gain'), m) for ds in DSS for m in BASE if f'{ds}_{m}_relax_gain' in V)
check(mx[1] in ('cnn_none', 'mlp_none'), 'relax: largest gain is a network ("up to ... for the networks")')
check(float(V[f'{T}_cnn_none_relax_width_max']) < 0.005, 'relax: TON realistic width below smallest ball')
if f'{T}_cnn_at_all_e0.1_opd_e2e' in V:
    check(V.get(f'{T}_cnn_at_all_e0.1_n5') == '5', 'sweep: AT-all eps 0.1 on five TON seeds')
else:
    pend('sweep: AT-all eps 0.1 on five TON seeds')
check(P(f'{T}_cnn_clean_loop_strongest_b0.5') < P(f'{T}_cnn_none_strongest_b0.5') and 'halved' not in src.split('clean loop alone')[1][:60],
      'TON: loop lowers ASR at own threshold (no longer "halved")')
check(P(f'{T}_cnn_at_all_wb_unconstrained_e0.05_r2seeds') < 35 and P(f'{T}_cnn_ccat_wb_unconstrained_e0.05_r2seeds') < 35
      and P(f'{T}_cnn_at_all_wb_bpda_e0.05') > 2 * P(f'{T}_cnn_at_all_wb_unconstrained_e0.05_r2seeds')
      and P(f'{T}_cnn_ccat_wb_bpda_e0.05') > 2 * P(f'{T}_cnn_ccat_wb_unconstrained_e0.05_r2seeds'), 'TON: eps-ball defences robust only to the weak PGD (BPDA > 2x)')
check(V[f'{T}_cnn_corners_e0.05_min'] == '100.0%', 'TON: corners evade every detected flow of every CNN')
check(F(f'{T}_cnn_at_all_bpda_dclean') < -0.2 and float(V[f'{T}_cnn_at_all_bpda_fpr']) > 0.1, 'TON: BPDA AT-all lost much clean accuracy')
check(P(f'{U}_cnn_at_all_bb_corners_e0.05') < P(f'{U}_cnn_at_threat_bb_corners_e0.05') and P(f'{U}_cnn_ccat_bb_corners_e0.05') < P(f'{U}_cnn_at_threat_bb_corners_e0.05')
      and max(P(f'{U}_cnn_at_all_bb_corners_e0.05'), P(f'{U}_cnn_ccat_bb_corners_e0.05')) < min(P(f'{U}_{m}_bb_corners_e0.05') for m in ('cnn_none', 'cnn_clean_loop', 'cnn_trades', 'cnn_at_threat', 'cnn_at_all_bpda')),
      'UNSW: eps-ball defences least evaded under corners')
check(max(P(f'{U}_{m}_s0_op_matched_asr') for m in ('cnn_at_threat_b0.25', 'cnn_at_threat', 'cnn_at_threat_b1.0'))
      < min(P(f'{U}_{m}_s0_op_matched_asr') for m in ('cnn_at_all_e0.02', 'cnn_at_all', 'cnn_at_all_e0.1')), 'UNSW sweep: every AT-threat config below every AT-all config')
check(F(f'{T}_cnn_at_all_d_strongest_b0.5') < -5 and F(f'{T}_cnn_at_all_dloop_strongest_b0.5') > F(f'{T}_cnn_at_all_d_strongest_b0.5') / 2,
      'TON: AT-all gain mostly the loop')
check(all(pv(f'{T}_{m}_prim_p') < 0.05 and abs(F(f'{T}_{m}_dclean')) < 0.005 and abs(F(f'{T}_{m}_dfpr')) < 0.005 for m in ('rf_augment', 'gb_augment')),
      'TON: tree augmentation significant, no clean or FPR cost')
check(P(f'{T}_gb_augment_op_matched_asr') < P(f'{T}_gb_none_op_own_asr') / 5, 'TON: GBDT augmentation holds at matched FPR')
check(abs(F(f'{T}_gb_augment2_minus_gb_augment_strongest_b0.5')) < 3 and abs(F(f'{T}_rf_augment2_minus_rf_augment_strongest_b0.5')) < 3, 'TON: second round changes little')
for t in ('rf', 'gb'):
    check(P(f'{T}_{t}_augment_strongest_b0.5') < P(f'{T}_{t}_augment_nobytes_strongest_b0.5') < P(f'{T}_{t}_none_strongest_b0.5')
          and P(f'{T}_{t}_augment_nodelay_strongest_b0.5') > P(f'{T}_{t}_augment_strongest_b0.5'), f'TON {t}: held-out actions between aug and none')
check(P(f'{T}_gb_augment_ad_none_b2.0') < P(f'{T}_gb_none_ad_none_b2.0') and P(f'{T}_rf_augment_ad_none_b2.0') < P(f'{T}_rf_none_ad_none_b2.0'), 'TON: aug holds at beta 2 (adaptive)')
check(float(V[f'{T}_gb_augment_f1']) >= max(float(V[f'{T}_{m}_f1']) for m in BASE) - 0.002, 'TON: augmented GBDT as accurate as best')
for t in ('rf', 'gb'):
    check(P(f'{U}_{t}_augment_bb_both_b0.5') < 10 and P(f'{U}_{t}_augment_bb_both_b0.5') < P(f'{U}_{t}_augment_bb_ttl_only_all'), f'UNSW {t} aug: own candidates cut low, unseen TTLs evade more')
    check(P(f'{U}_gb_augment_strongest_volume_b0.5') > 30, 'UNSW: augmented GBDT still evaded by volume and timing alone (5.5)')
    check(P(f'{U}_{t}_augment_bb_ttl_only_all') > 10 and P(f'{U}_{t}_augment_ad_free_b0.5') > 25, f'UNSW {t} aug: unseen TTLs break it')
    check(P(f'{U}_{t}_augment_strongest_b0.5') < P(f'{U}_{t}_none_strongest_b0.5') - 15 and pv(f'{U}_{t}_augment_prim_p') < 0.05
          and abs(F(f'{U}_{t}_augment_dclean')) < 0.01 and abs(F(f'{U}_{t}_augment_dfpr')) < 0.01, f'UNSW {t} aug: below undefended, significant, no cost')
    check(P(f'{U}_{t}_augment_nodelay_strongest_volume_b0.5') > P(f'{U}_{t}_augment_strongest_volume_b0.5'), f'UNSW {t}: no-delay variant evaded more by volume')
check(P(f'{U}_rf_augment2_strongest_b0.5') < P(f'{U}_rf_augment_strongest_b0.5') and P(f'{U}_gb_augment2_strongest_b0.5') < P(f'{U}_gb_augment_strongest_b0.5'),
      'UNSW: second round lowers both')
for ds in DSS:
    check(float(V[f'{ds}_cnn_ccat_rare_f1']) > float(V[f'{ds}_cnn_at_all_rare_f1'])
          and float(V[f'{ds}_cnn_ccat_rare_f1']) < min(float(V[f'{ds}_cnn_none_rare_f1']), float(V[f'{ds}_cnn_at_threat_rare_f1'])),
          f'{ds}: CCAT rare F1 above AT-all, below undefended and AT-threat')
    check(all(F(f'{ds}_{m}_drare') < 0 and F(f'{ds}_{m}_dfpr') > 0 for m in NETS + ('mlp_at_threat', 'cnn_at_all_bpda')), f'{ds}: every network defence incl. loop lowers rare F1, raises FPR')
check(F(f'{T}_cnn_at_all_bpda_drare') == min(F(f'{T}_{m}_drare') for m in NETS + ('mlp_at_threat', 'cnn_at_all_bpda'))
      and F(f'{T}_cnn_at_all_bpda_dfpr') == max(F(f'{T}_{m}_dfpr') for m in NETS + ('mlp_at_threat', 'cnn_at_all_bpda')), 'TON: extremes are the BPDA AT-all')
check(P(f'{T}_cnn_none_strongest_b0.5') > P(f'{T}_rf_none_strongest_b0.5'), 'abstract: TON CNN vs RF')
# 5.5
print('§5.5 TTL')
check(all(abs(P(f'{U}_{m}_bb_ttl_only_unseen') - P(f'{U}_{m}_bb_ttl_only')) < 5 for m in ('cnn_none', 'mlp_none', 'gb_none'))
      and P(f'{U}_rf_none_bb_ttl_only_unseen') < P(f'{U}_rf_none_bb_ttl_only') - 10, 'UNSW: unseen TTLs about as effective, except RF')
check(all(abs(P(f'{U}_{m}_nottl_strongest{v}_b0.5') - P(f'{U}_{m}_strongest_volume_b0.5_s3')) < 5 for m, v in (('cnn_none', '_volume'), ('gb_none', '')))
      and all(P(f'{U}_{m}_nottl_strongest{v}_b0.5') > P(f'{U}_{m}_strongest_volume_b0.5_s3') + 5 for m, v in (('mlp_none', '_volume'), ('rf_none', ''))),
      'UNSW no-TTL: CNN, GBDT about as before; MLP, RF more evaded (5.6)')

# final review round 2 (referee major 1): AT-threat with a corner-start inner attack
def _civ(k):
    return [float(x.replace('−', '-').replace(' pp', '')) for x in V[k].strip('[]').split(', ')]
check(V.get('atcs_done_TON_IoT') == 'yes' and V.get('atcs_done_UNSW_NB15') == 'yes', 'corner-start AT-threat: five seeds on both datasets')
lo, hi = _civ('TON_IoT_cnn_at_threat_cs_d_cnn_none_e2e_ci')
check(lo < 0 < hi and "also when its inner search started from the box corners, as strong as the trees' augmentation candidates" in src, 'TON corner-start vs undefended CI spans 0; text says it did not change the result')
lo, hi = _civ('TON_IoT_cnn_at_threat_cs_d_cnn_at_threat_e2e_ci')
check(lo < 0 < hi, 'TON corner-start vs random-start AT-threat CI spans 0')
lo, hi = _civ('UNSW_NB15_cnn_at_threat_cs_d_cnn_none_e2e_volume_ci')
check(hi < 0, 'UNSW corner-start AT-threat below undefended (volume, CI < 0)')
lo, hi = _civ('TON_IoT_cnn_at_threat_d_cnn_none_e2e_ci')
check(lo < -15 and hi > 0 and 'not evidence that the gain is zero' in src and 'no detectable gain on TON-IoT' in src, 'TON AT-threat CI wide; null not worded as evidence of absence')
check('the only defence in our study that did so' not in src, 'lesson 3: no implied network/tree comparison under unequal inner searches')
# referee major 3: destination replies
check(V.get('reply_done') == 'yes', 'reply sensitivity: all 16 model/dataset rows')
check(all(not V[f'{ds}_reply_def_range'].startswith('−') for ds in ('TON_IoT', 'UNSW_NB15')) and 'were evaded more' in src, 'replies raised evasion of every defence (text: evaded more)')
check(V['TON_IoT_reply_undef_range'].startswith('−') and 'direction depends on the model' in src, 'undefended: replies change ASR in both directions')
check('These restrictions are conservative' not in src, 'no "conservative" claim for unmodelled replies')
# referee major 2: attack-aware ROC
check(V.get('roc_done') == 'yes', 'ROC: all 13 models on every dataset')
lo, hi = _civ('TON_IoT_cnn_at_threat_roc_s1_dpauc_ci')
if 'mincost_bytes_max' in V:   # Section 5.3 / 6.1: attacker cost in network units (Table S4)
    check(V['mincost_bytes_max'] < 1460 and 'less than one full-size packet' in src, 'cheapest evasion pads less than one full-size packet')
    check(all(float(V[f'{d}_mincost_delay_max']) < 0.5 for d in ('TON_IoT', 'UNSW_NB15')) and 'on TON-IoT and UNSW-NB15 under half a second of delay' in src,
          'cheapest evasion delay < 0.5 s on TON-IoT and UNSW-NB15')
    check('slow' in V.get('CICIDS2017_P2_mincost_delay_argmax', '') and 'went to a slow denial-of-service class' in src,
          'largest CIC delay belongs to a slow DoS class')
check(hi < 0 and 'the gains of AT-threat across FPRs on TON-IoT and CIC-IDS2017 held under only one of two rules' in src, 'TON AT-threat ROC gain (CI < 0) stated as rule-dependent')
lo, hi = _civ('TON_IoT_cnn_at_threat_roc_s2_dpauc_ci')
check(lo < 0 < hi, 'TON AT-threat gain vanishes under the second rule')
check(all(_civ(f'TON_IoT_{m}_roc_{r}_dpauc_ci')[0] > 0 for m in ('cnn_at_all', 'cnn_ccat') for r in ('s1', 's2'))
      and _civ('TON_IoT_cnn_trades_roc_s2_dpauc_ci')[0] > 0 and _civ('TON_IoT_cnn_trades_roc_s1_dpauc_ci')[0] < 0,
      'TON ROC: AT-all, CCAT worse under both rules; TRADES under the second only (as worded)')
lo, hi = _civ('UNSW_NB15_cnn_at_threat_roc_s1_dpauc_ci')
check(lo < 0 < hi and 'helped only at the undefended model' in src, 'UNSW: no significant network gain at FPR <= 5%; text limits the gain to the high-FPR point')

# Section 5.7 ablation (added 2026-12-02): every qualitative claim in the text
_P = lambda k: float(V[k].replace('−', '-').replace('%', '').split()[0])   # noqa: E731  percent or pp value
check('{{table:ablsum}}' in src and 'ablsum' in V.get('tables', {}), 'ablation table present (5.7)')
_fs = _P('TON_IoT_cnn_none_fs_strongest_e0.01') - _P('TON_IoT_cnn_none_realistic_vol_r2seeds')
_fl = _P('TON_IoT_cnn_none_bb_volume_b0.5') - _P('TON_IoT_cnn_none_bb_volume_b0.5_floor0.0')
_dd = max(abs(_P(f'TON_IoT_cnn_{m}_dloop_strongest_b0.5')) for m in ('at_all', 'at_threat', 'ccat', 'trades'))
check(_fs > _dd and _fl > _dd, f'5.7: feature-space ball (+{_fs:.1f}) and budget floor (-{_fl:.1f}) each move TON CNN ASR more than any defence vs clean loop ({_dd:.1f})')
_cr = _P('TON_IoT_cnn_none_relax_union_b0.5') - _P('TON_IoT_cnn_none_realistic_vol_r2seeds')
_rr = _P('TON_IoT_rf_none_relax_union_b0.5') - _P('TON_IoT_rf_none_realistic_vol_r2seeds')
check(_cr > 5 and abs(_rr) < 2, f'5.7: relaxation raises TON CNN ASR ({_cr:+.1f}) but hardly RF ({_rr:+.1f})')
check(abs(_P('TON_IoT_cnn_at_threat_prim')) < abs(_P('TON_IoT_cnn_at_threat_d_strongest_b0.5')), '5.7: AT-threat advantage shrinks at matched FPR')
check(_P('TON_IoT_cnn_clean_loop_strongest_b0.5') < _P('TON_IoT_cnn_none_strongest_b0.5'), '5.7: clean loop lowers TON CNN ASR')
check(_P('TON_IoT_cnn_at_threat_cs_op_matched_e2e') >= _P('TON_IoT_cnn_at_threat_op_matched_e2e') - 2, '5.7: corner start did not help AT-threat at matched FPR')
_nd = _P('TON_IoT_gb_augment_nodelay_strongest_b0.5') - _P('TON_IoT_gb_augment_strongest_b0.5')
_a2 = _P('TON_IoT_gb_augment2_strongest_b0.5') - _P('TON_IoT_gb_augment_strongest_b0.5')
check(_nd > 5 and abs(_a2) < 5 and _nd > abs(_a2), f'5.7: augmentation without delays much worse ({_nd:+.1f}), second round changes little ({_a2:+.1f})')


# UNSW f32 rewrite (2026-12-03): claims added with the new text
check(all(P(f'{ds}_{m}_bb_volume_b0.5_floor0.0') < 10 for ds in (T, U) for m in ('cnn_none', 'mlp_none')), 'intro 3: without the budget minimum network evasion falls to a few per cent on TON and UNSW')
check(all(P(f'{U}_{m}_strongest_b0.5') > 85 for m in ('cnn_none', 'rf_none', 'gb_none')) and P(f'{U}_mlp_none_strongest_b0.5') < 85,
      'intro 4 / 5.6: with the TTL three of four models evaded on about nine in ten detected flows')
check(all(P(f'{U}_{m}_bb_ttl_only') > P(f'{U}_{m}_strongest_volume_b0.5') for m in ('cnn_none', 'mlp_none', 'rf_none')) and P(f'{U}_gb_none_bb_ttl_only') < P(f'{U}_gb_none_strongest_volume_b0.5'),
      '5.6: TTL alone beats volume and timing for every model except the GBDT')
_ud = {m: abs(_P(f'{U}_cnn_{m}_dloop_strongest_volume_b0.5')) for m in ('at_all', 'at_threat', 'ccat', 'trades')}
check(max(_ud, key=_ud.get) == 'at_all' and _P(f'{U}_cnn_none_fs_strongest_e0.01') - _P(f'{U}_cnn_none_realistic_vol_r2seeds') > _ud['at_all']
      and _P(f'{U}_cnn_none_bb_volume_b0.5') - _P(f'{U}_cnn_none_bb_volume_b0.5_floor0.0') > _ud['at_all'], '5.7: same on UNSW; AT-all is the largest defence component ("at most")')
check(all(P(f'{U}_{m}_op_matched_e2e_volume') > P(f'{U}_cnn_at_threat_op_matched_e2e_volume') for m in ('cnn_trades', 'cnn_clean_loop')), '5.4: UNSW TRADES and loop above AT-threat at matched FPR')


# CIC-IDS2017 baseline (2026-12-03, base group finished); skipped until CIC values exist
C = 'CICIDS2017_P2'
if f'{C}_min_det' in V:
    _cs = {m: P(f'{C}_{m}_strongest_b0.5') for m in BASE}
    check(min(_cs, key=_cs.get) == 'gb_none' and max(_cs, key=_cs.get) == 'cnn_none' and max(_cs.values()) - min(_cs.values()) < 10,
          'CIC 5.3: GBDT lowest, CNN highest, all within 10 pp ("about equally often", range gb-cnn)')
    check(F(f'{C}_cnn_none_vs_gb_none_strongest_b0.5') > 0 and pv(f'{C}_cnn_none_vs_gb_none_strongest_b0.5_p') < 0.05
          and all(pv(f'{C}_{n}_vs_rf_none_strongest_b0.5_p') >= 0.05 for n in ('cnn_none', 'mlp_none'))
          and pv(f'{C}_mlp_none_vs_gb_none_strongest_b0.5_p') >= 0.05, 'CIC 5.3: only CNN > GBDT significant; nets vs RF not')
    check(not all(_cs['rf_none'] < _cs[m] for m in ('cnn_none', 'mlp_none', 'gb_none')), 'CIC 5.3: RF not the hardest on CIC')
    _cf = {m: P(f'{C}_{m}_bb_volume_b0.5_floor0.0') for m in BASE}
    check(max(_cf['cnn_none'], _cf['mlp_none']) < min(_cf['rf_none'], _cf['gb_none']) and min(_cf.values()) > max(P(f'{T}_{m}_bb_volume_b0.5_floor0.0') for m in BASE)
          and max(_cf, key=_cf.get) == 'rf_none' and all(_cf[m] < P(f'{C}_{m}_bb_volume_b0.5') for m in BASE),
          'CIC 5.3: floors removed lowers all, less than TON, least for trees (RF most), nets harder')
    check(all(P(f'{C}_{m}_bb_volume_b0.5_floor0.0') < 0.5 * P(f'{C}_{m}_bb_volume_b0.5') for m in ('cnn_none', 'mlp_none')),
          'abstract: most evasion of the networks rested on the budget minimum (also on CIC)')


# exact tree evaluation (2026-12-05, f32 rerun); skipped until EX values exist
if 'EX_TON_IoT_gb_none_exact' in V:
    _x = lambda k: P(f'EX_{k}')   # noqa: E731
    check(abs(_x('TON_IoT_rf_none_exact') - _x('TON_IoT_rf_none_search')) < 1.5, '5.3: RF search close to exact on TON')
    _g = 1 - _x('TON_IoT_gb_none_search') / _x('TON_IoT_gb_none_exact')
    check(0.11 <= _g <= 0.14, f'5.3: about one GBDT exact evasion in eight found only by exact ({_g:.3f})')
    check(_x('TON_IoT_gb_none_exact') > _x('TON_IoT_rf_none_exact') and F('TON_IoT_gb_none_f1') > F('TON_IoT_rf_none_f1'),
          '5.3: GBDT slightly more accurate and more evadable (exact)')
    check(_x('TON_IoT_gb_augment_exact') < _x('TON_IoT_gb_none_exact') and _x('TON_IoT_rf_augment_exact') < _x('TON_IoT_rf_none_exact')
          and _x('TON_IoT_gb_augment_exact') > _x('TON_IoT_gb_augment_search') and float(V['EX_TON_IoT_gb_augment_ratio']) > 1.3,
          '5.5/abstract: exact confirms the reduction; augmented GBDT exact well above search')
    check(P('EX_TON_IoT_unknown_max') < 1, 'S22: almost all flows decided')
    check(all(_x(f'UNSW_NB15_{t}_exact') >= _x(f'UNSW_NB15_{t}_search') for t in ('rf_none', 'gb_none')), '5.3: UNSW exact >= search')
    _bad = [f.name for f in (RES.parent / 'results_exact').rglob('seed*_feat.json') if json.loads(f.read_text())['search_evaded_but_certified']]
    check(not _bad, f'5.3/S22: no search evasion certified safe {_bad}')


# CIC-IDS2017 text, part 1 (edit_cic1.py)
if 'CICIDS2017_P2_cnn_at_threat_prim_p' in V:
    _C = 'CICIDS2017_P2'
    def _p(k):
        return float(str(V[k]).replace('<', '').replace('=', '').strip())
    def _pc(k):
        return float(str(V[k]).rstrip('%'))
    lo, hi = _civ(f'{_C}_cnn_at_threat_d_cnn_none_e2e_ci')
    check(hi < 0 and _p(f'{_C}_cnn_at_threat_prim_p') < 0.05 and 'but there was on CIC-IDS2017' in src
          and 'a gain on CIC-IDS2017 and, on UNSW-NB15, a gain only at a high FPR' in src, 'CIC: AT-threat significant at the matched FPR (as worded)')
    check(float(V[f'{_C}_cnn_none_op_thr_test_fpr']) < 0.03,
          'CIC: matched point at a low FPR (as worded)')
    lo1, hi1 = _civ(f'{_C}_cnn_at_threat_roc_s1_dpauc_ci'); lo2, hi2 = _civ(f'{_C}_cnn_at_threat_roc_s2_dpauc_ci')
    check(hi1 < 0 and lo2 < 0 < hi2, 'CIC: FPR-range gain under rule 1 only (as worded)')
    check(_p(f'{_C}_gb_augment_prim_p') >= 0.05 and _p(f'{_C}_rf_augment_prim_p') < 0.05
          and 'not significantly for boosted trees on CIC-IDS2017' in src, 'CIC: GBDT augmentation not significant, RF significant')
    check(_pc(f'{_C}_gb_augment_op_matched_e2e') > _pc(f'{_C}_gb_none_op_thr_e2e')
          and float(V[f'{_C}_gb_augment_op_own_test_fpr']) >= 1.8 * float(V[f'{_C}_gb_none_op_own_test_fpr'])
          and _pc(f'{_C}_rf_augment_op_matched_e2e') < _pc(f'{_C}_rf_none_op_thr_e2e'), 'CIC: matched-FPR tree results and doubled GBDT FPR (as worded)')
    check(_pc(f'{_C}_gb_augment_roc_s1_pauc') > _pc(f'{_C}_gb_none_roc_s1_pauc'), 'CIC: augmented GBDT evaded more over FPRs')
    for _ds in ('TON_IoT', 'UNSW_NB15'):
        for _s in ('s1', 's2'):
            _r = sorted((_pc(k), k) for k in V if k.startswith(_ds + '_') and k.endswith(f'_roc_{_s}_pauc'))
            check({_r[0][1], _r[1][1]} == {f'{_ds}_rf_augment_roc_{_s}_pauc', f'{_ds}_gb_augment_roc_{_s}_pauc'},
                  f'{_ds} {_s}: augmented trees the two least evaded over FPRs')
    check(all(V[f'{_C}_{m}_cross_{c}'] == '≤ 0.005' for m in BASE for c in ('mut', 'inc') if (m, c) != ('gb_none', 'inc')),
          'CIC: feature-space attack above the realistic one at eps 0.005 except GBDT increases-only')

# CIC-IDS2017 text, part 2 (edit_cic2.py)
if 'CICIDS2017_P2_cnn_trades_prim_p' in V:
    _C = 'CICIDS2017_P2'
    def _p2(k):
        return float(str(V[k]).replace('<', '').replace('=', '').strip())
    def _pc2(k):
        return float(str(V[k]).rstrip('%'))
    check(_p2(f'{_C}_cnn_trades_prim_p') < 0.05 and V[f'{_C}_cnn_trades_prim'].startswith('+')
          and all(_p2(f'{_C}_cnn_{d}_prim_p') >= 0.05 for d in ('clean_loop', 'at_all', 'ccat')),
          'CIC: only TRADES (up) besides AT-threat significant at the matched FPR (as worded)')
    check(all(_civ(f'{_C}_cnn_{d}_roc_{r}_dpauc_ci')[0] > 0 for d in ('at_all', 'trades') for r in ('s1', 's2')),
          'CIC: AT-all and TRADES evaded more under both rules')
    check(all(abs(_pc2(f'{_C}_{m}_augment_nodelay_strongest_b0.5') - _pc2(f'{_C}_{m}_augment_strongest_b0.5')) < 3
              for m in ('gb', 'rf')) and _pc2('TON_IoT_gb_augment_nodelay_strongest_b0.5') - _pc2('TON_IoT_gb_augment_strongest_b0.5') > 5,
          'CIC: held-out action makes no difference (within 3 pp), unlike TON-IoT')
    check(_pc2(f'{_C}_cnn_none_bb_volume_b0.5') - _pc2(f'{_C}_cnn_none_bb_volume_b0.5_floor0.0') > 20,
          'CIC: floors carry much of the CNN grid ASR (replicated)')
    check('CIC-CHECK:' not in src.split('-->', 1)[1], 'no CIC-CHECK markers left')


# ── review round 3 (2026-12-08): consistency audit and referee text points ─────────────────────────────────────
print('review round 3')
_C3 = 'CICIDS2017_P2'
_g = lambda k: float(str(V[k]).replace('−', '-').replace('%', '').replace('pp', '').replace('+', '').split()[0])  # noqa: E731
_pv = lambda k: float(str(V[k]).replace('<', '').replace('=', '').strip())  # noqa: E731
check('{{union_plus_gain_max}} ({{union_plus_gain_max_model}})' in src and 'separate 24-point grid' in src
      and 'a separate grid of 24 points' in src, 'H2: further attacks named, number also in S18.2')
check('{{TON_IoT_dense_gain_max}} on TON-IoT and {{CICIDS2017_P2_dense_gain_max}} on CIC-IDS2017 but by up to {{UNSW_NB15_dense_gain_max}}' in src
      and max(_g('TON_IoT_dense_gain_max'), _g(f'{_C3}_dense_gain_max')) < 5 and _g('UNSW_NB15_dense_gain_max') > 10
      and max(_g(f'{d}_sat_gain_max') for d in ('TON_IoT', _C3)) < 3, 'H3: saturation measures separated, TON/CIC small, UNSW large')
check('We did not run an exact attack' not in src, 'H4: stale exact-attack sentence removed')
_t = src.split('**What Can an Attacker Actually Change?')[1].split('**')[0]
check(src.count(_t) >= 2, 'H5: supplement title = manuscript title')
check(_pv(f'{_C3}_cnn_none_vs_gb_none_strongest_b0.5_p') < 0.05
      and all(_pv(f'{_C3}_{a}_none_vs_{b}_none_strongest_b0.5_p') >= 0.05 for a, b in (('cnn', 'rf'), ('mlp', 'rf'), ('mlp', 'gb')))
      and 'only the CNN was evaded significantly more than the GBDT' in src, 'H6: CIC, only CNN vs GBDT significant')
check(_g('tree_aug_max_abs_change') <= 0.015 and 'except for the boosted trees on CIC-IDS2017' in src, 'M1/L4: tree side effects at most 0.013; CIC GBDT exception')
check(V['relax_gain_max'] == '25.2 pp' and V['TON_IoT_cnn_none_relax_gain'] == '+9.0 pp' and '{{CICIDS2017_P2_rf_none_relax_gain}}' in src,
      'M2: relaxed gains = differences of Table 5 values, CIC RF included')
check('need not ' in open(HERE / 'build.py', encoding='utf-8').read() and V[f'{_C3}_rf_none_cross_inc'] == '≤ 0.005',
      'M3: non-monotone ε noted in the Table 5 caption')
check('Section 4.5' not in src and 'transform of Section 4.3' not in src and 'Details are in Section S18.3.' in src,
      'M4: supplement cross-references')
check('CIC-IDS2017' in V.get('__none__', 'CIC-IDS2017') and "['CIC-IDS2017', 'add payload bytes'" in open(HERE / 'compute_values.py', encoding='utf-8').read()
      and '| CIC-IDS2017 | Destination Port |' in src, 'M5: CIC rows in Table 2 and Table S15')
check(_g(f'{_C3}_cnn_trades_op_matched_test_fpr') > 1.5 * _g(f'{_C3}_cnn_none_op_thr_test_fpr')
      and 'the mismatch favours TRADES and does not explain its rise' in src, 'M6: TRADES FPR mismatch stated')
check(_g(f'{_C3}_gb_augment_op_own_test_fpr') > _g(f'{_C3}_gb_none_op_own_test_fpr') and 'own FPR had doubled' not in src,
      'M8: CIC GBDT own FPR stated as values, not doubled')
check(V['TON_IoT_net_drare_range'].startswith('−0.2') and '{{CICIDS2017_P2_net_drare_range}}' in src, 'M10: rare-class range without BPDA variant, CIC included')
check('on at least one of three testbeds' in src and 'the reference attack, the operating point' in src, 'M11: four choices listed, testbed claim narrowed')
check('mostly at FPRs of 2% and above' not in src and 'about half or more of the attack flows' in src, 'L1/L2')
check('{{CICIDS2017_P2_gb_augment_roc_s1_dpauc_ci}}' in src and _pv(f'{_C3}_gb_augment_roc_s1_dpauc_p') > 0.05, 'L3: CIC GBDT pAUC increase not significant')
_fl = {m: _g(f'{_C3}_{m}_none_bb_volume_b0.5_floor0.0') for m in ('cnn', 'mlp', 'rf', 'gb')}
check(min(_fl['rf'], _fl['gb']) > max(_fl['cnn'], _fl['mlp']) and 'least of all for the trees' in src, 'L5: CIC floors, trees kept most')
check('with volume and timing, on UNSW-NB15' in src and 'with one exception, stronger than white-box gradients' in src, 'L7/L9')
check(_g('TON_IoT_rf_none_strongest_b0.5_sdpp') <= 2 and _g(f'{_C3}_rf_none_strongest_b0.5_sdpp') <= 2
      and 'the RF\'s by one or two on TON-IoT and CIC-IDS2017' in src, 'L8: RF seed spread on TON/CIC only')
check('(Figure 5),' not in src and '{{UNSW_NB15_gb_augment_bb_ttl_only_all}} (GBDT) of the flows the augmented trees detected' in src, 'L11: TTL sweep values in S13')
check('different flow-extraction tools' in src and '(FGSM;' in src and 'backward-pass differentiable approximation, BPDA' in src
      and 'receiver operating characteristic (ROC)' in open(HERE / 'build.py', encoding='utf-8').read(), 'L12/L13: tools, FGSM, BPDA, ROC')
check('w/o' not in open(HERE / 'compute_values.py', encoding='utf-8').read().split('# ── threat model')[0] and 'v3 union)' not in open(HERE / 'compute_values.py', encoding='utf-8').read()
      and 'round-2 seeds' not in open(HERE / 'build.py', encoding='utf-8').read(), 'L14: names')
check(V['UNSW_NB15_cnn_none_reply_d'] == '−1.6 pp' and V['TON_IoT_gb_none_reply_d'] == '+0.8 pp', 'L17: reply Δ = difference of shown values')
check('No flow evaded by a search was certified safe.' in src and 'for the networks, the adaptive search (β = 0.5)' in src, 'L18/L19')
check('{{EX_UNSW_NB15_rf_none_exact_ci}}' in src and V.get('EX_UNSW_NB15_rf_none_exact_ci', '').endswith('%'), 'referee M8: Wilson CI of the one-seed UNSW exact ASR')
check(V['TON_IoT_cnn_clean_loop_prim'].startswith('+') and V['TON_IoT_cnn_at_threat_prim_vs_cnn_clean_loop'].startswith('−')
      and 'the training loop moved the threshold' in src, 'referee M7: clean loop raises the matched share; AT-threat vs clean loop')
check('UNSW-NB15 serves here mainly to show the TTL artefact' in src, 'user decision: UNSW-NB15 limit stated')
# per-class cost (referee M4): counts and the CIC long-flow classes
_cpc = json.loads((HERE / 'cost_per_class.json').read_text(encoding='utf-8'))
check(int(V['rel_n_dur10']) >= int(V['rel_n_pairs']) // 3 and int(V['rel_n_nopayload']) > 0, 'cost: many short flows stretched tenfold')
_ok = True
for m in ('cnn_none', 'gb_none'):
    for c in ('ftp-patator', 'dos slowhttptest', 'dos goldeneye', 'web_attack'):
        o = _cpc[_C3][m].get(c)
        if o is None:
            continue
        import statistics as _st
        dl = [json.loads((PIPE / 'experiments' / 'paper2_adv_v2' / 'results_v3' / _C3 / m / f'seed{i}.json').read_text())['min_action_per_class'][c]['delay_s'] for i in range(5)]
        dl = [x for x in dl if x is not None]
        _ok &= _st.mean(dl) * 1e-6 < o['dur_s']
check(_ok and 'such as FTP brute force, slow denial of service and web attacks on CIC-IDS2017' in src, 'cost: CIC long-flow classes delayed by less than their duration')

# packet-level check on CIC-IDS2017 (2026-12-08; pcap_validation/replay_cic.py + paper_values.py)
print('packet-level check')
if 'pv_n_flows' in V:
    _f = lambda k: tuple(int(x) for x in V[k].split('/'))
    _n = int(V['pv_n_flows'].replace(',', ''))
    check(all(int(V[f'pv_{t}_intact']) == _n for t in ('pad', 'add', 'delay', 'all', 'all_rep'))
          and 'no action split a flow into more records' in src, 'pv: no action split a flow')
    check(int(V['pv_same_min']) >= _n - 1 and 'on at least {{pv_same_min}} of {{pv_n_flows}} flows' in src, 'pv: decisions agree')
    check(_f('pv_add_portscan_within')[0] == _f('pv_add_portscan_within')[1]
          and _f('pv_delay_portscan_within')[0] == _f('pv_delay_portscan_within')[1]
          and _f('pv_add_bot_within')[0] > _f('pv_add_bot_within')[1] / 2 and _f('pv_add_ddos_within')[0] < _f('pv_add_ddos_within')[1] / 4
          and 'all PortScan and most Bot flows but for few DDoS flows' in src, 'pv: per-class agreement as worded')
    check(V['pv_cnn_none_x1_mod_fail_classes'].startswith('ddos') and ',' not in V['pv_cnn_none_x1_mod_fail_classes']
          and '(all failures DDoS flows)' in src, 'pv: CNN failures all DDoS')
    check(_f('pv_cnn_none_x1.5_mod')[0] < _f('pv_cnn_none_x1_mod')[0] and 'Larger actions did not help' in src, 'pv: scaling did not help')
    check(int(V['pv_cnn_none_detected']) < _n / 2 and 'is not the version that produced the published records' in src,
          'pv: exporter-version caveat stated')
else:
    pending.append('packet_validation.json missing')

print(f'\n{len(fails)} failure(s), {len(pending)} pending')
for f in fails:
    print('  FAIL', f)
sys.exit(len(fails))
