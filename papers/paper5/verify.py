"""Check Manuscript_v2.docx (v3 text): no unfilled placeholders, and every qualitative claim in the
text holds in the result files. Exit code = number of failures."""
import json
import numpy as np
import re
import sys
from pathlib import Path

from docx import Document

HERE = Path(__file__).resolve().parent
PIPE = HERE.parents[1] / 'Papers pipeline' if (HERE.parents[1] / 'Papers pipeline').exists() else HERE.parents[1]   # repository layout
R3 = PIPE / 'experiments' / 'paper5_xai' / 'results_v3'
R2 = PIPE / 'experiments' / 'paper5_xai' / 'results_v2'
V = json.loads((HERE / 'values.json').read_text(encoding='utf-8'))
SEEDS = (42, 43, 44)
DSS = ['TON_IoT', 'UNSW_NB15']
fails = []


def check(ok, msg):
    print(('  ok   ' if ok else '  FAIL ') + msg)
    if not ok:
        fails.append(msg)


def R(ds, stage, seed=None):
    p = R3 / ds / (f'{stage}.json' if seed is None else f'seed{seed}/{stage}.json')
    return json.loads(p.read_text())


def R2_(ds, stage):
    return json.loads((R2 / ds / f'{stage}.json').read_text())


text = (HERE / 'Manuscript_filled.md').read_text(encoding='utf-8')
_sp = HERE / 'Supplement_filled.md'   # detail moved to the Supplementary Material (12k-word cap)
supp = _sp.read_text(encoding='utf-8') if _sp.exists() else ''
text_all = text + chr(10) + supp

print('Placeholders and anonymity')
for name in ('Manuscript_v2.docx', 'Manuscript_v2_anon.docx', 'Manuscript_Elsevier.docx', 'Manuscript_Elsevier_anon.docx'):
    p = HERE / name
    if p.exists():
        d = Document(p)
        body = '\n'.join(x.text for x in d.paragraphs) + '\n'.join(c.text for t in d.tables for r in t.rows for c in r.cells)
        check('⟦' not in body and '{{' not in body, f'{name}: no unfilled placeholders')
        if 'anon' in name:
            check(not any(n in body for n in ('Amoako', 'Amadu', 'Quayson', 'Donkor', 'Apraku', 'amoakopuyol')) and not d.core_properties.author,
                  f'{name}: anonymous')
check('⟦' not in text, 'Manuscript_filled.md: no unfilled placeholders')
check(bool(supp) and '⟦' not in supp, 'Supplement_filled.md built, no unfilled placeholders')
for n in range(1, 18):
    check(re.search(rf'Tables? (?:S\d+ and )?S{n}(?!\d)', text_all) is not None, f'Table S{n} cited')
for n in range(1, 5):
    check(f'Figure S{n}' in supp, f'Figure S{n} cited in the supplement')
_words = len(text[text.index('## Abstract'):].split())
print(f'  info: main text incl. abstract and references = {_words} words (C&S 12k cap no longer applies; ESWA limit not confirmed)')
check('<!-- UNSW_' not in (HERE / 'Manuscript.md').read_text(encoding='utf-8'), 'no UNSW to-do markers left in Manuscript.md')
check('Figure 1' in text and 'Figure 2' not in text, 'Figure 1 (only figure) cited in the main text')
for n in range(1, 6):
    check(f'Table {n}' in text, f'Table {n} cited in the main text')
_ab = text[text.index('## Abstract'):text.index('**Keywords')]
check(len(_ab.split()) - 2 <= 250, f'JISA abstract <= 250 words ({len(_ab.split()) - 2})')
check('adaptive' not in text.lower().replace('adaptative', ''), 'no "adaptive" attack wording left (review: it shares the defence search)')
check('TNSM' not in text and 'Transactions on Network and Service Management' not in text, 'no TNSM wording left')

print('§3.3 audit and decomposition')
D = R('UNSW_NB15', 'leakage_decomposition')
A, B, C, Dd = D['A_original'], D['B_id_removed_duplicates_kept'], D['C_id_kept_duplicates_removed'], D['D_corrected']
check(A['seen_test']['accuracy'] < A['unseen_test']['accuracy'], 'test records with a copy in training classified LESS accurately (original model)')
check(V['unsw_dupes_with_id'] == '0', 'with id present no row is a duplicate')
check(V['unsw_sttl31_attack_pct'] == '0.0', 'sttl=31 occurs only in benign traffic')
Df = R('UNSW_NB15', 'leakage_decomposition_fixed')
check(all(r['id_effect']['lo'] > 0 for r in Df['dups_kept']['seeds'].values()), 'fixed features, duplicates kept: id effect significant in every seed')
check(all(r['id_effect']['lo'] <= 0 for r in Df['dups_removed']['seeds'].values()), 'fixed features, duplicates removed: id effect CI includes zero in every seed')
check(abs(Df['dups_removed']['seeds']['42']['without_id']['macro_f1'] - float(V['UNSW_rf_f1'])) < 1e-3, 'fixed-feature corrected condition reproduces the baseline RF')
check(A['full_test']['macro_f1'] > B['full_test']['macro_f1'] and C['full_test']['macro_f1'] > Dd['full_test']['macro_f1'], 're-selection variant: id raises macro-F1 in both pairs')
for ds, tag in (('TON_IoT', 'TON'), ('UNSW_NB15', 'UNSW')):
    Cp = R(ds, 'feature_space_copies')
    check(Cp.get('definition', '').startswith('exact'), f'{ds}: feature-space copies use exact equality')
    r = Cp['seeds']['42']['rf']
    if ds == 'UNSW_NB15':
        check(r['macro_f1_without_copies'] > r['macro_f1_all'], 'UNSW: copies are harder (excluding them raises RF macro-F1)')
    else:
        check(Cp['share_copy_with_label'] < 0.01, 'TON: exact feature-space coincidences are rare (< 1%)')

print('§3.4 models')
for ds, tag in (('TON_IoT', 'TON'), ('UNSW_NB15', 'UNSW')):
    p = R(ds, 'performance', 42)
    check(p['cnn']['file_mb'] < 1 and p['rf']['pickle_mb'] > 50, f'{ds}: CNN < 1 MB, RF > 50 MB')
    check(all(R(ds, 'performance', s)[m]['ms_per_1000'] < 100 for s in SEEDS for m in ('rf', 'cnn')), f'{ds}: 1,000 records in < 0.1 s')
check(R('UNSW_NB15', 'performance', 42)['rf']['benign_fpr'] > 0.1, 'UNSW: large share of benign records misclassified (>10%)')
check(float(V['UNSW_v2_aerf_f1']) > float(V['UNSW_v2_cnn_f1']) and float(V['UNSW_v2_rf_f1']) > float(V['UNSW_v2_aerf_f1']) and
      float(V['TON_v2_rf_f1']) == max(float(V[f'TON_v2_{m}_f1']) for m in ('rf', 'cnn', 'lr', 'lstm', 'aerf')), 'RF best on both; AE-RF > CNN on UNSW (as stated)')

print('§5.1 global importance')
g = R2_('TON_IoT', 'global_shap')
check(all(r['rank_lo'] == r['rank_hi'] == i + 1 for i, r in enumerate(g['rf']['ranking'][:3])), 'TON RF top-3 have single-rank 95% intervals')
check(g['cross_model']['jaccard@5'] < 1, 'TON RF and CNN share only part of their top-5')
check(sum('port' in r['feature'] for r in g['rf']['ranking'][:5]) >= 1 and sum('port' in r['feature'] for r in g['cnn']['ranking'][:5]) >= 1,
      'TON: port features in the top-5 of both models')
g = R2_('UNSW_NB15', 'global_shap')
check([r['feature'] for r in g['rf']['ranking'][:2]] == ['sttl', 'ct_state_ttl'] and {r['feature'] for r in g['cnn']['ranking'][1:3]} == {'sttl', 'ct_state_ttl'},
      'UNSW: sttl/ct_state_ttl are RF ranks 1-2 and CNN ranks 2-3')

print('§5.2 agreement, stability, faithfulness')
for ds in DSS:
    for m in ('rf', 'cnn'):
        S = R(ds, 'local_c', 42)[m]['summary']
        check(1.8 <= S['shared5']['mean'] <= 3.2, f'{ds} {m}: typically two or three shared top-5 features ({S["shared5"]["mean"]:.2f})')
        check(S['j5_chance_corrected']['lo'] > 0, f'{ds} {m}: agreement above chance')
        check(S['j5']['hi'] < 0.75, f'{ds} {m}: agreement far from complete (J5 CI < 0.75)')
        Dl = {s: R(ds, 'deletion_c', s)[m] for s in SEEDS}
        _c = [Dl[s]['paired'][f'{st}_shap_minus_lime_{k}'] for s in SEEDS for st in ('mean', 'record', 'gauss', 'condx') for k in (1, 3, 5)]
        if m == 'rf':
            check(all(d['mean'] > 0 for d in _c), f'{ds} rf: SHAP > LIME (mean) in every seed, strategy and k')
        else:
            check(sum(d['mean'] > 0 for d in _c) >= 34 and not any(d['hi'] < 0 for d in _c), f'{ds} cnn: SHAP > LIME in >=34/36 cells, none significantly negative')
        for st in ('mean', 'record', 'gauss', 'condx'):
            check(sum(Dl[s]['paired'][f'{st}_shap_minus_lime_{k}']['lo'] > 0 for s in SEEDS for k in (1, 3, 5)) >= 5,
                  f'{ds} {m} {st}: SHAP significantly above LIME in most cells ("under every replacement strategy")')
        r = Dl[42]['summary']['condx_shap_3']['mean'] / Dl[42]['summary']['mean_shap_3']['mean']
        check(r < 0.6, f'{ds} {m}: conditional drop much smaller than mean-replacement drop ({r:.2f})')
    loc = R(ds, 'local_c', 42)
    _dd = loc['rf']['summary_correct_only']['j5']['mean'] - loc['rf']['summary']['j5']['mean']
    check(0 <= _dd < 0.03 or ds == 'TON_IoT' and abs(_dd) < 0.03, f'{ds}: excluding misclassified records changes RF agreement little (slightly raises it on UNSW: {_dd:+.3f})')
check(min(int(V[f'{t}_{m}_d_lime_rand_sig']) for t in ('TON', 'UNSW') for m in ('rf', 'cnn')) == int(V['UNSW_rf_d_lime_rand_sig']),
      'LIME weakest (fewest LIME>random) for the UNSW RF')
_u = R('UNSW_NB15', 'deletion_c', 42)['rf']['summary']
check(abs(_u['mean_lime_3']['mean'] - _u['mean_rand_3']['mean']) < 0.02, 'UNSW RF: LIME top-3 no better than random under mean replacement')
_u = R('UNSW_NB15', 'local_c', 42)
check(_u['rf']['summary']['j5_chance_corrected']['mean'] < 0.1 < _u['cnn']['summary']['j5_chance_corrected']['mean'],
      'UNSW: RF (not CNN) agreement barely above chance')
L = R('TON_IoT', 'local_c', 42)
check(L['cnn']['summary']['fj5']['mean'] - L['cnn']['summary']['j5']['mean'] > L['rf']['summary']['fj5']['mean'] - L['rf']['summary']['j5']['mean'] > 0,
      'TON: field-level merging raises agreement, more for the CNN than the RF')
check(L['rf']['summary']['rho']['mean'] < 0.2 < L['cnn']['summary']['rho']['mean'], 'TON: RF Spearman rho low, CNN higher')
for ds in DSS:
    for m in ('rf', 'cnn'):
        for st in ('deletion', 'deletion_c'):
            check(not any(R(ds, st, s_)[m]['paired'][k]['hi'] < 0 for s_ in SEEDS for k in R(ds, st, s_)[m]['paired'] if '_shap_minus_lime_' in k),
                  f'{ds} {m} {st}: LIME never significantly above SHAP')
        raw, con = R(ds, 'local', 42)[m]['summary']['j5']['mean'], R(ds, 'local_c', 42)[m]['summary']['j5']['mean']
        check((raw > con) == (m == 'rf'), f'{ds} {m}: raw-weight ranking raises RF agreement, lowers CNN agreement')
check(L['cnn']['summary']['lime_r2']['mean'] < L['rf']['summary']['lime_r2']['mean'], 'TON: LIME surrogate fits CNN worse than RF')
for ds in DSS:
    St = R(ds, 'stability_c', 42)['rf'], R(ds, 'stability_c', 42)['cnn']
    rf, cnn = St
    check(cnn['summary']['stab_5000']['mean'] - cnn['summary']['stab_1000']['mean'] < rf['summary']['stab_5000']['mean'] - rf['summary']['stab_1000']['mean'] + 0.02 or ds == 'UNSW_NB15',
          f'{ds}: 5,000 samples help the CNN less than the RF')
    check(rf['summary']['shap_self']['mean'] > 0.8 and cnn['summary']['shap_self']['mean'] < 0.7, f'{ds}: TreeSHAP stable (>0.8), CNN SHAP at default unstable (<0.7)')
    check(cnn['summary']['shap_self']['mean'] < cnn['summary']['stab_1000']['mean'], f'{ds}: CNN SHAP less stable than LIME at default')
    if ds == 'TON_IoT':
        check(all(St_[m]['paired_consensus_minus_single']['lo'] <= 0 for St_ in [R(ds, 'stability_c', 42)] for m in ('rf', 'cnn')),
              f'{ds}: consensus LIME not significantly closer to SHAP (RF and CNN), as stated')
    Bb = R(ds, 'shap_budget', 42)
    c = {k: v['self_agreement']['mean'] for k, v in Bb['cnn'].items()}
    check(c['fixed_bg_ns1000'] > c['fixed_bg_ns200'] + 0.08, f'{ds}: part of CNN SHAP instability is sampling noise (1,000 vs 200 samples)')
    if ds == 'TON_IoT':
        check(0.5 <= c['fixed_bg_ns1000'] <= 0.65, 'TON: CNN SHAP at 1,000 samples has top-5 Jaccard of only about 0.6')
    check(c['fixed_bg_ns1000'] - c['new_bg_ns1000'] < 0.06, f'{ds}: new backgrounds lower CNN SHAP self-agreement only a little')
    check(abs(Bb['rf']['bg1000']['self_agreement']['mean'] - Bb['rf']['bg200']['self_agreement']['mean']) < 0.03, f'{ds}: RF background size does not matter')
St = R('TON_IoT', 'stability_c', 42)
check(St['rf']['summary']['stab_5000']['mean'] > St['rf']['summary']['stab_1000']['mean'] + 0.1, 'TON RF: 5,000 samples stabilise LIME')
L42 = R('TON_IoT', 'local_c', 42)['cnn']['summary']; S42 = R('TON_IoT', 'stability_c', 42)['cnn']['summary']
check(L42['j5']['mean'] > S42['shap_self']['mean'] - 0.2,
      'TON: CNN cross-method agreement not far below SHAP self-agreement at defaults (within 0.2)')

print('§5.3 counterfactuals')
for ds in DSS:
    for s in SEEDS:
        C = R(ds, 'counterfactual', s)
        for m in ('rf', 'cnn'):
            check(C[m]['random']['success'] >= 0.99, f'{ds} {m} seed {s}: every detected attack evadable with any group')
            check(C[m]['attacker']['success'] < C[m]['random']['success'] - 0.3, f'{ds} {m} seed {s}: attacker-only far less successful')
CU = {s: R('UNSW_NB15', 'counterfactual', s) for s in SEEDS}; CT = {s: R('TON_IoT', 'counterfactual', s) for s in SEEDS}
ur = [CU[s]['rf']['attacker']['success'] for s in SEEDS]; tr = [CT[s]['rf']['attacker']['success'] for s in SEEDS]
check(min(tr) - 0.05 <= sum(ur) / 3 <= max(tr) + 0.05, 'UNSW RF attacker success similar to TON')
check(ur[0] > tr[0] and all(u < t for u, t in zip(ur[1:], tr[1:])), 'UNSW RF attacker success above TON in seed 42 only (as stated)')
check(min(CU[s]['cnn']['attacker']['success'] for s in SEEDS) > max(CT[s]['cnn']['attacker']['success'] for s in SEEDS),
      'UNSW CNN attacker success higher than TON in every seed')
for s in SEEDS:
    g_ = CU[s]['rf']['attacker']['group_counts']
    check(max(g_, key=g_.get) == 'src_volume' and g_.get('sttl', 0) < g_['src_volume'], f'UNSW RF seed {s}: source volume main route, sttl weaker')
    check(set(CU[s]['attacker_groups']) == {'sttl', 'src_volume'} and CU[s]['attacker_groups']['sttl'] == ['sttl'], f'UNSW seed {s}: strict attacker groups')
    gs = [f for g_, fs in CU[s]['groups'].items() for f in fs]
    check(len(gs) == len(set(gs)), f'UNSW seed {s}: dependency groups do not overlap')
C = R('TON_IoT', 'counterfactual', 42)
check(C['rf']['shap']['success'] <= C['rf']['random']['success'], 'TON RF: SHAP guidance does not raise success')
check(C['cnn']['shap']['queries_median'] < C['cnn']['random']['queries_median'] / 2, 'TON CNN: SHAP guidance cuts median queries')
check(C['rf']['random']['group_counts'].get('protocol_state', 0) > 0.5 * C['rf']['random']['k']['n'], 'TON RF: protocol state in most CFs')
check(CU[42]['cnn']['shap']['queries_median'] > CU[42]['cnn']['random']['queries_median'], 'UNSW CNN: SHAP guidance raises median queries')

print('§5.4 hardening')
ARMS = ('original', 'counterfactual', 'control', 'control_copy')
for ds, tag in (('TON_IoT', 'TON'), ('UNSW_NB15', 'UNSW')):
    H = [R(ds, 'hardening', s) for s in SEEDS]
    Ha = [R(ds, 'hardening_attacker', s) for s in SEEDS]
    check(all(h[a]['evasion'] >= 0.99 for h in H for a in ARMS), f'{ds} all-groups: evasion ~100% for every arm and seed')
    check(all(abs(h[a]['macro_f1'] - h['original']['macro_f1']) < 0.01 for h in Ha for a in ARMS), f'{ds} attacker: macro-F1 within 0.01 for every arm')
    check(all(abs(h[a]['benign_fpr'] - h['original']['benign_fpr']) < 0.005 for h in Ha for a in ARMS), f'{ds} attacker: benign FPR within 0.5 points')
    check(all(h['counterfactual']['evasion'] < h['control']['evasion'] - 0.05 for h in Ha), f'{ds} attacker: counterfactuals beat interpolation control by > 5 points')
    if ds == 'TON_IoT':
        check(all(h['control_copy']['evasion'] - h['counterfactual']['evasion'] < 0.07 and h['control_copy']['evasion'] < h['original']['evasion'] - 0.15 for h in Ha),
              'TON attacker: benign-donor control almost as effective (within 7 points, > 15 points below original)')
    else:
        check(all(h['control_copy']['evasion'] > h['counterfactual']['evasion'] + 0.05 for h in Ha), 'UNSW attacker: benign-donor control does not match counterfactuals')
    red = 1 - float(V[f'{tag}_hard_att_counterfactual_ev']) / float(V[f'{tag}_hard_att_original_ev'])
    if ds == 'TON_IoT':
        check(red > 0.5, f'TON attacker: evasion more than halved ({red:.2f})')
        pc = {c: sum(h['counterfactual']['evasion_per_class'].get(c, 0) for h in Ha) / 3 for c in Ha[0]['original']['evasion_per_class']}
        check(pc['injection'] < 0.1 and pc['password'] < 0.1 and pc['ransomware'] > 0.5, 'TON attacker: injection/password almost gone, ransomware mostly evadable')
    else:
        check(0.18 <= red <= 0.35, f'UNSW attacker: evasion cut by about a quarter ({red:.2f})')
        check(all(abs(h[a]['evasion'] - h['original']['evasion']) < 0.06 for h in Ha for a in ('control', 'control_copy')), 'UNSW: both controls stay near the original')

print('§5.5 shortcuts')
P = R2_('TON_IoT', 'ports')
check(P['macro_f1_with_ports'] - P['macro_f1_without_ports'] < 0.05, 'TON: removing ports costs < 5 F1 points')
T = R('UNSW_NB15', 'ttl_reselect', 42)
check(T['sttl_rule_test']['binary_accuracy'] > 0.8, 'UNSW: sttl rule > 80% binary accuracy on test')
check(not any('ttl' in f for f in T['features_selected']), 'UNSW TTL removal: no TTL feature re-selected')
check(0 < float(V['UNSW_rf_f1']) - T['rf_macro_f1'] < 0.05, 'UNSW TTL removal costs the RF a little (0-5 points)')

print('Consistency with the run settings')
for k, want in (('N_LOCAL', 'up to {} test records per class'), ('N_RUNS', 'LIME {} times'), ('N_STAB', 'For {} test records per class')):
    check(want.format(V[k]) in text_all, f'text quotes {k}={V[k]}')
for tag in ('TON', 'UNSW'):
    check(V[f'{tag}_hard_att_nseeds'] == '3' and V[f'{tag}_hard_all_nseeds'] == '3', f'{tag} hardening has three seeds')
check('v2 release to be added' not in text, 'data-availability link is final')

print('Final review round (re-analysis of saved outputs)')
fv = lambda k: float(V[k].split()[0])
for t in ('TON', 'UNSW'):
    for m in ('rf', 'cnn'):
        above = fv(f'{t}_{m}_j5_shap_global') > fv(f'{t}_{m}_j5')
        check(above == (not (t == 'TON' and m == 'cnn')), f'{t} {m}: local SHAP top-5 overlaps global top-5 more than LIME (except TON CNN), as stated')
        check((float(V[f'{t}_{m}_j5_norm']) > 0.5) == (m == 'cnn'), f'{t} {m}: normalised agreement > 0.5 for the CNN only, as stated')
    check(int(V[f'{t}_rf_d_shap_rand_sig']) == int(V[f'{t}_cnn_d_shap_rand_sig']) == int(V[f'{t}_rf_d_shap_lime_cells']), f'{t}: SHAP beats random in all combinations')
for m in ('rf', 'cnn'):
    check(abs(fv(f'UNSW_{m}_j5_notwin') - fv(f'UNSW_{m}_j5')) < 0.03, f'UNSW {m}: agreement essentially unchanged without feature-space twins')
check(float(V['UNSW_majority_bin']) < float(V['UNSW_sttl_rule_bin']), 'UNSW: sttl rule beats the binary majority baseline')
check(V['UNSW_nfields_local'] == V['UNSW_nfeat'], 'UNSW: no one-hot features (fields = features), as stated')
check(V['UNSW_rfecv_at_floor'] == 'True' and V['TON_rfecv_at_floor'] == 'False', 'RFECV at its floor on UNSW only, as stated')
check(int(V['TON_cf_att_min'] if 'TON_cf_att_min' in V else V['cf_att_min']) < int(V['cf_att_max']), 'attacker-controllable range well defined')
check(V['TON_cnn_cf_attacker_succ_3s_mean'] == V['cf_att_min'], 'min of attacker-controllable range is the TON CNN')
for t in ('TON', 'UNSW'):
    if f'{t}_hp_reproduces' in V:
        check(V[f'{t}_hp_reproduces'] == 'True' or float(V[f'{t}_hp_maxdiff']) <= 1.0, f'{t}: hardening_paired reproduces Table 9 (exactly, or within 1 point as stated in the text)')
        if V[f'{t}_hp_reproduces'] != 'True':
            check('second run of the hardening experiment' in text_all, f'{t}: small rerun difference disclosed')
    else:
        print(f'  PENDING {t}: hardening_paired (queue p5final) not finished')
# ESWA transfer test (Section 4.7 / 5.4 / Table 6)
for t in ('TON', 'UNSW'):
    if f'{t}_tr_reproduces' not in V:
        print(f'  PENDING {t}: hardening transfer (run_xai_transfer) not finished')
        continue
    check(V[f'{t}_tr_reproduces'] == 'True', f'{t}: transfer rebuild reproduces the original-search outcomes exactly, as stated')
    for att in ('original_search', 'greedy', 'interp', 'union'):
        check(int(V[f'{t}_tr_{att}_counterfactual_ev']) < int(V[f'{t}_tr_{att}_original_ev']), f'{t} {att}: cf below original')
        check(V[f'{t}_tr_{att}_orig_nsig_cf'] == '3' and V[f'{t}_tr_{att}_orig_pooled_p'] == 'p < 0.001', f'{t} {att}: cf vs original significant in every seed, pooled p < 0.001')
        check(int(V[f'{t}_tr_{att}_control_ev']) >= int(V[f'{t}_tr_{att}_counterfactual_ev']), f'{t} {att}: interpolation control does not beat cf')
    check(V[f'{t}_tr_cf_below_orig_all'] == 'True', f'{t}: cf below original under every search in every seed')
    check(int(V[f'{t}_tr_interp_original_ev']) < int(V[f'{t}_tr_greedy_original_ev']) < int(V[f'{t}_tr_original_search_original_ev']) + 1,
          f'{t}: partial moves find fewer evasions than the copying searches')
    check(V[f'{t}_tr_union_copy_nsig_cf'] == '3' and V[f'{t}_tr_union_copy_pooled_p'] == 'p < 0.001', f'{t}: union cf beats copy in every seed, pooled p < 0.001')
    check(int(V[f'{t}_tr_union_gain']) <= 6, f'{t}: union adds only a few points')
for att in ('original_search', 'greedy', 'interp', 'union'):
    check(V[f'UNSW_tr_{att}_copy_cf_better'] == 'True', f'UNSW {att}: cf ahead of copy under every search')
_p = V['UNSW_tr_interp_copy_pooled_p']
check(V['UNSW_tr_interp_copy_nsig_cf'] == '0' and (_p == 'p < 0.001' or float(_p.split('=')[-1]) < 0.05), 'UNSW interp: cf vs copy significant only when pooled')
check(V['TON_tr_greedy_copy_cf_better'] == 'True' and int(V['TON_tr_greedy_copy_nsig_cf']) < 3, 'TON greedy: cf ahead of copy but not robust')
check(V['TON_tr_interp_copy_cf_better'] == 'False' and V['TON_tr_interp_copy_nsig_other'] == '3', 'TON interp: copy control better, significant in all seeds')
check('⟦table:transfer⟧' not in text_all and 'Table S10' in supp, 'Table S10 (transfer) present')
for k in ('ls_lead_cells', 'decf_interaction_ci', 'TON_rf_cfmono_mono'):
    if k not in V:
        print(f'  PENDING {k} (queue p5final) not finished')

print('JISA rewrite: field-ordered hardening, order controls, exhaustive attack (results_guided)')
RG = PIPE / 'experiments' / 'paper5_xai' / 'results_guided'
T, U = 'TON_IoT', 'UNSW_NB15'
SG = {T: (42, 43, 44, 45, 46), U: (42, 43, 44)}
G = {ds: {s: json.loads((RG / ds / f'seed{s}' / 'guided.json').read_text()) for s in SG[ds]} for ds in DSS}
GSUM = json.loads((RG / 'summary.json').read_text())
check(all(GSUM[ds]['seeds'] == list(SG[ds]) for ds in DSS), 'summary.json (R prediction) covers 5 TON / 3 UNSW seeds')
AUG = ('cf_random', 'cf_guided', 'copy', 'copy_guided', 'at_greedy')
ATK = ('random', 'greedy', 'interp', 'shap', 'union')
pv = lambda k: 0.0 if V[k] == 'p < 0.001' else float(V[k].split('= ')[1])
num = lambda k: float(V[k].split()[0])


def ev(ds, a, m):
    return np.mean([G[ds][s][a][m]['evasion'] for s in SG[ds]])


# --- main experiment (guided.json): other defences, R, UNSW ---
for ds in DSS:
    S_ = SG[ds]
    check(all(G[ds][s]['n_added'][m] <= G[ds][s]['n_added']['cf_random'] for s in S_ for m in AUG), f'{ds}: no augmentation exceeds the budget')
    check(all(abs(G[ds][s]['clean'][m]['macro_f1'] - G[ds][s]['clean']['original']['macro_f1']) < 0.005 for s in S_ for m in AUG),
          f'{ds}: augmentations leave macro-F1 unchanged (< 0.005 per seed)')
    check(all(G[ds][s][a]['remove_all']['evasion'] == 0 for s in S_ for a in ATK), f'{ds}: removing all controllable features stops evasion')
    check(all(G[ds][s]['removed_group'] == 'src_volume' for s in S_), f'{ds}: removed group is source volume in every seed')
    check(all(ev(ds, 'union', m) < ev(ds, 'union', 'original') for m in ('cf_random', 'cf_guided', 'at_greedy')), f'{ds}: query-based augmentations beat no hardening')
    check(all(ev(ds, 'union', c) > ev(ds, 'union', m) for c in ('copy', 'copy_guided') for m in ('cf_random', 'cf_guided', 'at_greedy')),
          f'{ds}: both copy defences worse than every query-based augmentation (Section 5.6)')
check(pv('TON_g_copy_guided_vs_copy_union_p') > 0.05, 'TON: SHAP-ordered and random copies do not differ')
check(ev(T, 'union', 'remove_shap') > ev(T, 'union', 'cf_random'), 'TON: removing the top group leaves more evasion than unguided cf')
check(len(G[U][42]['groups']) == 2 and len(G[T][42]['groups']) == 3, 'controllable groups: 2 on UNSW, 3 on TON')
check(set(G[U][42]['groups']) == {'sttl', 'src_volume'}, 'UNSW controllable groups = source TTL and source volume')
check(ev(U, 'union', 'cf_random') < ev(U, 'union', 'original') and pv('UNSW_g_cf_guided_vs_cf_random_union_p') > 0.05,
      'UNSW: augmentations help a little; SHAP order + R ranking ~ unguided (union)')
check(pv('UNSW_g_abl_minp_vs_cf_random') > 0.05, 'UNSW: SHAP order alone (ablation) ~ unguided under every search')
check(all(G[T][s]['link']['train_tried']['auc_R_success'] < 0.4 for s in SG[T]), 'TON: high R -> less often evadable in training search, every seed')
P = {ds: GSUM[ds]['predict_evasion']['pooled'] for ds in DSS}
check(P[T]['auc_R']['union'] < 0.45 and all(GSUM[T]['predict_evasion']['per_seed'][str(s)]['auc_R']['union'] < 0.5 for s in SG[T]), 'TON: R below chance in every seed')
check(all(P[ds]['auc_margin']['union'] > P[ds]['auc_R']['union'] and P[ds]['union_R_minus_margin']['hi'] < 0 for ds in DSS), 'margin beats R on both datasets (CI < 0)')
check(P[T]['auc_dist']['union'] > 0.9, 'TON: distance predicts evasion well (> 0.9)')
check(max(P[U]['auc_R']['union'], P[U]['auc_margin']['union'], P[U]['auc_dist']['union']) < P[U]['auc_R_plus_margin_union'], 'UNSW: R+margin combination is the best predictor')
_t = [int(x.rstrip('%')) for x in V['TON_g_terc'].split(', ')]
check(_t[2] < _t[0], 'TON: evasion lowest in the top R tercile (below chance)')
# R ranking alone (ablation.json, TON five seeds)
AB = {s: json.loads((RG / T / f'seed{s}' / 'ablation.json').read_text()) for s in SG[T]}
check(all(AB[s][a][m]['evaded'] == G[T][s][a][m]['evaded'] for s in SG[T] for a in ATK for m in ('original', 'cf_random', 'cf_guided', 'at_greedy')),
      'TON ablation: main-model outcomes identical to guided.json')
check(all(0 <= G[T][s]['n_added']['cf_random'] - AB[s]['n_added']['guided_rec'] <= int(V['TON_c_short_max']) for s in SG[T]),
      'TON ablation: R-ranking arm within the quoted shortfall of the budget')
check(pv('TON_g_abl_guided_rec_vs_cf_random_union_p') > 0.05, 'TON: R ranking alone ~ unguided cf (union)')

# --- order controls (controls.json) ---
CT = {s: json.loads((RG / T / f'seed{s}' / 'controls.json').read_text()) for s in SG[T]}
ORDS = ('ord_shap', 'ord_occl', 'ord_global', 'ord_reverse')
CARMS = ('cf_random', 'cf_guided', 'at_greedy') + ORDS
check(all(all(v.values()) for s in SG[T] for v in CT[s]['repro'].values()) and all(len(CT[s]['repro']) == 4 for s in SG[T]),
      'TON controls: budget, cf_random, cf_guided, AT and ord_shap (= ablation guided_grp) reproduced in every seed')
check(all(CT[s]['budget'] == G[T][s]['budget'] for s in SG[T]), 'TON controls: same per-class budget as the main experiment')
check(all(CT[s]['n_added'][m] <= CT[s]['n_added']['cf_random'] for s in SG[T] for m in CARMS), 'TON controls: no arm exceeds the budget')
_MX = {s: json.loads((RG / T / f'seed{s}' / 'mech.json').read_text())['n_added'] for s in SG[T]}   # mechanism arms count too
check(max([CT[s]['n_added']['cf_random'] - CT[s]['n_added'][m] for s in SG[T] for m in CARMS] +
          [CT[s]['n_added']['cf_random'] - n for s in SG[T] for m, n in _MX[s].items() if m in ('ord_random', 'top_rand', 'cf_kmatch', 'all_groups')])
      == int(V['TON_c_short_max'])
      and float(V['TON_c_short_maxpct']) < 2.5, 'TON controls: largest shortfall as quoted, under 2.5% of the budget')
check(all(abs(CT[s]['clean'][m]['macro_f1'] - CT[s]['clean']['original']['macro_f1']) < 0.005 for s in SG[T] for m in CARMS),
      'TON controls: macro-F1 unchanged (< 0.005 per seed)')
for a in ('random', 'greedy', 'interp', 'shap'):
    check(all(CT[s][a][m]['evaded'] == [e for e, d in zip(G[T][s][a][m]['evaded'], CT[s]['detected_mask']) if d]
              for s in SG[T] for m in ('original', 'cf_random', 'cf_guided', 'at_greedy')), f'TON controls: {a} outcomes of the main models = guided.json')
check(all(sum(CT[s]['detected_mask']) == CT[s]['n_query'] for s in SG[T]), 'TON controls: query records = jointly detected records')
check(all(len(CT[s]['groups']) == 3 and int(V['TON_c_nsubsets']) == 7 for s in SG[T]), 'TON: 3 groups, 7 subsets in the exhaustive attack')
check(V['TON_c_ord_below_base_exhaustive'] == 'True', 'TON: every ordered arm below both baselines in every seed (exhaustive)')
_e = {m: float(V[f'TON_c_{m}_exhaustive']) for m in ('ord_occl', 'ord_global', 'ord_shap')}
check(min(_e, key=_e.get) == 'ord_occl' and max(_e, key=_e.get) == 'ord_shap', 'abstract range occl-shap spans occl/global/shap (exhaustive)')
check(float(V['TON_c_ord_occl_union5']) <= float(V['TON_c_ord_shap_union5']), 'union5 range occl-shap ordered')
check(float(V['TON_c_ord_reverse_exhaustive']) == max(float(V[f'TON_c_{m}_exhaustive']) for m in ORDS), 'reversed order hardens least of the orders')
check(float(V['TON_c_ord_reverse_k']) == max(float(V[f'TON_c_{m}_k']) for m in ORDS + ('cf_random', 'cf_guided')), 'reversed order changes the most groups')
check(all(float(V[f'TON_c_{m}_k']) > float(V['TON_c_cf_random_k']) for m in ORDS), 'ordered arms change more groups than unguided')
check(float(V['TON_c_cf_random_k1']) > float(V['TON_c_ord_shap_k1']), 'unguided more single-group counterfactuals than SHAP order')
for o in ('ord_shap', 'ord_occl'):
    for b in ('cf_random', 'at_greedy'):
        k = f'TON_c_{o}_vs_{b}_exhaustive'
        check(V[k + '_p'] == 'p < 0.001' and V[k + '_ci_excl0'] == 'True' and V[k + '_xbetter'] == 'True', f'{o} beats {b}: p < 0.001, CI excludes 0')
check(V['TON_c_ord_shap_vs_cf_random_exhaustive_nsig_x'] == '5', 'SHAP order vs cf_random significant in 5 of 5 seeds (text quotes the key)')
k = 'TON_c_ord_occl_vs_ord_shap_exhaustive'
check(V[k + '_xbetter'] == 'True' and pv(k + '_p') < 0.05 and V[k + '_ci_excl0'] == 'False' and num(k + '_diff1') > 0,
      'occlusion lower than SHAP: pooled p < 0.05, two-level CI includes zero ("equivalent")')
check(pv('TON_c_ord_global_vs_ord_shap_exhaustive_p') > 0.05, 'global vs SHAP: no difference')
k = 'TON_c_ord_shap_vs_ord_reverse_exhaustive'
check(V[k + '_xbetter'] == 'True' and pv(k + '_p') < 0.05 and V[k + '_ci_excl0'] == 'True', 'SHAP beats its reverse, CI excludes zero')
k = 'TON_c_ord_shap_vs_cf_guided_exhaustive'
check(V[k + '_xbetter'] == 'True' and pv(k + '_p') < 0.05 and V[k + '_ci_excl0'] == 'False', 'R ranking does not help: SHAP order (random records) lower, CI includes zero')
k = 'TON_c_cf_random_vs_at_greedy_exhaustive'
check(V[k + '_xbetter'] == 'True' and num(k + '_diff1') < 1.5, 'baselines close; unguided slightly lower than AT')
for x, y in (('ord_occl', 'ord_shap'), ('ord_global', 'ord_shap')):
    check(pv(f'TON_c_{x}_vs_{y}_union5_p') > 0.05, f'union5: {x} vs {y} not significant')
k = 'TON_c_ord_shap_vs_ord_reverse_union5'
check(V[k + '_xbetter'] == 'True' and pv(k + '_p') < 0.05 and V[k + '_ci_excl0'] == 'False', 'union5: SHAP beats reverse when pooled, CI includes zero')
check(float(V['TON_c_ord_occl_shap']) <= float(V['TON_c_ord_shap_shap']), 'SHAP-ordered attack: occlusion model evaded no more than SHAP model')
check(int(V['TON_c_occl_vs_shap_top1']) > int(V['TON_c_global_vs_shap_top1']), 'occlusion agrees with SHAP on top group more than the global order')
check(float(V['TON_c_min_occl_order']) < float(V['TON_c_min_shap_train']) / 3, 'occlusion order much cheaper than TreeSHAP')
check(V['TON_c_global_order'] == 'source volume > duration > source port', 'global order as quoted')
# two-group TON (exploratory)
C2 = {s: json.loads((RG / T / f'seed{s}' / 'controls_2grp.json').read_text()) for s in (42, 43, 44)}
check([C2[s]['dropped'] for s in (42, 43, 44)] == ['src_port', 'duration', 'duration'], '2-group: dropped source port (42), duration (43, 44)')
check(float(V['TON_c2_ord_shap_exhaustive_s42']) < float(V['TON_c2_cf_random_exhaustive_s42']) - 2, '2-group seed 42: SHAP order helps')
check(all(abs(float(V[f'TON_c2_ord_shap_exhaustive_s{s}']) - float(V[f'TON_c2_cf_random_exhaustive_s{s}'])) < 1 for s in (43, 44)),
      '2-group seeds 43/44: SHAP order within 1 point of unguided (no improvement)')
check(all(float(V[f'TON_c2_cf_random_exhaustive_s{s}']) < 5 for s in (43, 44)), '2-group seeds 43/44: unguided cf already below 5%')
# UNSW controls (run p5ctlu)
CU_ = {s: json.loads((RG / U / f'seed{s}' / 'controls.json').read_text()) for s in SG[U]}
check(all(all(v.values()) for s in SG[U] for v in CU_[s]['repro'].values()), 'UNSW controls: reproduction checks pass')
check(all(CU_[s]['budget'] == G[U][s]['budget'] for s in SG[U]), 'UNSW controls: same per-class budget as the main experiment')
check(all(len(CU_[s]['groups']) == 2 for s in SG[U]) and V['UNSW_c_nsubsets'] == '3', 'UNSW: 2 groups, 3 subsets')
check(max(CU_[s]['n_added']['cf_random'] - CU_[s]['n_added'][m] for s in SG[U] for m in CARMS) <= int(V['TON_c_short_max']),
      'UNSW controls: shortfall within the quoted maximum')
check(float(V['UNSW_c_f1_maxdiff']) < 0.005, 'UNSW controls: macro-F1 unchanged')
for o in ORDS:
    check(pv(f'UNSW_c_{o}_vs_cf_random_exhaustive_p') > 0.05, f'UNSW: {o} ~ unguided (exhaustive)')
check(pv('UNSW_c_ord_shap_vs_ord_reverse_exhaustive_p') > 0.05, 'UNSW: SHAP ~ reverse')
k = 'UNSW_c_ord_shap_vs_at_greedy_exhaustive'
check(V[k + '_xbetter'] == 'False' and pv(k + '_p') < 0.05 and V[k + '_ci_excl0'] == 'False', 'UNSW: AT lower than SHAP order pooled, CI includes zero')
_aug = {m: float(V[f'UNSW_c_{m}_exhaustive']) for m in CARMS}
check(min(_aug, key=_aug.get) == 'at_greedy' and max(_aug, key=_aug.get) == 'ord_shap', 'UNSW: augmentation range AT .. SHAP order as quoted')
check(all(float(V[f'UNSW_c_{m}_k']) < 1.5 for m in ('cf_random', 'ord_shap')), 'UNSW: most counterfactuals change one group (k < 1.5)')
# review-round wording (2026-12-02)
check(float(V['TON_c_f1_maxdiff']) <= 0.001 and V['TON_c_fpr_maxdiff'] == '0.0', 'TON: no augmented RF changed F1 by > 0.001 or FPR by >= 0.1 (5.1 wording)')
check(all(V[f'TON_c_ord_occl_vs_{b}_exhaustive_nsig_x'] == V['TON_c_nseeds'] for b in ('cf_random', 'at_greedy')), 'occlusion significant in every seed vs both baselines')
check(V['TON_c_a2pm_vs_cf_random_exhaustive_p'] == V['TON_c_a2pm_vs_at_greedy_exhaustive_p'], 'A2PM pooled p identical for both baselines ("for both")')
check(int(V['TON_c_ord_shap_vs_ord_reverse_exhaustive_nbetter_x']) < int(V['TON_c_nseeds']), 'SHAP vs reverse: not lower in every seed (text says so)')
# A2PM baseline (run_xai_guided_a2pm.py)
A2_ = {ds: {s: json.loads((RG / ds / f'seed{s}' / 'a2pm.json').read_text()) for s in SG[ds]} for ds in DSS}
check('A2PM' in text, 'A2PM written into the text')
check(all(A2_[ds][s]['budget'] == G[ds][s]['budget'] and A2_[ds][s]['n_added']['a2pm'] == sum(G[ds][s]['budget'].values())
          and A2_[ds][s]['n_added']['a2pm_feas'] < A2_[ds][s]['n_added']['a2pm'] for ds in DSS for s in SG[ds]),
      'A2PM: as-published arm at the full budget; feasible arm short')
check(all(abs(A2_[ds][s]['clean'][n]['macro_f1'] - G[ds][s]['clean']['original']['macro_f1']) < 0.005 for ds in DSS for s in SG[ds] for n in ('a2pm', 'a2pm_feas')),
      'A2PM: macro-F1 unchanged')
for tg in ('TON', 'UNSW'):
    check(all(min(float(V[f'{tg}_c_a2pm_exhaustive']), float(V[f'{tg}_c_a2pm_feas_exhaustive'])) > float(V[f'{tg}_c_{m}_exhaustive']) for m in CARMS),
          f'{tg}: both A2PM arms hardened less than every counterfactual / AT arm ("hardened least")')
for b in ('cf_random', 'at_greedy'):
    k = f'TON_c_a2pm_vs_{b}_exhaustive'
    check(V[k + '_nbetter_x'] == '0' and V[k + '_p'] == 'p < 0.001', f'TON: A2PM above {b} in every seed, p < 0.001')
check(V['TON_c_ord_occl_vs_a2pm_exhaustive_ci_excl0'] == 'True' and num('TON_c_ord_occl_vs_a2pm_exhaustive_diff1') > 0, 'TON: occlusion below A2PM')
check(float(V['TON_c_a2pm_feas_exhaustive']) > float(V['TON_c_original_exhaustive']) - 5, 'TON: feasible A2PM gives little protection (< 5 points)')
check(all(V[f'UNSW_c_{n}_vs_original_exhaustive_ci_excl0'] == 'False' for n in ('a2pm', 'a2pm_feas')), 'UNSW: A2PM did not harden at all (CI includes 0)')
check(float(V['TON_a2att_original']) < 5 and int(V['TON_a2_ev_supp_pct']) < 20 and int(V['UNSW_a2_ev_supp_pct']) < 20,
      'A2PM evasions mostly outside the support; its own attack weak')

# mechanism controls (run_xai_guided_mech.py; review round 2026-12-03)
ex = lambda m: float(V[f'TON_c_{m}_exhaustive'])
pr = lambda x, y: f'TON_c_{x}_vs_{y}_exhaustive'
pos = lambda x, y: V[pr(x, y) + '_ci_excl0'] == 'True' and num(pr(x, y) + '_diff1') > 0      # x lower, interval excludes 0
nodiff = lambda x, y: V[pr(x, y) + '_ci_excl0'] == 'False'
MARMS = [m for m in ('cf_random', 'at_greedy', 'a2pm', 'a2pm_feas', 'a2pm_feas_full', 'ord_reverse', 'ord_global', 'ord_occl', 'ord_shap', 'cf_guided',
                     'ord_random', 'top_rand', 'cf_kmatch', 'all_groups', 'cf_random_half', 'ord_shap_half', 'ord_k1', 'rand_k1', 'ord_k2', 'rand_k2')
         if f'TON_c_{m}_exhaustive' in V]
check('ord_random' in MARMS and 'controls_mech_TON' in V['tables'], 'TON mechanism controls present')
check(all(ex('ord_random') <= ex(m) for m in MARMS), 'TON: random order lowest of the ordered/mechanism arms (5.3 "the lowest of the ordered arms")')
check(V[pr('ord_shap', 'ord_random') + '_nbetter_x'] == '0' and V[pr('ord_shap', 'ord_random') + '_nsig_x'] == '0'
      and num(pr('ord_random', 'ord_shap') + '_diff1') > 0, 'TON: SHAP order never beat the random order (abstract)')
FWD = ('ord_shap', 'ord_occl', 'ord_global', 'ord_random')
check(ex('ord_random') == min(ex(m) for m in FWD) and ex('ord_shap') == max(ex(m) for m in FWD),
      'abstract range random..SHAP covers every order except the reversed one')
check(all(float(V[f'TON_c_{m}_exhaustive_s{s}']) < min(float(V[f'TON_c_{b}_exhaustive_s{s}']) for b in ('cf_random', 'at_greedy'))
          for m in FWD for s in range(42, 47)), 'TON: every forward order below both baselines in every seed (contribution 3)')
check(nodiff('cf_kmatch', 'ord_shap') and num(pr('cf_kmatch', 'ord_shap') + '_diff1') >= 0 and V[pr('ord_shap', 'cf_kmatch') + '_nsig_x'] == '0',
      'k-matched random groups at least as low as SHAP, CI includes 0, SHAP never significantly lower in a seed')
check(pos('top_rand', 'cf_random') and pos('ord_shap', 'top_rand'), 'top + random: better than unguided, worse than SHAP order')
check(float(V['TON_c_top_rand_k']) < 2.0, 'top + random keeps counterfactuals small (< 2 groups)')
check(nodiff('ord_shap', 'all_groups'), 'all groups no different from SHAP order')
check(all(int(V['TON_c_ord_reverse_kall']) > int(V[f'TON_c_{m}_kall']) for m in MARMS if f'TON_c_{m}_kall' in V and m not in ('ord_reverse', 'all_groups')),
      'reversed order: all-group share higher than any arm except all groups')
check(pos('all_groups', 'ord_reverse'), 'all groups beat the reversed order (interval excludes 0)')
check(all(int(V['TON_c_ord_random_k1']) < int(V[f'TON_c_{m}_k1']) for m in ('ord_shap', 'ord_occl', 'ord_global', 'ord_shap_same')),
      'random order: fewer single-group evasions than any other order except the reversed one (5.4)')
check(int(V['TON_c_cf_random_k1']) > int(V['TON_c_ord_shap_k1']) and int(V['TON_c_cf_random_kall']) < int(V['TON_c_ord_shap_kall']),
      'unguided: more single-group and fewer all-group counterfactuals than SHAP order')
check(pos('ord_shap_half', 'cf_random_half') and nodiff('ord_shap_half', 'cf_random'), 'half budget: SHAP beats unguided half, matches unguided full')
check(nodiff('a2pm_feas_full', 'a2pm') and pos('cf_random', 'a2pm_feas_full') and int(V['TON_m_a2full_pct']) > 50,
      'A2PM full budget: no better than as published, worse than unguided, > half the budget')
check(V['TON_m_kmatch_maxdiff'] in ('0', '1', '2', '3', '4', '5'), 'k-matched quotas met up to a few records')
# fixed-k arms, FILLED (mech2.json, 2026-12-06; the unfilled mech_k.json arms are no longer quoted)
fill = lambda m: int(V[f'TON_c_{m}_fill'])
_kf = [fill(m) for m in ('ord_k1f', 'rand_k1f', 'ord_k2f', 'rand_k2f')]
check(fill('ord_k1f') == min(_kf) and fill('rand_k2f') == max(_kf) and min(_kf) >= 90, 'filled fixed-k: fill range quoted as min..max, >= 90% (4.1)')
check(pos('rand_k2f', 'rand_k1f') and V[pr('rand_k2f', 'rand_k1f') + '_nbetter_x'] == '5', 'two random groups below one, every seed (5.4)')
check(pos('cf_random', 'rand_k1f') and ex('rand_k1f') - ex('cf_random') < 3, 'one random group: a little more evasion than unguided, interval excludes 0 (5.4)')
check(nodiff('all_groups', 'rand_k2f') and num(pr('all_groups', 'rand_k2f') + '_diff1') > 0, 'all groups below two random groups, CI includes 0 (5.4)')
check(V[pr('ord_k1f', 'rand_k1f') + '_equiv'] == 'True', 'SHAP top group equivalent to one random group (5.4)')
check(pos('rand_k2f', 'ord_k2f'), 'SHAP top two above two random groups, interval excludes 0 (5.4)')
check(ex('rand_k1f') > ex('rand_k2f') > ex('all_groups') and ex('ord_k1f') > ex('ord_k2f'), 'evasion falls with the number of groups (filled arms)')
# same records + exhaustive-attack AT (mech2.json, 2026-12-06)
check(float(V['TON_m2_jacc_cf_shap']) < 0.1 and float(V['TON_m2_jacc_cf_rand']) < 0.1 and float(V['TON_m2_jacc_shap_rand']) > 0.7, 'record overlap: unguided vs ordered small, SHAP vs random large (5.4)')
for m in ('ord_shap_same', 'ord_random_same'):
    check(pos(m, 'cf_random') and V[pr(m, 'cf_random') + '_nbetter_x'] == '5', f'{m}: below unguided in every seed, CI excl 0 (5.4)')
check(V[pr('ord_shap_same', 'ord_shap') + '_equiv'] == 'True', 'SHAP order on unguided records equivalent to SHAP order (5.4)')
check(pos('at_exh', 'at_exh_min') and V[pr('at_exh', 'at_exh_min') + '_nbetter_x'] == '5', 'exh AT random vs smallest: lower in every seed (5.4)')
check(V[pr('at_exh_min', 'cf_random') + '_equiv'] == 'True', 'exh AT smallest equivalent to unguided (abstract, 5.4)')
check(pos('at_exh', 'ord_shap') and int(V[pr('at_exh', 'ord_shap') + '_nbetter_x']) >= 4, 'exh AT below SHAP order (5.4)')
check(all(V[f'TON_c_at_exh_vs_ord_random_{a}_ci_excl0'] == 'False' for a in ('random', 'greedy', 'interp', 'shap', 'exhaustive')),
      'exh AT not shown to differ from random order under all five attacks (5.4, abstract "as well as")')
check(float(V['TON_c_at_exh_k']) > float(V['TON_c_at_exh_min_k']) and int(V['TON_c_at_exh_k1']) < int(V['TON_c_at_exh_min_k1']), 'exh AT: random candidate larger than smallest')
check(float(V['TON_c_at_exh_f1']) == float(V['TON_c_original_f1']), 'exh AT: no loss of macro-F1')
check(all(ex(m) > ex('at_exh') for m in MARMS + ['ord_random_same', 'ord_shap_same', 'at_exh_min', 'ord_k1f', 'rand_k1f', 'ord_k2f', 'rand_k2f']),
      'exh AT is the lowest arm overall (why 5.3 says "lowest of the ordered arms")')
# XGBoost order + mechanism controls (controls_xgb.json + mech_xgb.json, 2026-12-05)
exx = lambda m: float(V[f'TON_cx_{m}_exhaustive'])
px = lambda x, y: f'TON_cx_{x}_vs_{y}_exhaustive'
posx = lambda x, y: V[px(x, y) + '_ci_excl0'] == 'True' and num(px(x, y) + '_diff1') > 0
nodx = lambda x, y: V[px(x, y) + '_ci_excl0'] == 'False'
check('controls_xgb_TON' in V['tables'] and 'controls_xgb_tests_TON' in V['tables'] and V['TON_cx_nseeds'] == '5', 'XGBoost: 5 seeds, tables present')
_xs = open(PIPE / 'experiments' / 'paper5_xai' / 'run_xai_guided_controls.py', encoding='utf-8').read()
check("n_estimators=200, max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8" in _xs, 'XGBoost hyperparameters as quoted in 4.1')
_MXG = {s: json.loads((RG / T / f'seed{s}' / 'mech_xgb.json').read_text()) for s in range(42, 47)}
_CXG = {s: json.loads((RG / T / f'seed{s}' / 'controls_xgb.json').read_text()) for s in range(42, 47)}
check(all(_MXG[s]['repro'].get('ord_shap_k_equal') for s in _MXG) and all(_MXG[s]['budget'] == _CXG[s]['budget'] and _MXG[s]['test_idx'] == _CXG[s]['test_idx'] for s in _MXG),
      'XGBoost mech: budget, SHAP order and query records reproduce controls_xgb')
check(max(_CXG[s]['n_added']['cf_random'] - n for s in _MXG for n in list(_MXG[s]['n_added'].values()) + list(_CXG[s]['n_added'].values())) <= int(V['TON_c_short_max']),
      'XGBoost: shortfall within the quoted maximum')
check(V['TON_cx_f1_maxdiff'] == '0.000' and float(V['TON_cx_fpr_maxdiff']) <= 0.1, 'XGBoost: macro-F1 unchanged at three decimals, FPR within quoted')
check(posx('ord_shap', 'cf_random'), 'XGBoost: SHAP order below unguided (CI excl 0)')
_XARMS = [m for m in ('cf_random', 'at_greedy', 'ord_shap', 'ord_occl', 'ord_global', 'ord_reverse', 'ord_random', 'top_rand', 'cf_kmatch', 'all_groups', 'cf_guided')]
check(all(exx('ord_random') <= exx(m) for m in _XARMS), 'XGBoost: random order lowest ("did best")')
k = px('ord_random', 'ord_shap')
check(num(k + '_diff1') > 0 and V[k + '_ci_excl0'] == 'False' and V[k + '_diff1'].split('[')[1].startswith('0.0,'),
      'XGBoost: random below SHAP pooled, interval lower end 0.0 ("reaches zero")')
check(int(V[k + '_nbetter_x']) >= 4 and int(V[k + '_nsig_x']) >= 1, 'XGBoost: random below SHAP in most seeds')
check(nodx('cf_kmatch', 'ord_shap') and num(px('cf_kmatch', 'ord_shap') + '_diff1') > 0, 'XGBoost: k-matched below SHAP, CI includes 0')
check(nodx('ord_shap', 'all_groups') and pv(px('ord_shap', 'all_groups') + '_p') > 0.05, 'XGBoost: all groups ~ SHAP')
check(posx('cf_random', 'top_rand') and float(V['TON_cx_top_rand_k']) < 2.0, 'XGBoost: top + random worse than unguided, small k')
for m in ('ord_occl', 'ord_global', 'ord_reverse'):
    check(nodx(m, 'cf_random'), f'XGBoost: {m} no different from unguided (CI incl 0)')
check(posx('ord_shap', 'ord_occl'), 'XGBoost: SHAP below occlusion (CI excl 0)')
check(int(V['TON_cx_ord_global_kall']) < int(V['TON_cx_ord_occl_kall']) < min(int(V['TON_cx_ord_shap_kall']), int(V['TON_cx_ord_random_kall'])),
      'XGBoost: global and occlusion change all groups less often than SHAP and random orders')
# claim rewrite after internal review (2026-12-05): statistics language
check(V['eq_margin'] == '2' and 'equivalence' in text and 'seed-level' in text, 'equivalence margin and seed-level test described (4.4)')
for _p in ('TON_c', 'TON_cx'):
    check(V[f'{_p}_ord_random_vs_ord_shap_exhaustive_nsig_y'] == '0', f'{_p}: SHAP never significantly beat the random order in a seed (abstract)')
    check(float(V[f'{_p}_cf_kmatch_exhaustive']) <= float(V[f'{_p}_ord_shap_exhaustive']), f'{_p}: k-matched random groups at least as low as SHAP (abstract)')
    check(all(float(V[f'{_p}_{m}_exhaustive']) >= float(V[f'{_p}_ord_random_exhaustive']) for m in ('ord_shap', 'ord_occl', 'ord_global', 'ord_reverse', 'cf_kmatch', 'all_groups', 'top_rand')),
          f'{_p}: random order did best (abstract: "with both models")')
check(all(float(V[f'TON_c_{m}_exhaustive']) <= float(V['TON_c_ord_shap_exhaustive']) for m in ('ord_occl', 'ord_global', 'ord_random')),
      'RF: no order without an explainer hardened less than SHAP (5.3)')
check(all(V[f'TON_c_{m}_vs_ord_shap_exhaustive_equiv'] == 'False' for m in ('ord_occl', 'ord_global', 'ord_random')), 'RF: no pair equivalent within 2 points (5.3)')
check(V['TON_c_ord_random_vs_ord_shap_exhaustive_nbetter_x'] == '5' and pv('TON_c_ord_random_vs_ord_shap_exhaustive_pseed') > 0.05,
      'RF: random lower in 5 of 5 seeds, seed-level test weaker (n.s.)')
check(abs(float(V['TON_c_size_rho'].replace('−', '-'))) < 0.5 and pv('TON_c_size_rho_p') > 0.05, 'RF: size correlates only weakly with evasion (5.4)')
check(abs(float(V['TON_cx_size_rho'].replace('−', '-'))) > abs(float(V['TON_c_size_rho'].replace('−', '-'))), 'XGB: size correlates more strongly than for the RF (5.5)')
check(pos('ord_random', 'all_groups') or num(pr('ord_random', 'all_groups') + '_diff1') > 0, 'RF: all groups evaded more than the random order (5.4)')
check(pos('top_rand', 'cf_random') and abs(float(V['TON_c_top_rand_k']) - float(V['TON_c_cf_random_k'])) < 0.2, 'RF: top+random beat unguided at almost the same size (5.4)')
check(float(V['TON_cx_ord_reverse_k']) == max(float(V[f'TON_cx_{m}_k']) for m in ('cf_random', 'ord_shap', 'ord_occl', 'ord_global', 'ord_random', 'ord_reverse', 'top_rand', 'cf_kmatch', 'cf_guided')),
      'XGB: reversed order changed the most groups (excluding all groups) (5.5)')
# UNSW half budget and A2PM full budget (mech.json, 2026-12-04)
pu = lambda x, y: f'UNSW_c_{x}_vs_{y}_exhaustive'
check(V[pu('ord_shap_half', 'cf_random_half') + '_ci_excl0'] == 'False' and pv(pu('ord_shap_half', 'cf_random_half') + '_p') > 0.05,
      'UNSW half budget: SHAP order ~ unguided ("evaded alike")')
check(V[pu('a2pm_feas_full', 'original') + '_ci_excl0'] == 'False' and pv(pu('a2pm_feas_full', 'original') + '_p') > 0.05,
      'UNSW A2PM full budget: no protection ("did not protect at all")')
check(all(float(V['UNSW_c_a2pm_feas_full_exhaustive']) > float(V[f'UNSW_c_{m}_exhaustive']) for m in CARMS), 'UNSW: A2PM full budget also hardened least')
check(int(V['UNSW_m_a2full_pct']) < 20 and int(V['TON_m_a2full_pct']) < 100, 'A2PM full budget fill shares as quoted (UNSW small)')
# SHAP background stability (bgcheck.json, TON seed 42)
_bg = json.loads((RG / T / 'seed42' / 'bgcheck.json').read_text())['agree']
check(all(v['top1'] > 0.99 and v['same'] > 0.85 for v in _bg.values()), 'SHAP background: top group > 99%, full order > 85% agreement ("stable")')

words = len(re.findall(r'\w+', text.split('## References')[0]))
print(f'\n{len(fails)} failures; ~{words} words before references')
sys.exit(len(fails))
