"""Ablation summary table (Section 5.7, added 2026-12-02 at the user's request).

Every row removes or changes one component of the evaluation protocol or of a defence and reports the
result with and without it. All numbers are existing values (V keys); nothing is recomputed here, so the
table stays consistent with the text. A cell is '–' when a run does not exist for that dataset; a dataset
column with no value at all is dropped.

Usage: compute_values.py ends with  T['ablsum'] = ablsum.build(V, DSS)
Test:  python ablsum.py values_ton.json
"""

DSN = {'TON_IoT': 'TON-IoT', 'UNSW_NB15': 'UNSW-NB15', 'CICIDS2017_P2': 'CIC-IDS2017'}
VOL = {'UNSW_NB15': '_volume'}          # main UNSW-NB15 metric: volume and timing actions only


def num(v):
    """'34.8%', '−9.9 pp', '+2.8 pp' -> float in percentage points"""
    return float(str(v).replace('%', '').replace('pp', '').replace('−', '-').replace('+', '').strip())


def build(V, dss):
    def arrow(ds, a, b):
        x, y = V.get(a.format(ds=ds, v=VOL.get(ds, ''))), V.get(b.format(ds=ds, v=VOL.get(ds, '')))
        if x is None or y is None:
            return '–'
        d = num(y) - num(x)
        return f'{x} → {y} ({"+" if d >= 0 else "−"}{abs(d):.1f})'   # desk review 2026-12-06: change in pp in every cell

    # (group, component: baseline → variant, model, key baseline, key variant, where); measure from MEAS below
    R = [
        ('Evaluation', 'Action space → full feature-space ball (ε = 0.01)', 'CNN',
         '{ds}_cnn_none_realistic_vol_r2seeds', '{ds}_cnn_none_fs_strongest_e0.01', '5.2'),
        ('Evaluation', 'Action space → full feature-space ball (ε = 0.01)', 'GBDT',
         '{ds}_gb_none_realistic_vol_r2seeds', '{ds}_gb_none_fs_strongest_e0.01', '5.2'),
        ('Evaluation', 'Derived features recomputed → set independently', 'CNN',
         '{ds}_cnn_none_realistic_vol_r2seeds', '{ds}_cnn_none_relax_union_b0.5', '5.2'),
        ('Evaluation', 'Derived features recomputed → set independently', 'RF',
         '{ds}_rf_none_realistic_vol_r2seeds', '{ds}_rf_none_relax_union_b0.5', '5.2'),
        ('Evaluation', 'Budget floors → budget proportional to the flow', 'CNN',
         '{ds}_cnn_none_bb_volume_b0.5', '{ds}_cnn_none_bb_volume_b0.5_floor0.0', '5.3'),
        ('Evaluation', 'Budget floors → budget proportional to the flow', 'GBDT',
         '{ds}_gb_none_bb_volume_b0.5', '{ds}_gb_none_bb_volume_b0.5_floor0.0', '5.3'),
        ('Evaluation', 'Search → exact evaluation', 'GBDT',
         'EX_{ds}_gb_none_search', 'EX_{ds}_gb_none_exact', '5.3'),
        ('Evaluation', 'AT-threat minus undefended CNN: own threshold (ASR) → matched rule and FPR (missed or evaded)', 'CNN',
         '{ds}_cnn_at_threat_d_strongest{v}_b0.5', '{ds}_cnn_at_threat_prim', '5.4'),
        ('Evaluation', 'Silent destination → one reply per added packet', 'CNN',
         '{ds}_cnn_none_reply_grid', '{ds}_cnn_none_reply_reply', '5.5'),
        ('Evaluation', 'Silent destination → one reply per added packet', 'GBDT',
         '{ds}_gb_none_reply_grid', '{ds}_gb_none_reply_reply', '5.5'),
        ('Evaluation', 'TTL features kept → removed', 'CNN',
         '{ds}_cnn_none_strongest_volume_b0.5_s3', '{ds}_cnn_none_nottl_strongest_volume_b0.5', '5.6'),
        ('Evaluation', 'TTL features kept → removed', 'RF',
         '{ds}_rf_none_strongest_volume_b0.5_s3', '{ds}_rf_none_nottl_strongest_b0.5', '5.6'),
        ('Defence', 'Standard training → training loop with real attack records (clean loop)', 'CNN',
         '{ds}_cnn_none_strongest{v}_b0.5', '{ds}_cnn_clean_loop_strongest{v}_b0.5', '5.4'),
        ('Defence', 'Clean loop → adding ε-ball examples (AT-all)', 'CNN',
         '{ds}_cnn_clean_loop_strongest{v}_b0.5', '{ds}_cnn_at_all_strongest{v}_b0.5', '5.4'),
        ('Defence', 'Clean loop → adding action-space examples (AT-threat)', 'CNN',
         '{ds}_cnn_clean_loop_strongest{v}_b0.5', '{ds}_cnn_at_threat_strongest{v}_b0.5', '5.4'),
        ('Defence', 'AT-all trained with ε-PGD → with BPDA PGD', 'CNN',
         '{ds}_cnn_at_all_strongest{v}_b0.5', '{ds}_cnn_at_all_bpda_strongest{v}_b0.5', 'S12'),
        ('Defence', 'AT-threat inner search from random points → from box corners (matched FPR)', 'CNN',
         '{ds}_cnn_at_threat_op_matched_e2e{v}', '{ds}_cnn_at_threat_cs_op_matched_e2e{v}', 'S16'),
        ('Defence', 'Augmentation with all actions → without delays', 'GBDT',
         '{ds}_gb_augment_strongest{v}_b0.5', '{ds}_gb_augment_nodelay_strongest{v}_b0.5', '5.5'),
        ('Defence', 'Augmentation with all actions → without byte padding', 'RF',
         '{ds}_rf_augment_strongest{v}_b0.5', '{ds}_rf_augment_nobytes_strongest{v}_b0.5', 'S13'),
        ('Defence', 'One augmentation round → two', 'GBDT',
         '{ds}_gb_augment_strongest{v}_b0.5', '{ds}_gb_augment2_strongest{v}_b0.5', '5.5'),
    ]
    def meas(a):
        if '_op_matched_e2e' in a:
            return 'Missed or evaded'
        if '_d_strongest' in a:
            return 'Difference, pp'
        if '_bb_volume' in a or '_reply_grid' in a:
            return 'ASR, grid'
        return 'ASR'
    cells = [[arrow(ds, a, b) for ds in dss] for _, _, _, a, b, _ in R]
    keep = [j for j, ds in enumerate(dss) if any(c[j] != '–' for c in cells)]
    head = ['Part', 'Baseline → variant', 'Model', 'Measure'] + [DSN[dss[j]] for j in keep] + ['Section']
    rows, last = [head], None
    for (grp, comp, model, a, _, where), c in zip(R, cells):
        if all(c[j] == '–' for j in keep):
            continue
        rows.append([grp if grp != last else '', comp, model, meas(a)] + [c[j] for j in keep]
                    + [f'Table {where}' if where.startswith('S') else where])
        last = grp
    return '\n'.join(['| ' + ' | '.join(r) + ' |' for r in rows[:1]] + ['|' + '---|' * len(head)]
                     + ['| ' + ' | '.join(r) + ' |' for r in rows[1:]])


if __name__ == '__main__':
    import json, sys
    V = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'values.json', encoding='utf-8'))
    print(build(V, ('TON_IoT', 'UNSW_NB15', 'CICIDS2017_P2')))
