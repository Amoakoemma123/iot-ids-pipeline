"""Dataset-level values for CIC-IDS2017 (independent of the attack runs) -> cic_data_values.json, merged into values.json
by compute_values.py. Run with the pipeline env:  ids_env/Scripts/python.exe cic_data_values.py"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PIPE = HERE.parents[1] / 'Papers pipeline'
sys.path.insert(0, str(PIPE))


def pct(x):
    return f'{100 * x:.1f}%'


def main():
    prep = json.loads((PIPE / 'dataset3' / 'cicids2017_p2.json').read_text())
    info = json.loads((PIPE / 'experiments' / 'baseline' / 'results' / 'CICIDS2017_P2' / 'pipeline_info.json').read_text())
    from experiments.paper2_adv_v2 import cic_space as C
    V = {'CIC_n_dup': f"{prep['duplicates_removed']:,}", 'CIC_n_rows': f"{prep['rows_out']:,}",
         'CIC_n_classes': str(len(prep['out_counts'])),
         'CICIDS2017_P2_n_feat': str(len(info['selected'])),
         'CICIDS2017_P2_n_mutable': str(sum(n in info['selected'] for n in C.CHANGED))}
    d = pd.read_parquet(PIPE / 'dataset3' / 'cicids2017_p2.parquet').replace([np.inf, -np.inf], np.nan).dropna()
    nf, nb = d['Total Fwd Packets'], d['Total Backward Packets']
    F, B, N = d['Total Length of Fwd Packets'], d['Total Length of Bwd Packets'], nf + nb
    x = d['Packet Length Mean'] * (N + 1) - (F + B)
    tol = 1e-6 * np.maximum(1, x.abs()) + 1e-3
    inside = (x >= d['Fwd Packet Length Min'] - tol) & (x <= d['Fwd Packet Length Max'] + tol)
    V['CIC_quirk_n_bad'] = f'{int((~inside).sum()):,}'
    V['CIC_n_rows_finite'] = f'{len(d):,}'
    sf, sb = d['Fwd Packet Length Std'], d['Bwd Packet Length Std']
    mf, mb = d['Fwd Packet Length Mean'], d['Bwd Packet Length Mean']
    ss = sf ** 2 * (nf - 1) + nf * mf ** 2 + sb ** 2 * (nb - 1).clip(lower=0) + nb * mb ** 2 + x ** 2
    M = N + 1
    var = (ss - M * ((F + B + x) / M) ** 2) / (M - 1)
    ok = (d['Packet Length Variance'] - var).abs() <= 1e-3 * np.maximum(1, d['Packet Length Variance'].abs())
    V['CIC_var_share'] = pct(ok[N >= 3].mean())
    # map checks on the test split (same code path as the attacks)
    from experiments.paper6_multimodal import run_p6_v2 as P6
    from experiments.paper2_adv_v2 import run_adv_v3 as V3
    D = P6.load('CICIDS2017_P2', keep_raw=True)
    sp = V3.Space(D)
    R = D['raw']['Rte'].astype(np.float64)
    err = float(np.abs(sp.minmax(sp.selected(R, np.zeros((len(R), 3)))) - D['Xte']).max())
    V['CIC_map_err'] = f'{err:.0e}'.replace('e-0', '×10⁻').replace('e-', '×10⁻')
    room = np.maximum(C.MSS - R[:, sp.names.index('Fwd Packet Length Max')], 0)
    V['CIC_share_no_room'] = pct((room == 0).mean())
    (HERE / 'cic_data_values.json').write_text(json.dumps(V, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(V, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
