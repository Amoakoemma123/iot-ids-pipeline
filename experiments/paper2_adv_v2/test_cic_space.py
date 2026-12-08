"""Checks of the CIC-IDS2017 feature map (run from `Papers pipeline/`):
  1. zero actions reproduce the min-max scaled test features (max abs error);
  2. numpy and TensorFlow paths agree on random actions;
  3. a synthetic flow with a known packet list: the map equals a direct CICFlowMeter-style recomputation from the
     modified packet list (lengths exact; flow IAT checked where the gap assignment is known).
  4. monotonic sanity: padding raises Total Length of Fwd Packets by exactly s*n, no NaN/inf on the attack set.
python -m experiments.paper2_adv_v2.test_cic_space
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.paper2_adv_v2 import cic_space as C   # noqa: E402


def stats(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return 0, 0, 0, 0
    return x.mean(), (x.std(ddof=1) if len(x) > 1 else 0.0), x.max(), x.min()


def synthetic():
    # packets: (time us, direction f/b, payload, header)
    pk = [(0, 'f', 0, 40), (100, 'b', 0, 40), (150, 'f', 300, 32), (400, 'b', 1000, 32), (900, 'f', 200, 32), (1000, 'b', 500, 32)]
    def record(pk):
        f = [p for p in pk if p[1] == 'f']; b = [p for p in pk if p[1] == 'b']
        t = [p[0] for p in pk]; ft = [p[0] for p in f]
        fl = [p[2] for p in f]; bl = [p[2] for p in b]
        allv = [p[2] for p in pk] + [f[0][2]]             # first forward packet counted twice
        fi = np.diff(ft); gi = np.diff(t)
        r = {'Flow Duration': t[-1] - t[0], 'Total Fwd Packets': len(f), 'Total Backward Packets': len(b),
             'Total Length of Fwd Packets': sum(fl), 'Total Length of Bwd Packets': sum(bl),
             'Fwd Header Length': sum(p[3] for p in f), 'act_data_pkt_fwd': sum(1 for x in fl if x > 0)}
        r['Fwd Packet Length Mean'], r['Fwd Packet Length Std'], r['Fwd Packet Length Max'], r['Fwd Packet Length Min'] = stats(fl)
        r['Bwd Packet Length Mean'], r['Bwd Packet Length Std'], r['Bwd Packet Length Max'], r['Bwd Packet Length Min'] = stats(bl)
        r['Flow IAT Mean'], r['Flow IAT Std'], r['Flow IAT Max'], r['Flow IAT Min'] = stats(gi)
        r['Fwd IAT Mean'], r['Fwd IAT Std'], r['Fwd IAT Max'], r['Fwd IAT Min'] = stats(fi)
        r['Fwd IAT Total'] = ft[-1] - ft[0]
        m, sd, _, _ = stats(allv)
        r['Packet Length Mean'], r['Packet Length Std'], r['Packet Length Variance'] = m, sd, sd * sd
        r['Average Packet Size'] = sum(allv) / len(pk)
        r['Max Packet Length'], r['Min Packet Length'] = max(p[2] for p in pk), min(p[2] for p in pk)
        r['Flow Bytes/s'] = (sum(fl) + sum(bl)) / r['Flow Duration'] * 1e6
        r['Flow Packets/s'] = len(pk) / r['Flow Duration'] * 1e6
        r['Fwd Packets/s'] = len(f) / r['Flow Duration'] * 1e6
        r['Bwd Packets/s'] = len(b) / r['Flow Duration'] * 1e6
        r['Down/Up Ratio'] = np.floor(len(b) / len(f))
        r['Avg Fwd Segment Size'] = r['Fwd Packet Length Mean']
        r['Subflow Fwd Packets'], r['Subflow Fwd Bytes'] = len(f), sum(fl)
        return r
    r0 = record(pk)
    # actions: pad 30 B (10 per fwd packet), 2 added packets, 0 delay -> packets appended after the end at mean fwd gap
    s, ap = 10.0, 2
    mu = r0['Fwd IAT Mean']
    pk2 = [(t, d, l + (s if d == 'f' else 0), h) for t, d, l, h in pk]
    m2 = (r0['Total Length of Fwd Packets'] + s * 3) / 3
    h = r0['Fwd Header Length'] / 3
    t_end = pk[-1][0]
    pk2 += [(t_end + mu * (i + 1), 'f', m2, h) for i in range(ap)]
    r1 = record(pk2)
    v = {k: np.array([float(x)]) for k, x in r0.items()}
    v['_obs'] = {k: np.array([float(r0[k])]) for k in C.CHANGED}
    out = C.apply(v, np.array([[s * 3, ap, 0.0]]))
    # Fwd IAT: the map appends gaps of length mu after the LAST FORWARD packet; here they follow the flow end, so the first
    # added forward gap is (t_end - last fwd) + mu. Compare fwd IAT on a variant where the flow ends with a forward packet.
    skip = {'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min', 'Fwd IAT Total'}
    bad = {k: (float(out[k][0]), r1[k]) for k in out if k not in skip and abs(out[k][0] - r1[k]) > 1e-6 * max(1, abs(r1[k]))}
    print('synthetic (pad + packets): mismatches', bad if bad else 'none', f'({len(out) - len(skip)} features)')
    # delay only, flow without backward packets (every flow gap precedes a forward packet -> exact)
    pkf = [(0, 'f', 100, 32), (200, 'f', 50, 32), (700, 'f', 400, 32), (800, 'f', 0, 32)]
    r0 = record(pkf); ad = 300.0; dl = ad / 3
    pkd = [(t + dl * i, d, l, hh) for i, (t, d, l, hh) in enumerate(pkf)]
    r1 = record(pkd)
    v = {k: np.array([float(x)]) for k, x in r0.items()}
    v['_obs'] = {k: np.array([float(r0[k])]) for k in C.CHANGED}
    out = C.apply(v, np.array([[0.0, 0.0, ad]]))
    bad = {k: (float(out[k][0]), r1[k]) for k in out if abs(out[k][0] - r1[k]) > 1e-6 * max(1, abs(r1[k]))}
    print('synthetic (delay, forward-only flow): mismatches', bad if bad else 'none')


def real():
    from experiments.paper6_multimodal import run_p6_v2 as P6
    from experiments.paper2_adv_v2 import run_adv_v3 as V3
    import tensorflow as tf
    D = P6.load('CICIDS2017_P2', keep_raw=True)
    sp = V3.Space(D)
    R = D['raw']['Rte'].astype(np.float64)
    MM0 = sp.minmax(sp.selected(R, np.zeros((len(R), 3))))
    print('zero-action max abs error (min-max scale), all test flows:', float(np.abs(MM0 - D['Xte']).max()))
    rng = np.random.default_rng(0)
    idx = rng.choice(len(R), 4000, replace=False)
    cap = sp.caps(R[idx], 0.5)
    A = rng.random((len(idx), 3)) * cap
    Sn = sp.selected(R[idx], A)
    St = sp.selected(R[idx], tf.constant(A), xp=tf).numpy()
    print('numpy vs TF max rel diff:', float(np.max(np.abs(Sn - St) / np.maximum(np.abs(Sn), 1.0))),
          ' max abs diff on the min-max scale:', float(np.abs(sp.minmax(Sn) - sp.minmax(St)).max()))
    print('non-finite after actions:', int((~np.isfinite(Sn)).sum()))
    j = sp.sel.index('Total Length of Fwd Packets')
    s = C.padding_per_packet({k: R[idx, sp.cic_raw[k]] for k in C.COLS}, A[:, 0])
    pad_only = sp.selected(R[idx], np.c_[A[:, 0], np.zeros((len(idx), 2))])
    print('padding adds s*n exactly:', bool(np.allclose(pad_only[:, j] - R[idx, sp.names.index('Total Length of Fwd Packets')],
                                                      s * R[idx, sp.names.index('Total Fwd Packets')])))
    print('share of flows with no padding room (max payload >= MSS):', float((s == 0).mean()))
    mm = sp.minmax(Sn)
    print('share of perturbed values outside the training min-max range [0,1]:', float(((mm < -1e-6) | (mm > 1 + 1e-6)).mean()))


if __name__ == '__main__':
    synthetic()
    if '--synthetic' not in sys.argv:
        real()
