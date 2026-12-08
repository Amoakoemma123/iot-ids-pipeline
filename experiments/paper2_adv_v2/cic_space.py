"""Problem-space feature map for CIC-IDS2017 (CICFlowMeter features), Paper 2 third dataset.

Attacker actions per flow (same three as TON_IoT): a_b padding bytes, a_p added forward packets, a_d added delay (us).
Only the forward (attacker -> victim) direction is changed; destination responses, ports, flags, the TCP handshake
fields (Init_Win_bytes_*, min_seg_size_forward) and the backward-direction statistics are kept.

Realisation (every recomputed feature follows from it; stated in the paper):
  padding  - spread evenly over the flow's n forward packets: each payload grows by s = a_b / n, limited so that the
             largest forward payload stays <= 1460 B (MSS); flows whose largest payload already exceeds 1460 get s = 0.
             A shift leaves the forward length std unchanged and moves mean / max / min by s.
  packets  - a_p packets, each with payload = the (padded) forward mean and header = the flow's mean forward header,
             appended after the end of the flow at the flow's mean forward inter-arrival time (1 ms if it has none);
             they leave the forward mean / max / min unchanged and add a_p gaps of that length.
  delay    - a_d split equally over the forward gaps (after the added packets); needs >= 2 forward packets.
             Forward IAT: every gap + delta.  Flow IAT: the forward-preceding gaps get + delta; for old gaps the
             second moment uses the expectation over which gaps precede a forward packet, the flow-IAT max is
             assumed to precede a forward packet when the flow has >= 2 forward packets, the min only when the flow has
             no backward packets.
  Combined packet-length statistics: CICFlowMeter counts the first forward packet twice (checked on the file:
  mean = (F + B + x) / (N + 1) with x the first forward payload, sample variance over N + 1 values, Average Packet
  Size = (F + B + x) / N); x is recovered per record and shifted by s.
  Active / Idle statistics are kept (they change only when a gap crosses the 5 s activity timeout; disclosed).
Every feature is updated as observed + (formula after the actions - formula before), so zero actions reproduce the
record exactly, and records where CICFlowMeter's own value departs from the formula keep their offset.
"""
import numpy as np

MSS = 1460.0
GAP0 = 1000.0          # us, gap for added packets when the flow has no forward gap
DUR_FLOOR = 1e6        # us, budget floor for the delay action (= 1 s as on TON_IoT)

# raw columns read by the map
COLS = ['Flow Duration', 'Total Fwd Packets', 'Total Backward Packets', 'Total Length of Fwd Packets',
        'Total Length of Bwd Packets', 'Fwd Packet Length Max', 'Fwd Packet Length Min', 'Fwd Packet Length Mean',
        'Fwd Packet Length Std', 'Bwd Packet Length Max', 'Bwd Packet Length Min', 'Bwd Packet Length Mean',
        'Bwd Packet Length Std', 'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min', 'Fwd IAT Total',
        'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min', 'Fwd Header Length', 'Packet Length Mean',
        'act_data_pkt_fwd']

# features the map recomputes (everything else is immutable)
CHANGED = ['Flow Duration', 'Total Fwd Packets', 'Total Length of Fwd Packets', 'Fwd Packet Length Max',
           'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Fwd Packet Length Std', 'Flow Bytes/s', 'Flow Packets/s',
           'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min', 'Fwd IAT Total', 'Fwd IAT Mean',
           'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min', 'Fwd Header Length', 'Fwd Packets/s', 'Bwd Packets/s',
           'Min Packet Length', 'Max Packet Length', 'Packet Length Mean', 'Packet Length Std', 'Packet Length Variance',
           'Down/Up Ratio', 'Average Packet Size', 'Avg Fwd Segment Size', 'Subflow Fwd Packets', 'Subflow Fwd Bytes',
           'act_data_pkt_fwd']


def _ops(xp):
    if xp is np:
        return np, np.maximum, np.minimum, np.where, np.sqrt, np.floor
    import tensorflow as tf
    return tf, tf.maximum, tf.minimum, tf.where, tf.sqrt, tf.floor


def formulas(v, s, ap, ad, xp=np):
    """feature values of the modified flow from raw state v (dict of columns) and actions (s per-packet padding, ap, ad)."""
    _, mx, mn, wh, sq, fl = _ops(xp)
    z = 0 * ad
    nf, nb, F, B, d = v['Total Fwd Packets'], v['Total Backward Packets'], v['Total Length of Fwd Packets'], \
        v['Total Length of Bwd Packets'], v['Flow Duration']
    N = nf + nb
    fmax, fmin, fstd = v['Fwd Packet Length Max'], v['Fwd Packet Length Min'], v['Fwd Packet Length Std']
    bmax, bmin, bmean, bstd = v['Bwd Packet Length Max'], v['Bwd Packet Length Min'], v['Bwd Packet Length Mean'], \
        v['Bwd Packet Length Std']
    fmean = F / mx(nf, 1.0)
    # --- lengths
    nf2 = nf + ap
    F_pad = F + s * nf
    m2 = F_pad / mx(nf, 1.0)                                   # padded forward mean = payload of added packets
    F2 = F_pad + ap * m2
    ssd = fstd * fstd * mx(nf - 1.0, z)                        # forward sum of squared deviations (shift-invariant)
    fstd2 = wh(nf2 > 1, sq(mx(ssd, z) / mx(nf2 - 1.0, 1.0)), z)
    out = {'Total Fwd Packets': nf2, 'Subflow Fwd Packets': nf2, 'Total Length of Fwd Packets': F2,
           'Subflow Fwd Bytes': F2, 'Fwd Packet Length Mean': m2, 'Avg Fwd Segment Size': m2,
           'Fwd Packet Length Max': fmax + s, 'Fwd Packet Length Min': fmin + s, 'Fwd Packet Length Std': fstd2}
    out['Max Packet Length'] = wh(nb > 0, mx(fmax + s, bmax), fmax + s)
    out['Min Packet Length'] = wh(nb > 0, mn(fmin + s, bmin), fmin + s)
    # combined statistics with the duplicated first forward packet x
    x = v['Packet Length Mean'] * (N + 1.0) - (F + B)
    x2 = x + s
    # sums of squares about the unmodified combined mean m0 (numerically stable)
    m0 = (F + B + x) / (N + 1.0)
    ssb = bstd * bstd * mx(nb - 1.0, z)
    ss0 = ssd + nf * (fmean + s - m0) ** 2 + ssb + nb * (bmean - m0) ** 2 + (x2 - m0) ** 2 + ap * (m2 - m0) ** 2
    N2 = nf2 + nb
    M2 = N2 + 1.0
    tot2 = F2 + B + x2
    mean2 = tot2 / M2
    var2 = mx((ss0 - M2 * (mean2 - m0) ** 2) / mx(M2 - 1.0, 1.0), z)
    out.update({'Packet Length Mean': mean2, 'Packet Length Variance': var2, 'Packet Length Std': sq(var2 + 1e-12) * wh(var2 > 0, 1.0 + z, z),
                'Average Packet Size': tot2 / mx(N2, 1.0), 'Down/Up Ratio': fl(nb / mx(nf2, 1.0))})
    # --- header / data packets
    h = v['Fwd Header Length'] / mx(nf, 1.0)
    out['Fwd Header Length'] = v['Fwd Header Length'] + ap * h
    act = v['act_data_pkt_fwd']
    out['act_data_pkt_fwd'] = wh(s > 0, nf, act) + wh(m2 > 0, ap, z)
    # --- timing
    G = nf - 1.0                                                 # old forward gaps
    mu = wh((G > 0) & (v['Fwd IAT Mean'] > 0), v['Fwd IAT Mean'], GAP0 + z)
    G2 = nf2 - 1.0
    delta = wh(G2 > 0, ad / mx(G2, 1.0), z)
    T2 = v['Fwd IAT Total'] + ap * mu + delta * mx(G2, z)
    fsd = v['Fwd IAT Std']
    fm0 = v['Fwd IAT Mean']                                       # squares about the old forward-gap mean
    q1 = fsd * fsd * mx(G - 1.0, z) + mx(G, z) * delta * delta + ap * (mu + delta - fm0) ** 2
    fmean2 = T2 / mx(G2, 1.0)
    fvar2 = mx((q1 - mx(G2, z) * (fmean2 - fm0) ** 2) / mx(G2 - 1.0, 1.0), z)
    out.update({'Fwd IAT Total': T2, 'Fwd IAT Mean': wh(G2 > 0, fmean2, z),
                'Fwd IAT Std': wh(G2 > 1, sq(fvar2 + 1e-12) * wh(fvar2 > 0, 1.0 + z, z), z),
                'Fwd IAT Max': wh(G2 > 0, wh(G > 0, mx(v['Fwd IAT Max'], wh(ap > 0, mu, v['Fwd IAT Max'])), mu) + delta, z),
                'Fwd IAT Min': wh(G2 > 0, wh(G > 0, mn(v['Fwd IAT Min'], wh(ap > 0, mu, v['Fwd IAT Min'])), mu) + delta, z)})
    # flow gaps
    Gf = N - 1.0
    d2 = d + ap * mu + delta * mx(G2, z)
    s2 = v['Flow IAT Mean'] * mx(Gf, z)
    gm0 = v['Flow IAT Mean']
    # squares about the old flow-gap mean; old gaps preceding a forward packet (G of Gf) get + delta: in expectation over
    # which gaps they are, the cross term 2 delta sum(g - gm0) vanishes
    q2 = v['Flow IAT Std'] ** 2 * mx(Gf - 1.0, z) + mx(G, z) * delta * delta + ap * (mu + delta - gm0) ** 2
    Gf2 = Gf + ap
    fl_mean2 = (s2 + delta * mx(G, z) + ap * (mu + delta)) / mx(Gf2, 1.0)
    fl_var2 = mx((q2 - Gf2 * (fl_mean2 - gm0) ** 2) / mx(Gf2 - 1.0, 1.0), z)
    old_max = v['Flow IAT Max'] + wh(G > 0, delta, z)
    old_min = v['Flow IAT Min'] + wh(nb > 0, z, delta)
    new_gap = mu + delta
    out.update({'Flow Duration': d2, 'Flow IAT Mean': wh(Gf2 > 0, fl_mean2, z),
                'Flow IAT Std': wh(Gf2 > 1, sq(fl_var2 + 1e-12) * wh(fl_var2 > 0, 1.0 + z, z), z),
                'Flow IAT Max': wh(Gf > 0, wh(ap > 0, mx(old_max, new_gap), old_max), new_gap),
                'Flow IAT Min': wh(Gf > 0, wh(ap > 0, mn(old_min, new_gap), old_min), new_gap)})
    # rates (per second; duration in microseconds)
    dd = mx(d2, 1e-9)
    out.update({'Flow Bytes/s': (F2 + B) / dd * 1e6, 'Flow Packets/s': N2 / dd * 1e6,
                'Fwd Packets/s': nf2 / dd * 1e6, 'Bwd Packets/s': nb / dd * 1e6})
    return out


def padding_per_packet(v, ab, xp=np):
    """per-packet padding s from the requested padding a_b, limited by the MSS"""
    _, mx, mn, wh, _, _ = _ops(xp)
    nf = mx(v['Total Fwd Packets'], 1.0)
    room = mx(MSS - v['Fwd Packet Length Max'], 0 * ab)
    return mn(ab / nf, room)


def apply(v, A, xp=np):
    """observed + (formula(after) - formula(before)) for every changed feature; rate features of zero-duration
    flows (undefined before) take the formula value once the flow has a duration."""
    _, mx, mn, wh, _, _ = _ops(xp)
    ab, ap, ad = A[:, 0], A[:, 1], A[:, 2]
    z = 0 * ad
    nf = v['Total Fwd Packets']
    ad = wh(nf + ap >= 2, ad, z)                      # a delay needs >= 2 forward packets
    s = padding_per_packet(v, ab, xp)
    new = formulas(v, s, ap, ad, xp)
    old = formulas(v, z, z, z, xp)
    res = {}
    rates = ('Flow Bytes/s', 'Flow Packets/s', 'Fwd Packets/s', 'Bwd Packets/s')
    d0 = v['Flow Duration'] > 0
    for k in CHANGED:
        if k not in v['_obs']:
            continue
        o = v['_obs'][k]
        r = o + (new[k] - old[k])
        if k in rates:
            r = wh(d0, r, wh(new['Flow Duration'] > 0, new[k], o))
        res[k] = r
    return res
