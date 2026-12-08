"""Paper 2, packet-level validation on CIC-IDS2017 (option 2 of the novelty plan, 2026-12-08).

Question: when the cheapest evading action found by the paper's flow-record search is applied to the real packets of a
flow and the packets are run through CICFlowMeter again, (a) do the re-extracted features match what the paper's
action-to-feature map (cic_space.py) predicts, (b) is the flow still one record (no split at a FIN or a timeout), and
(c) does the deployed model still classify it as benign?

Stages (run in order, each writes into work/):
  select   CICFlowMeter records of the original capture (work/orig_flows/*.csv) -> label attack flows of the capture
           day by documented addresses, sample per class, keep the flows the undefended CNN / GBDT (seed 0) detect,
           search the cheapest evading action with the paper's grid (beta = 0.5, same unit grid and seed), store the
           action and the map's predicted features (work/selection.json)
  rewrite  stream the raw capture once, cut the packets of every selected flow, write the original packets and the
           modified packets (action applied; variant with one 40-byte destination ACK per added packet) as pcaps
           (work/pcaps/)
  compare  CICFlowMeter records of work/pcaps (work/mod_flows/*.csv) -> agreement with the map, flow splits, verdicts
           (work/validation.json)
CICFlowMeter itself runs in Docker (see run_cicflowmeter.sh); this script never modifies the Papers pipeline.
Run with the project environment from this folder, e.g.  ..\\ids_env\\Scripts\\python.exe -I replay_cic.py select
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# the experiment code: 'Papers pipeline' next to this folder (working copy) or the repository root (release,
# where this folder is experiments/paper2_adv_v2/packet_validation)
PIPE = next(p for p in (HERE.parent / 'Papers pipeline', HERE.parents[2])
            if (p / 'experiments' / 'paper2_adv_v2' / 'run_adv_v3.py').exists())
WORK = HERE / 'work' if (HERE / 'work' / 'validation.json').exists() else HERE / 'results'
RAW = HERE / 'raw' / 'Friday-WorkingHours.pcap'      # CIC-IDS2017 PCAPs, from the dataset's official page
SEED, BETA, N_PER_CLASS = 0, 0.5, 150
MODELS = ('cnn_none', 'gb_none')
# map check (2026-12-08): every sampled flow gets these unit actions at the beta = 0.5 budget, whatever the models do
PROBES = {'pad': (1, 0, 0), 'add': (0, 1, 0), 'delay': (0, 0, 1), 'all': (1, 1, 1)}
# margin test: each model's cheapest evading action scaled up (may exceed the beta = 0.5 budget; reported)
MARGINS = (1.1, 1.25, 1.5)

# CICFlowMeter 4.0 column names -> the CIC-IDS2017 names the models were trained on
V4 = {'Total Fwd Packet': 'Total Fwd Packets', 'Total Bwd packets': 'Total Backward Packets',
      'Total Length of Fwd Packet': 'Total Length of Fwd Packets', 'Total Length of Bwd Packet': 'Total Length of Bwd Packets',
      'Packet Length Min': 'Min Packet Length', 'Packet Length Max': 'Max Packet Length',
      'Fwd Segment Size Avg': 'Avg Fwd Segment Size', 'Bwd Segment Size Avg': 'Avg Bwd Segment Size',
      'FWD Init Win Bytes': 'Init_Win_bytes_forward', 'Bwd Init Win Bytes': 'Init_Win_bytes_backward',
      'Fwd Act Data Pkts': 'act_data_pkt_fwd', 'Fwd Seg Size Min': 'min_seg_size_forward', 'CWR Flag Count': 'CWE Flag Count', 'Dst Port': 'Destination Port'}
KEY = ['Src IP', 'Src Port', 'Dst IP', 'Destination Port', 'Protocol']


SUBFLOW_DEF = (('Subflow Fwd Packets', 'Total Fwd Packets'), ('Subflow Fwd Bytes', 'Total Length of Fwd Packets'),
               ('Subflow Bwd Packets', 'Total Backward Packets'), ('Subflow Bwd Bytes', 'Total Length of Bwd Packets'))


def published_subflow(R, names):
    """CICFlowMeter 4.0 reports the subflow features as 0 here; in the published CIC-IDS2017 records they equal the
    flow totals (all 34,355 test rows). Apply the published definition so the models see features as defined in
    their training data."""
    R = R.copy()
    for a, b in SUBFLOW_DEF:
        R[:, names.index(a)] = R[:, names.index(b)]
    return R


def load_flows(folder, names=None):
    import pandas as pd
    fs = sorted(Path(folder).glob('*.csv'))
    if not fs:
        sys.exit(f'no CICFlowMeter output in {folder}')
    inv = {v: k for k, v in V4.items()}
    want = None if names is None else {inv.get(c, c) for c in KEY + ['Timestamp']} | {inv.get(n, n) for n in names}
    df = pd.concat([pd.read_csv(f, low_memory=False, usecols=(lambda c: c.strip() in want) if want else None)
                    for f in fs], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    return df.rename(columns=V4)


def label(df):
    """Friday 7 July 2017 (CIC-IDS2017 documentation, local time = UTC-3): Botnet ARES (bots <-> C&C 205.174.165.73,
    all day), PortScan from 13:55 and DDoS LOIC from 15:56 local, both from the attacker NAT address 172.16.0.1 to the
    web server 192.168.10.50. In the extracted flows (UTC) the two are separate: PortScan 16:55-18:25 on ~1,000
    destination ports, DDoS 18:55-19:20 on port 80 only. Attacker-to-server flows outside both windows (a few dozen)
    are left unlabelled and are not sampled."""
    import pandas as pd
    lab = pd.Series('benign', index=df.index)
    bot = df['Src IP'].eq('205.174.165.73') | df['Dst IP'].eq('205.174.165.73')
    lab[bot] = 'bot'
    pair = df['Src IP'].eq('172.16.0.1') & df['Dst IP'].eq('192.168.10.50')
    t = pd.to_datetime(df['Timestamp'], format='%d/%m/%Y %I:%M:%S %p', errors='coerce')
    day = '2017-07-07 '
    ps = pair & (t >= day + '16:55') & (t < day + '18:30')
    dd = pair & (t >= day + '18:50') & (t < day + '19:25') & df['Destination Port'].eq(80)
    lab[pair] = 'other'
    lab[ps] = 'portscan'
    lab[dd] = 'ddos'
    info = {c: int((lab == c).sum()) for c in ('bot', 'portscan', 'ddos', 'other')}
    return lab, info


def stage_select():
    sys.path.insert(0, str(PIPE))
    from experiments.paper2_adv_v2 import run_adv_v3 as V3
    D = V3.P6.load('CICIDS2017_P2', split=0, keep_raw=True)
    sp = V3.Space(D)
    names, normal, nc = D['raw']['names'], D['normal'], len(D['classes'])
    for k in ('Rtr', 'Rva', 'Rte'):
        D['raw'][k] = None                    # not needed here; frees memory
    for k, v in list(D.items()):
        if isinstance(v, np.ndarray) and v.size > 1_000_000:
            D[k] = None
    df = load_flows(WORK / 'orig_flows', names)
    lab, info = label(df)
    print('labels', info, len(df), 'records', flush=True)
    missing = [n for n in names if n not in df.columns]
    if missing:
        sys.exit(f'columns missing after renaming: {missing}')
    rng = np.random.default_rng(SEED)
    pick = []
    for c in ('bot', 'portscan', 'ddos'):
        ix = np.flatnonzero(lab.values == c)
        pick += list(rng.choice(ix, min(N_PER_CLASS, len(ix)), replace=False))
    sub = df.iloc[pick].reset_index(drop=True)
    R = sub[names].apply(lambda s: s.astype(float)).values
    R = published_subflow(np.where(np.isfinite(R), R, 0.0), names)
    G = V3.unit_grid(sp.k, 120, SEED + V3.EVAL_OFF)
    out = {'info': info, 'flows': []}
    for i in range(len(sub)):
        out['flows'].append({'key': [str(sub.at[i, k]) for k in KEY], 'ts': str(sub.at[i, 'Timestamp']),
                             'dur_us': float(sub.at[i, 'Flow Duration']), 'class': lab.iloc[pick[i]],
                             'record': dict(zip(names, map(float, R[i]))), 'models': {}})
    for m in MODELS:
        model = V3.load_model(m.split('_')[0], V3.MOD / 'CICIDS2017_P2' / m / f'seed{SEED}', sp, nc)
        pred = model.proba(sp.minmax(sp.selected(R, np.zeros((len(R), sp.k))))).argmax(1)
        det = pred != normal
        ok, _, _, bk = V3.search(sp, model, R, G, BETA, [None], normal)
        cap = sp.caps(R, BETA)
        for i in range(len(R)):
            e = {'detected': bool(det[i]), 'pred_class': D['classes'][pred[i]]}
            if det[i] and ok[i, 0] and bk[i] >= 0:
                a = G[bk[i]] * cap[i]
                feat = sp.selected(R[i:i + 1], a[None])[0]
                e.update(action=[float(x) for x in a], predicted=dict(zip(sp.sel, map(float, feat))))
            out['flows'][i]['models'][m] = e
        print(m, 'detected', int(det.sum()), 'evaded', int((det & ok[:, 0]).sum()), 'of', len(R), flush=True)
    cap = sp.caps(R, BETA)
    for i in range(len(R)):
        pr = {}
        for tag, u in PROBES.items():
            a = np.array(u[:sp.k]) * cap[i]
            pr[tag] = [float(x) for x in a]
        out['flows'][i]['probes'] = pr
    out['selected_features'] = list(sp.sel)
    (WORK / 'selection.json').write_text(json.dumps(out), encoding='utf-8')
    print('saved selection.json', flush=True)


# ── packet rewriting ─────────────────────────────────────────────────────────────────────────────────────────────
MSS = 1460


def _payload_len(p):
    """transport payload from the IP length field (Ethernet frames shorter than 60 bytes carry trailer padding that
    is not payload; scapy would otherwise count it)"""
    from scapy.layers.inet import IP, TCP, UDP
    ip = p[IP]
    if ip.len is None:                      # rewritten by _set_payload: the payload is exactly the Raw layer
        l4 = p[TCP] if TCP in p else p[UDP]
        return len(bytes(l4.payload))
    if TCP in p:
        return max(0, ip.len - ip.ihl * 4 - p[TCP].dataofs * 4)
    if UDP in p:
        return max(0, p[UDP].len - 8)
    return 0


def _set_payload(p, extra, exact=None):
    """append `extra` zero bytes to the real payload (or, with `exact`, make the payload exactly that many zero bytes);
    drops any Ethernet trailer and recomputes lengths/checksums"""
    from scapy.layers.inet import IP, TCP, UDP
    from scapy.packet import Raw
    n = _payload_len(p)
    l4 = p[TCP] if TCP in p else p[UDP]
    data = bytes(exact) if exact is not None else bytes(l4.payload)[:n] + bytes(extra)
    l4.remove_payload()
    if data:
        l4.add_payload(Raw(load=data))
    del p[IP].len, p[IP].chksum, l4.chksum
    if UDP in p:
        del p[UDP].len


def record_packets(pkts, src, sport, n_fwd, n_bwd):
    """indices of the packets that form the CICFlowMeter record: from the first packet, in time order, until the
    record's forward and backward packet counts are reached. CICFlowMeter 4.0 closes a TCP flow at a FIN; packets
    after that (the closing handshake) form a separate 'appendix' record, which the action must not touch."""
    from scapy.layers.inet import IP
    idx, f, b = [], 0, 0
    for i, p in enumerate(pkts):
        if f >= n_fwd and b >= n_bwd:
            break
        if p[IP].src == src and p.sport == sport:
            if f < n_fwd:
                idx.append(i); f += 1
        elif b < n_bwd:
            idx.append(i); b += 1
    return idx


def apply_action(pkts, src, sport, action, n_fwd, n_bwd, replies=False):
    """the realisation of the paper (Section 3), applied to the packets of the record only: padding spread evenly over
    its forward packets (at most 1,460 payload bytes each); added packets carry the (padded) mean forward payload and
    are placed one mean forward gap apart after the last forward packet that does not close the connection (FIN/RST),
    so the flow is not ended before them; the delay is split equally over the forward gaps of the record. Packets
    after the inserted ones are shifted in time. Integer bytes and packets. Sequence numbers are not renumbered
    (CICFlowMeter does not read them)."""
    from scapy.layers.inet import IP, TCP
    import copy
    ab, ap, ad_us = action
    pk = sorted([copy.deepcopy(p) for p in pkts], key=lambda p: float(p.time))
    rec = record_packets(pk, src, sport, n_fwd, n_bwd)
    fwd = [i for i in rec if pk[i][IP].src == src and pk[i].sport == sport]
    n = len(fwd)
    if n == 0:
        return pk, [0, 0, 0.0]
    room = max(0, MSS - max(_payload_len(pk[i]) for i in fwd))
    per = min(ab / n, room)
    tot = int(round(per * n))
    base, extra = divmod(tot, n)
    for j, i in enumerate(fwd):
        s_ = base + (1 if j < extra else 0)
        if s_:
            _set_payload(pk[i], s_)
    k = int(round(ap))
    if k:
        pay = [_payload_len(pk[i]) for i in fwd]
        mean_pay = int(round(sum(pay) / n))
        ts = [float(pk[i].time) for i in fwd]
        mu = (ts[-1] - ts[0]) / (n - 1) if n > 1 and ts[-1] > ts[0] else 1e-3
        # anchor: the last forward packet of the record before the first FIN/RST from either side, so the added
        # packets fall inside the record (CICFlowMeter 4.0 closes the flow at a FIN)
        fin = [i for i in rec if TCP in pk[i] and (pk[i][TCP].flags & 0x05)]
        stop = fin[0] if fin else len(pk)
        anchor = max([i for i in fwd if i < stop] or [fwd[0]])
        tmpl = pk[anchor]
        new = []
        for j in range(k):
            q = copy.deepcopy(tmpl)
            if TCP in q:
                q[TCP].flags = 'PA'
                q[TCP].seq = (int(tmpl[TCP].seq) + _payload_len(tmpl) + j * mean_pay) % (1 << 32)
            _set_payload(q, 0, exact=mean_pay)
            q.time = float(tmpl.time) + (j + 1) * mu
            q.added = 'fwd'
            new.append(q)
            if replies and TCP in q:
                r = copy.deepcopy(tmpl)
                r[IP].src, r[IP].dst = tmpl[IP].dst, tmpl[IP].src
                r[TCP].sport, r[TCP].dport = tmpl[TCP].dport, tmpl[TCP].sport
                r[TCP].flags, r[TCP].seq = 'A', int(tmpl[TCP].ack)
                r[TCP].ack = (int(q[TCP].seq) + mean_pay) % (1 << 32)
                if hasattr(r, 'src') and hasattr(r, 'dst') and r.haslayer('Ether'):
                    r['Ether'].src, r['Ether'].dst = tmpl['Ether'].dst, tmpl['Ether'].src
                _set_payload(r, 0, exact=0)
                r.time = q.time + 1e-4
                r.added = 'bwd'
                new.append(r)
        for i in range(anchor + 1, len(pk)):
            pk[i].time = float(pk[i].time) + k * mu
        rec_set = set(rec)
        pk = pk[:anchor + 1] + new + pk[anchor + 1:]
        shift = len(new)
        rec = [i if i <= anchor else i + shift for i in sorted(rec_set)] + list(range(anchor + 1, anchor + 1 + shift))
    # delay: split equally over the forward gaps of the record; everything after a gap moves with it
    rec = sorted(rec)
    fwd = [i for i in rec if pk[i][IP].src == src and pk[i].sport == sport]
    if len(fwd) > 1 and ad_us > 0:
        delta = ad_us * 1e-6 / (len(fwd) - 1)
        fset, first, off = set(fwd), fwd[0], 0.0
        for i in range(len(pk)):
            if i in fset and i != first:
                off += delta
            pk[i].time = float(pk[i].time) + off
    for p in pk:                            # scapy would keep the original wire length: caplen > wirelen is invalid
        p.wirelen = len(p)
    return sorted(pk, key=lambda p: float(p.time)), [tot, k, float(ad_us) if len(fwd) > 1 else 0.0]


def stage_cut():
    from scapy.utils import wrpcap
    from scapy.layers.inet import IP, TCP, UDP
    sel = json.loads((WORK / 'selection.json').read_text(encoding='utf-8'))
    want = {}
    for i, f in enumerate(sel['flows']):
        s, sp_, d, dp, pr = f['key']
        want.setdefault((s, int(sp_), d, int(dp), int(pr)), []).append(i)
    print('flows to cut', sum(map(len, want.values())), flush=True)
    got = {i: [] for v in want.values() for i in v}
    n = 0
    import socket
    import struct
    from scapy.layers.l2 import Ether
    from scapy.utils import RawPcapReader
    with RawPcapReader(str(RAW)) as rd:
        for raw, meta in rd:
            n += 1
            if n % 2_000_000 == 0:
                print(f'{n:,} packets read', flush=True)
            # fast filter: Ethernet II / IPv4 / TCP or UDP, decode only packets of the wanted 5-tuples
            if len(raw) < 38 or raw[12:14] != bytes((8, 0)):
                continue
            ihl = (raw[14] & 0x0F) * 4
            pr = raw[23]
            if pr not in (6, 17) or len(raw) < 14 + ihl + 4:
                continue
            src, dst = socket.inet_ntoa(raw[26:30]), socket.inet_ntoa(raw[30:34])
            sp_, dp = struct.unpack('!HH', raw[14 + ihl:18 + ihl])
            hit = want.get((src, sp_, dst, dp, pr), []) + want.get((dst, dp, src, sp_, pr), [])
            if not hit:
                continue
            p = Ether(raw)
            p.time = ((meta.tshigh << 32) | meta.tslow) / meta.tsresol      # the capture is pcapng
            for i in hit:
                got[i].append(p)
    out = WORK / 'pcaps_orig'
    out.mkdir(exist_ok=True)
    import pandas as pd
    n_ok = 0
    for i, pk in got.items():
        f = sel['flows'][i]
        if not pk:
            continue
        # CICFlowMeter 4.0 writes the start as 'dd/MM/yyyy hh:mm:ss a' (second resolution) in the container's zone,
        # UTC (verified on a toy capture): the record starts at the earliest packet in that second
        t0 = pd.Timestamp(pd.to_datetime(f['ts'], format='%d/%m/%Y %I:%M:%S %p'), tz='UTC').timestamp()
        ts = np.array([float(p.time) for p in pk])
        cand = np.flatnonzero(np.abs(np.floor(ts) - t0) <= 1.0)
        if not len(cand):
            continue
        start = ts[cand].min()
        keep = [p for p in pk if start - 1e-6 <= float(p.time) <= start + f['dur_us'] * 1e-6 + 1.0]
        wrpcap(str(out / f'f{i:04d}_orig.pcap'), keep)
        n_ok += 1
    print('original cuts written', n_ok, flush=True)


def stage_rewrite():
    """apply the actions to the packets of the record that CICFlowMeter built from the original cut
    (work/orig_cut_flows); write the modified pcaps and the realised (integer, capped) actions"""
    from scapy.layers.inet import IP, TCP, UDP     # noqa: F401  (registers the layers before reading)
    from scapy.utils import rdpcap, wrpcap
    import pandas as pd
    sel = json.loads((WORK / 'selection.json').read_text(encoding='utf-8'))
    out = WORK / 'pcaps'
    out.mkdir(exist_ok=True)
    meta = {}
    for po in sorted((WORK / 'pcaps_orig').glob('f*_orig.pcap')):
        i = int(po.name[1:5])
        f = sel['flows'][i]
        csv = WORK / 'orig_cut_flows' / (po.name + '_Flow.csv')
        if not csv.exists():
            continue
        df = pd.read_csv(csv)
        df.columns = [c.strip() for c in df.columns]
        s, sport = f['key'][0], int(f['key'][1])
        mine = df[(df['Src IP'].astype(str) == s) & (df['Src Port'] == sport)].copy()
        if not len(mine):
            continue
        mine['_t'] = pd.to_datetime(mine['Timestamp'], format='%d/%m/%Y %I:%M:%S %p')
        mine['_n'] = mine['Total Fwd Packet'] + mine['Total Bwd packets']
        main = mine.sort_values(['_t', '_n'], ascending=[True, False]).iloc[0]
        nfb = (int(main['Total Fwd Packet']), int(main['Total Bwd packets']))
        keep = rdpcap(str(po))
        acts = dict(f['probes'])
        acts.update({m: e['action'] for m, e in f['models'].items() if 'action' in e})
        acts.update({f'{m}x{g}': [g * x for x in e['action']] for m, e in f['models'].items() if 'action' in e for g in MARGINS})
        meta[i] = {'n_fwd_bwd': nfb, 'realised': {}}
        for tag, act in acts.items():
            pk, real = apply_action(keep, s, sport, act, *nfb)
            wrpcap(str(out / f'f{i:04d}_{tag}_mod.pcap'), pk)
            meta[i]['realised'][tag] = real
            if tag in ('all',) + MODELS:
                pk, _ = apply_action(keep, s, sport, act, *nfb, replies=True)
                wrpcap(str(out / f'f{i:04d}_{tag}_rep.pcap'), pk)
    (WORK / 'rewrite_meta.json').write_text(json.dumps(meta), encoding='utf-8')
    print('modified flows written', len(meta), flush=True)


def _record(path, key, names):
    """the CICFlowMeter record(s) of the attacker's flow in one re-extracted pcap"""
    import pandas as pd
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=V4)
    s, sport = key[0], key[1]
    mine = df[(df['Src IP'].astype(str) == s) & (df['Src Port'].astype(str) == str(sport))]
    if not len(mine):
        return None, 0
    t = pd.to_datetime(mine['Timestamp'], format='%d/%m/%Y %I:%M:%S %p')
    mine = mine.assign(_t=t, _n=mine['Total Fwd Packets'] + mine['Total Backward Packets']).sort_values(['_t', '_n'], ascending=[True, False])
    R = mine[names].apply(lambda c: c.astype(float)).values
    return published_subflow(np.where(np.isfinite(R), R, 0.0), names), len(mine)


def stage_compare():
    """map check: predicted = the paper's action-to-feature map applied to the re-extracted ORIGINAL packets of the flow;
    observed = CICFlowMeter's record of the MODIFIED packets. Same extractor on both sides, so version differences
    between CICFlowMeter 4.0 and the dataset's extractor cancel. Verdicts of the paper's models are secondary."""
    sys.path.insert(0, str(PIPE))
    from experiments.paper2_adv_v2 import run_adv_v3 as V3
    sel = json.loads((WORK / 'selection.json').read_text(encoding='utf-8'))
    D = V3.P6.load('CICIDS2017_P2', split=0, keep_raw=True)
    sp = V3.Space(D)
    names, normal, nc = D['raw']['names'], D['normal'], len(D['classes'])
    models = {m: V3.load_model(m.split('_')[0], V3.MOD / 'CICIDS2017_P2' / m / f'seed{SEED}', sp, nc) for m in MODELS}
    flows_dir = WORK / 'mod_flows'
    meta = json.loads((WORK / 'rewrite_meta.json').read_text(encoding='utf-8'))
    res, OBS, PRED, ORIG, POS = [], [], [], [], []
    for i, fl in enumerate(sel['flows']):
        po = WORK / 'orig_cut_flows' / f'f{i:04d}_orig.pcap_Flow.csv'
        if not po.exists():
            continue
        Ro, no = _record(po, fl['key'], names)
        base = {'flow': i, 'class': fl['class'], 'n_orig_records': no}
        if Ro is None:
            res.append(dict(base, missing='orig')); continue
        if str(i) not in meta:
            continue
        acts = dict(fl['probes']); acts.update({m: e['action'] for m, e in fl['models'].items() if 'action' in e})
        acts.update({f'{m}x{g}': [g * x for x in e['action']] for m, e in fl['models'].items() if 'action' in e for g in MARGINS})
        for tag, req in acts.items():
            act = meta[str(i)]['realised'][tag]
            for var in ('mod', 'rep'):
                pm = flows_dir / f'f{i:04d}_{tag}_{var}.pcap_Flow.csv'
                if not pm.exists():
                    continue
                Rm, nm = _record(pm, fl['key'], names)
                rec = dict(base, action=tag, variant=var, n_records=nm, act=act, requested=req)
                if Rm is not None:
                    pred = sp.selected(Ro[:1], np.array(act)[None])[0]
                    obs = sp.selected(Rm[:1], np.zeros((1, sp.k)))[0]
                    rec['rel_err'] = {n: float(abs(o - p) / max(abs(p), 1.0)) for n, p, o in zip(sp.sel, pred, obs)}
                    rec['pred_feat'], rec['obs_feat'] = [float(x) for x in pred], [float(x) for x in obs]
                    OBS.append(obs); PRED.append(pred); ORIG.append(sp.selected(Ro[:1], np.zeros((1, sp.k)))[0]); POS.append(len(res))
                res.append(rec)
    if POS:
        for m, model in models.items():         # one batched call per model
            vo = model.proba(sp.minmax(np.array(OBS))).argmax(1)
            vr = model.proba(sp.minmax(np.array(ORIG))).argmax(1)
            vp = model.proba(sp.minmax(np.array(PRED))).argmax(1)
            for p_, a_, b_, c_ in zip(POS, vo, vr, vp):
                res[p_][f'verdict_{m}'] = D['classes'][int(a_)]
                res[p_][f'verdict_{m}_map'] = D['classes'][int(c_)]
                res[p_][f'verdict_{m}_orig'] = D['classes'][int(b_)]
    (WORK / 'validation.json').write_text(json.dumps(res), encoding='utf-8')
    summarise(res, sp.sel)


# CICFlowMeter 4.0 reports the subflow features as 0 for these flows (the published CIC-IDS2017 records carry the
# totals), so they cannot test the map and are reported separately
SUBFLOW = {'Subflow Fwd Packets', 'Subflow Fwd Bytes', 'Subflow Bwd Packets', 'Subflow Bwd Bytes'}


def summarise(res, sel):
    import collections
    print(len(res), 'comparisons;', len(sel) - len(SUBFLOW & set(sel)), 'features checked (subflow features excluded)')
    for tag in list(PROBES) + list(MODELS):
        for var in ('mod', 'rep'):
            rs = [r for r in res if r.get('action') == tag and r.get('variant') == var]
            if not rs:
                continue
            ok_rec = [r for r in rs if 'rel_err' in r and r['n_records'] <= r['n_orig_records']]
            worst = [max(e for n, e in r['rel_err'].items() if n not in SUBFLOW) for r in ok_rec]
            good = sum(w <= 0.01 for w in worst)
            bad = collections.Counter(n for r in ok_rec for n, e in r['rel_err'].items() if e > 0.01 and n not in SUBFLOW)
            line = (f'{tag:9s} {var}: {len(rs)} flows, not split {len(ok_rec)}, all features within 1% {good}'
                    f' ({100 * good / max(1, len(ok_rec)):.0f}%)')
            if tag in MODELS:
                line += f", still benign {sum(r.get('verdict_' + tag) == 'normal' for r in ok_rec)}"
            print(line, '| off by >1%:', dict(bad.most_common(4)))


if __name__ == '__main__':
    {'select': stage_select, 'cut': stage_cut, 'rewrite': stage_rewrite, 'compare': stage_compare}[sys.argv[1]]()
