"""Paper 2 (2026-12-08, referee: attack cost relative to the flow): per attack class, the median ORIGINAL forward bytes,
packets and duration of the detected flows evaded by the volume-and-timing grid at beta = 0.5 (the flows whose cheapest
successful action Table S4 reports), for the undefended CNN and GBDT, averaged over seeds like Table S4.
Read-only on the results; writes cost_per_class.json next to this file. Run with the pipeline env:
  ids_env/Scripts/python.exe cost_per_class.py"""
import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PIPE = HERE.parents[1]
sys.path.insert(0, str(PIPE))
from experiments.paper2_adv_v2 import run_adv_v3 as V3   # noqa: E402
from experiments.paper2_adv_v2.run_adv_r2 import unpack  # noqa: E402

out = {}
for ds in ('TON_IoT', 'UNSW_NB15', 'CICIDS2017_P2'):
    D = V3.P6.load(ds, split=0, keep_raw=True)
    sp = V3.Space(D)
    idx = np.array(json.loads((V3.OUT / ds / 'attack_set.json').read_text())['idx'])
    R = D['raw']['Rte'][idx].astype(np.float64)
    y = D['yte'][idx]
    dscale = 1e-6 if sp.cic else 1.0          # CIC durations are in microseconds
    b, p, d = R[:, sp.raw['b']], R[:, sp.raw['p']], R[:, sp.raw['d']] * dscale
    out[ds] = {}
    for m in ('cnn_none', 'gb_none'):
        per = {}
        for s in range(5):
            f = V3.OUT / ds / m / f'seed{s}.json'
            if not f.exists():
                continue
            res = json.loads(f.read_text())
            det = unpack(res['det_flows'], len(idx))
            ev = np.zeros(len(idx), bool)
            ev[det] = unpack(res['ev_volume_b0.5'], int(det.sum()))
            for c in np.unique(y[ev]):
                sel = ev & (y == c)
                per.setdefault(D['classes'][c], []).append((float(np.median(b[sel])), float(np.median(p[sel])),
                                                            float(np.median(d[sel])), int(sel.sum())))
        out[ds][m] = {c: dict(bytes=float(np.mean([x[0] for x in v])), pkts=float(np.mean([x[1] for x in v])),
                              dur_s=float(np.mean([x[2] for x in v])), n=float(np.mean([x[3] for x in v])), seeds=len(v))
                      for c, v in per.items()}
    print(ds, json.dumps(out[ds])[:300], flush=True)
    del D, R
(HERE / 'cost_per_class.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
print('saved cost_per_class.json')
