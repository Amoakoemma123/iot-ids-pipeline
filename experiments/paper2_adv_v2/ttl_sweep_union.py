"""Per-flow TTL sweep (UNSW-NB15) for the flows of an exact run, so that the search union includes it (2026-12-21).

run_adv_v3 computed the sweep (every TTL 1-255, no other action) but stored only its rate, and its 'strongest' union
leaves it out. This recomputes it per flow, for the same flows the exact run used (first --n detected flows), checks
that no sweep evasion is certified safe, and writes results_exact/<ds>/<tag>/seed<s>_n<N>_ttlsweep.json.
usage: python -m experiments.paper2_adv_v2.ttl_sweep_union --tag gb_none --seed 0 --n 1500
"""
import argparse
import json

import numpy as np

from . import run_adv_v3 as V3
from .exact_trees import OUT, P6, features
from .run_adv_r2 import unpack
from .run_adv_v3 import pack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='UNSW_NB15')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--n', type=int, default=1500)
    a = ap.parse_args()
    D = P6.load(a.dataset, keep_raw=True)
    sp = V3.Space(D)
    model = V3.load_model(a.tag.split('_')[0], V3.MOD / a.dataset / a.tag / f'seed{a.seed}', sp, len(D['classes']))
    idx = np.array(json.loads((V3.OUT / a.dataset / 'attack_set.json').read_text())['idx'])
    res = json.loads((V3.OUT / a.dataset / a.tag / f'seed{a.seed}.json').read_text())
    R = D['raw']['Rte'][idx].astype(np.float64)
    normal = D['normal']
    det = model.proba(features(sp, R, np.zeros((len(R), sp.k)))).argmax(1) != normal
    assert det.sum() == res['n_detected']
    Rd = R[det][:a.n]
    ev_search = unpack(res['ev_strongest_b0.5'], int(det.sum()))[:a.n]
    P0 = np.zeros((len(Rd), sp.k))
    sweep = np.zeros(len(Rd), bool)
    for t in range(1, 256):
        tc = sp.ttl_columns(Rd, float(t))
        sweep |= model.proba(sp.minmax(sp.selected(Rd, P0, tc))).argmax(1) == normal
    ex = json.loads((OUT / a.dataset / a.tag / f'seed{a.seed}_n{len(Rd)}_feat.json').read_text())
    free = np.array(ex['status_free_ttl'])
    bad = int((sweep & (free == 0)).sum())
    out = dict(dataset=a.dataset, tag=a.tag, seed=a.seed, n_flows=int(len(Rd)), sweep_asr=float(sweep.mean()),
               search_asr_without_sweep=float(ev_search.mean()), search_asr_with_sweep=float((ev_search | sweep).mean()),
               sweep_only=int((sweep & ~ev_search).sum()), sweep_evaded_but_certified=bad, ev_sweep=pack(sweep))
    (OUT / a.dataset / a.tag / f'seed{a.seed}_n{len(Rd)}_ttlsweep.json').write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != 'ev_sweep'}, flush=True)
    assert bad == 0, 'a TTL-sweep evasion was certified safe'


if __name__ == '__main__':
    main()
