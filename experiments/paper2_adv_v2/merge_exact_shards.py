"""Merge the shard outputs of exact_trees.py (--shard i --nshards k) into the file a single run would write.

usage: python -m experiments.paper2_adv_v2.merge_exact_shards --dataset UNSW_NB15 --tag gb_augment2 --seed 0 --n 1500 --nshards 5 --out-suffix _feat
Per-flow arrays are put back in the original flow order; rates are recomputed over all flows. Box counts can differ
slightly from an unsharded run (random witness points), the exact status of a flow does not.
"""
import argparse
import json

import numpy as np

from .exact_trees import OUT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--nshards', type=int, required=True)
    ap.add_argument('--out-suffix', default='')
    a = ap.parse_args()
    d = OUT / a.dataset / a.tag
    parts = [json.loads((d / 'shards' / f'seed{a.seed}_n{a.n}{a.out_suffix}_shard{i}of{a.nshards}.json').read_text())
             for i in range(a.nshards)]
    N = sum(p['n_flows'] for p in parts)
    take = np.concatenate([p['take'] for p in parts])
    assert sorted(take.tolist()) == list(range(N)), 'shards do not cover the flows exactly once'

    def full(key):
        v = np.empty(N, dtype=np.int64)
        for p in parts:
            v[np.array(p['take'])] = p[key]
        return v
    status, used, evs = full('status'), full('used'), full('ev_search').astype(bool)
    ex, unk = status == 1, status == -1
    p0 = parts[0]
    out = dict(dataset=a.dataset, tag=a.tag, seed=a.seed, beta=p0['beta'], n_flows=N, max_boxes=p0['max_boxes'],
               split=p0['split'], n_rand=p0['n_rand'], search_asr=float(evs.mean()), exact_evaded=float(ex.mean()),
               certified_safe=float((status == 0).mean()), unknown=float(unk.mean()),
               exact_asr_bounds=[float(ex.mean()), float((ex | unk).mean())],
               search_missed=int((ex & ~evs).sum()),
               search_evaded_but_certified=int(sum(p['search_evaded_but_certified'] for p in parts)),
               boxes_median=float(np.median(used)), boxes_max=int(used.max()),
               seconds=max(p['seconds'] for p in parts), cpu_seconds_all_shards=round(sum(p['seconds'] for p in parts), 1),
               merged_from_shards=a.nshards, status=status.tolist())
    if 'status_free_ttl' in p0:
        sf, evg = full('status_free_ttl'), full('ev_grid').astype(bool)
        out.update(exact_evaded_free_ttl=float((sf == 1).mean()), unknown_free_ttl=float((sf == -1).mean()),
                   exact_asr_bounds_free_ttl=[float((sf == 1).mean()), float((sf != 0).mean())],
                   grid_cands_asr=float(evg.mean()), status_free_ttl=sf.tolist(), note=p0['note'])
    p = d / f'seed{a.seed}_n{N}{a.out_suffix}.json'
    assert not p.exists(), f'{p} exists already'
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not k.startswith('status')}, indent=1))


if __name__ == '__main__':
    main()
