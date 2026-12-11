"""Build the data variants for Part B interventions 1 and 2 (PROTOCOL.md, Part B).

Intervention 1 (F2): deduplicate after the last column drop, within each file, then remove test records whose
    features+label also occur in training.
Intervention 2 (F1, F3): drop identifier/testbed fields. UNSW-NB15 partition files carry no addresses, ports or
    timestamps; the testbed fields are the TTL-derived ones: sttl, dttl, ct_state_ttl ('id' is a row number and is
    dropped by every qualifying release already).
'all' = 2 then 1 (the column drop comes first, so deduplication is after the last column drop).

Usage: python make_variants.py <train.csv> <test.csv> <out_dir> [--keep-id]
Writes <out_dir>/{dedup,dropttl,all}/{same file names} and <out_dir>/variants.json with row counts.
"""
import json, os, sys
import pandas as pd

TTL = ["sttl", "dttl", "ct_state_ttl"]


def dedup(tr, te, ignore):
    cols = [c for c in tr.columns if c not in ignore]
    n0 = (len(tr), len(te))
    tr = tr.drop_duplicates(subset=cols)
    te = te.drop_duplicates(subset=cols)
    n1 = (len(tr), len(te))
    keys = pd.MultiIndex.from_frame(tr[cols].astype(str))
    te = te[~pd.MultiIndex.from_frame(te[cols].astype(str)).isin(keys)]
    return tr, te, {"before": n0, "after_within": n1, "after_overlap": (len(tr), len(te))}


def main():
    tr_p, te_p, out = sys.argv[1:4]
    ignore = ["id"]  # row number: never part of the record identity
    tr, te = pd.read_csv(tr_p), pd.read_csv(te_p)
    info = {"source": [tr_p, te_p]}
    variants = {}
    a, b, info["dedup"] = dedup(tr, te, ignore)
    variants["dedup"] = (a, b)
    drop = [c for c in TTL if c in tr.columns]
    info["dropped"] = drop
    variants["dropttl"] = (tr.drop(columns=drop), te.drop(columns=drop))
    a, b, info["all"] = dedup(*variants["dropttl"], ignore)
    variants["all"] = (a, b)
    for k, (a, b) in variants.items():
        d = os.path.join(out, k)
        os.makedirs(d, exist_ok=True)
        a.to_csv(os.path.join(d, os.path.basename(tr_p)), index=False)
        b.to_csv(os.path.join(d, os.path.basename(te_p)), index=False)
        info[k + "_rows"] = (len(a), len(b))
    json.dump(info, open(os.path.join(out, "variants.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
