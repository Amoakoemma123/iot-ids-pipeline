"""Split intervention 1 into its two parts (added 2026-12-10 after the internal referee review, M2):
  dedup_test : training file as released; test file deduplicated within itself and test records whose features+label
               occur in the training file removed  -> what changes when only the scored records change;
  dedup_train: training file deduplicated within itself; test file as released -> what changes when only training does.
Same identity as make_variants.dedup (all columns except 'id', compared as strings). Writes <out>/dedup_test, dedup_train
and <out>/variants2.json. Usage: python make_variants2.py <train.csv> <test.csv> <out_dir>
"""
import json, os, sys
import pandas as pd


def main():
    tr_p, te_p, out = sys.argv[1:4]
    tr, te = pd.read_csv(tr_p), pd.read_csv(te_p)
    cols = [c for c in tr.columns if c != "id"]
    te_d = te.drop_duplicates(subset=cols)
    keys = pd.MultiIndex.from_frame(tr[cols].astype(str))
    te_d = te_d[~pd.MultiIndex.from_frame(te_d[cols].astype(str)).isin(keys)]
    tr_d = tr.drop_duplicates(subset=cols)
    info = {"source": [tr_p, te_p]}
    for k, (a, b) in {"dedup_test": (tr, te_d), "dedup_train": (tr_d, te)}.items():
        d = os.path.join(out, k)
        os.makedirs(d, exist_ok=True)
        a.to_csv(os.path.join(d, os.path.basename(tr_p)), index=False)
        b.to_csv(os.path.join(d, os.path.basename(te_p)), index=False)
        info[k + "_rows"] = (len(a), len(b))
        info[k + "_test_attack_share"] = round(float(b["label"].mean()), 4)
    # check: dedup_test test file must equal the test file of the full 'dedup' variant when the training file is
    # deduplicated first (overlap keys are the same set, since dedup within training removes no distinct key)
    json.dump(info, open(os.path.join(out, "variants2.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
