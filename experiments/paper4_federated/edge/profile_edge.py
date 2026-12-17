"""Profile the original Edge-IIoTset scenario CSVs (inside the Kaggle zip): rows per file, labels, and the source /
destination hosts per file. Output: results_v3/_data/edge_profile.json"""
import json, sys, zipfile
from collections import Counter
from pathlib import Path
import pandas as pd
ZIP = Path(sys.argv[1]); OUT = Path(sys.argv[2])
z = zipfile.ZipFile(ZIP)
res = {}
for info in z.infolist():
    n = info.filename
    if not n.endswith('.csv') or 'Selected dataset' in n:
        continue
    rows, lab, src, dst, pair = 0, Counter(), Counter(), Counter(), Counter()
    with z.open(info) as fh:
        for ch in pd.read_csv(fh, usecols=['ip.src_host', 'ip.dst_host', 'Attack_type'], dtype=str, chunksize=500_000):
            rows += len(ch); lab.update(ch['Attack_type'].value_counts().to_dict())
            src.update(ch['ip.src_host'].value_counts().to_dict()); dst.update(ch['ip.dst_host'].value_counts().to_dict())
            pair.update((ch['ip.src_host'] + '>' + ch['ip.dst_host']).value_counts().to_dict())
    res[n.split('/')[-1]] = dict(rows=rows, labels=dict(lab), n_src=len(src), n_dst=len(dst),
                                 top_src=src.most_common(8), top_dst=dst.most_common(8), top_pairs=pair.most_common(8))
    print(n.split('/')[-1], rows, dict(lab), src.most_common(3), dst.most_common(3), flush=True)
OUT.write_text(json.dumps(res, indent=1))
print('PROFILE DONE')
