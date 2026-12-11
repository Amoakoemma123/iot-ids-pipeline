"""Compare a DGM results file (tabulate psql, per classifier) with the authors' committed one.
Usage: parse_dgm.py <authors.txt> <ours.txt>"""
import re, sys, json
def parse(p):
    out = {}; cur = None
    for l in open(p, encoding="utf-8"):
        l = l.strip()
        if re.fullmatch(r"[A-Za-z]+", l): cur = l; out[cur] = {}
        elif cur and l.startswith("|") and not l.startswith("| class") and "---" not in l:
            c = [x.strip() for x in l.strip("|").split("|")]
            out[cur][c[0]] = [float(x) for x in c[1:]]
    return out
a, o = parse(sys.argv[1]), parse(sys.argv[2]); res = {}
for m in a:
    if m not in o: continue
    wa = next(iter(a[m].values()))[6:8]; wo = next(iter(o[m].values()))[6:8]
    mfa = sum(v[4] for v in a[m].values()) / len(a[m]); mfo = sum(v[4] for v in o[m].values()) / len(o[m])
    res[m] = dict(wf1_authors=wa, wf1_ours=wo, diff_pts=round(100 * (wo[0] - wa[0]), 2), macro_f1_authors=round(mfa, 4), macro_f1_ours=round(mfo, 4))
    print(f"{m:24s} weighted-F1 authors {wa[0]:.3f}+-{wa[1]:.3f}  ours {wo[0]:.3f}+-{wo[1]:.3f}  diff {100*(wo[0]-wa[0]):+.1f} pts | macro-F1 authors {mfa:.3f} ours {mfo:.3f}")
json.dump(res, open(sys.argv[2] + ".compare.json", "w"), indent=1)
