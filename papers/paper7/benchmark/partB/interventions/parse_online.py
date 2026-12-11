"""Parse AOC-IDS / SSF logs: per-seed confusion matrix -> accuracy, F1 (attack), macro-F1, benign FPR.
Usage: parse_online.py <run.log> [after]   ('after' = SSF: keep only blocks after 'performance_after')."""
import re, sys, json, statistics as st
txt = open(sys.argv[1], encoding="utf-8", errors="ignore").read()
if len(sys.argv) > 2:
    txt = "".join(p.split("performance_before")[0] for p in txt.split("performance_after_continual_training")[1:])
rows = []
for m in re.finditer(r"\[\[\s*(\d+)\s+(\d+)\]\s*\[\s*(\d+)\s+(\d+)\]\]", txt):
    tn, fp, fn, tp = map(int, m.groups())
    acc = (tn + tp) / (tn + fp + fn + tp)
    f1a = 2 * tp / (2 * tp + fp + fn); f1n = 2 * tn / (2 * tn + fn + fp)
    rows.append(dict(acc=acc, f1=f1a, macro_f1=(f1a + f1n) / 2, fpr=fp / (tn + fp), cm=[tn, fp, fn, tp]))
out = {"n": len(rows), "per_seed": rows}
for k in ("acc", "f1", "macro_f1", "fpr"):
    v = [r[k] for r in rows]
    out[k] = [round(st.mean(v) * 100, 2), round(st.stdev(v) * 100, 2) if len(v) > 1 else None]
print(json.dumps({k: out[k] for k in ("n", "acc", "f1", "macro_f1", "fpr")}))
json.dump(out, open(sys.argv[1] + ".summary.json", "w"), indent=1)
