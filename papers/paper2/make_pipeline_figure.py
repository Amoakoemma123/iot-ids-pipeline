"""Paper 2, Figure 1 (Section 3): where the attacker acts and where each attack operates.
Schematic only, no result data: actions -> packets sent -> flow exporter -> flow record -> deployed
pre-processing -> detector. The problem-space attacks change the actions and pass through the simulated
action-to-feature map; the feature-space reference perturbs the scaled features directly. Writes figures/fig0_pipeline.png."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures' / 'fig0_pipeline.png'
INK, MUTED, LINE = '#1f1e1c', '#6b6a65', '#bdbbb5'
ATT, REF, MAP = '#eb6834', '#6250d6', '#f3f2ef'
plt.rcParams.update({'font.family': 'DejaVu Sans'})

fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.set_xlim(-0.5, 100.5); ax.set_ylim(0, 40); ax.axis('off')

W, H, Y = 15.0, 17.0, 15.0          # box width, height, bottom (axis units)
XS = [0, 17, 34, 51, 68, 85]         # left edges
BOXES = [
    ('Attacker', ATT,
     'pad payload\nadd packets\ndelay packets\ndelay ACKs\ninitial TTL (UNSW)\nwithin budget β'),
    ('Packets sent', INK,
     'modified flow:\nbytes and packets\nadded, never\nremoved; replies\nnot modelled\n(tested, §5.5)'),
    ('Exporter', INK,
     'Zeek (TON-IoT)\nArgus + Bro-IDS\n(UNSW-NB15)\nCICFlowMeter\n(CIC-IDS2017)'),
    ('Flow record', INK,
     'bytes, packets,\nduration, loads,\nmean sizes, TTL;\nCIC: length and\ninter-arrival stats'),
    ('Pre-processing', INK,
     'as deployed:\none-hot, selected\nfeatures, min–max\nscaling; quantile\ntransform (nets)'),
    ('Detector', INK,
     '1D-CNN, MLP,\nRF, GBDT\n\nbenign or\nattack class'),
]
for x, (title, col, body) in zip(XS, BOXES):
    ax.add_patch(FancyBboxPatch((x, Y), W, H, boxstyle='round,pad=0,rounding_size=0.8',
                                fc='white', ec=col, lw=1.1 if col == ATT else 0.7))
    ax.text(x + W / 2, Y + H - 1.3, title, ha='center', va='top', fontsize=6.7, weight='bold', color=col)
    ax.text(x + W / 2, Y + H - 4.4, body, ha='center', va='top', fontsize=6.0, color=INK, linespacing=1.3)
for x in XS[:-1]:
    ax.annotate('', xy=(x + W + 1.9, Y + H / 2), xytext=(x + W + 0.1, Y + H / 2),
                arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=0.9, mutation_scale=7))

# the simulated part of the pipeline: packets -> exporter -> flow record
x0, x1 = XS[1] - 1.6, XS[3] + W + 1.6
ax.add_patch(FancyBboxPatch((x0, Y + H + 1.4), x1 - x0, 3.4, boxstyle='round,pad=0,rounding_size=0.6',
                            fc=MAP, ec=LINE, lw=0.6))
ax.text((x0 + x1) / 2, Y + H + 3.1, 'simulated: action-to-feature map recomputes every derived feature',
        ha="center", va="center", fontsize=6.0, color=INK)

# where each attack operates
yl = 7.8
xa = XS[0] + W / 2
ax.annotate('', xy=(xa, Y - 0.3), xytext=(xa, yl),
            arrowprops=dict(arrowstyle='-|>', color=ATT, lw=1.1, mutation_scale=8))
ax.text(XS[0], yl - 0.8, 'Problem-space attacks (this study): grid, adaptive,\n'
        'white-box action PGD, transfer; exact evaluation (trees)',
        ha='left', va='top', fontsize=6.0, color=ATT, linespacing=1.3)
xr = XS[4] + W + 1.0
ax.annotate('', xy=(xr, Y + H / 2 - 2.0), xytext=(xr, yl),
            arrowprops=dict(arrowstyle='-|>', color=REF, lw=1.1, mutation_scale=8))
ax.text(XS[5] + W, yl - 0.8, 'Feature-space reference: L∞ ball of radius ε\n'
        'on the scaled features; skips the map, not realisable',
        ha='right', va='top', fontsize=6.0, color=REF, linespacing=1.3)

OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=300, bbox_inches='tight', facecolor='white')
print('saved', OUT)
