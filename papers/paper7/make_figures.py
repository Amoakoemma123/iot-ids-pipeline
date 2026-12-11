"""Figures of Paper 7 (added 2026-12-11). Regenerate before every package (user rule).

Figure 1 (Section 5.1): failure modes by detection route, marked by whether the mode changed a main conclusion.
  Data: the failure-mode tables of Section 4 in Manuscript.md ("Found by" column of the first table,
  "Changed a main conclusion on its own?" column of the second), so the figure cannot drift from the tables.
Figure 2 (Section 5.5): effect of each check on the headline metric of the three re-run releases.
  Data: benchmark/partB/results/partB.json (analysis_partB.py), the same numbers as Table 6.
Writes figures/fig_routes.{pdf,png} and figures/fig_partb.{pdf,png}.
Palette: reference categorical slots 1-3 (#257de0, #f47230, #00b894) plus grey, validated with the dataviz
validator (CVD worst adjacent dE 12.6); every category also has its own marker shape for print.
"""
import json, re, textwrap
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures'; OUT.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, GREY, INK, MUTED = '#257de0', '#f47230', '#00b894', '#8a8a8a', '#1f1f1f', '#6b6b6b'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42})
WIDTH_IN = 11.9 / 2.54          # EMSE smallextended text width


def save(fig, name):
    # drawn at the printed column width (no tight bbox), so font sizes are the printed sizes
    fig.savefig(OUT / f'{name}.pdf')
    fig.savefig(OUT / f'{name}.png', dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ Figure 1: detection routes
ROUTES = ['Review and code reading', 'Tree reference', 'Controls and new experiments', 'Explainer',
          'Reruns and seed spread', 'Numbers audit and scripted checks']
ROUTE_OF = {'review': 0, 'code review': 0, 'inspection': 0, 'loader fix': 0, 'tree reference': 1,
            'new experiment': 2, 'controls': 2, 'ablation': 2, 'added fpr reporting': 2, 'explainer': 3,
            'reruns': 4, 'seed spread': 4, 'numbers audit': 5, 'grid-edge flag': 5}
OUTCOMES = [('Changed a main conclusion or its reading', BLUE, 'o'), ('New analysis changed it', ORANGE, 's'),
            ('Present, effect not isolated', AQUA, '^'), ('Did not change it', GREY, 'D')]


def outcome(text):
    t = text.strip().lower()
    if t.startswith('yes') or t.startswith('changed the reading'):
        return 0
    if t.startswith('new analysis'):
        return 1
    if t.startswith('not isolated'):
        return 2
    if t.startswith('no'):
        return 3
    raise ValueError(f'unclassified outcome: {text!r}')


def catalogue():
    md = (HERE / 'Manuscript.md').read_text(encoding='utf-8')
    sec = md.split('## 4 Failure Catalogue')[1].split('### 4.1')[0]
    rows = [[c.strip() for c in l.strip().strip('|').split('|')] for l in sec.splitlines() if re.match(r'^\| F\d', l)]
    found = {r[0]: (r[1], r[3]) for r in rows if len(r) == 5}
    changed = {r[0]: r[3] for r in rows if len(r) == 4}
    assert len(found) == len(changed) == 18, (len(found), len(changed))
    out = []
    for f in sorted(found, key=lambda k: int(k[1:])):
        name, by = found[f]
        routes = sorted({ROUTE_OF[x.strip().lower()] for x in by.split(',')})
        out.append((f, name, routes, outcome(changed[f])))
    return out


def fig_routes():
    cat = catalogue()
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 5.6), layout='constrained')
    n = len(cat)
    for y, (f, name, routes, oc) in enumerate(cat):
        lab, col, mk = OUTCOMES[oc]
        for r in routes:
            ax.scatter(r, y, s=46, marker=mk, color=col, edgecolors='white', linewidths=0.8, zorder=3)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f'{f}  ' + '\n'.join(textwrap.wrap(name, 30, max_lines=2, placeholder='…')) for f, name, _, _ in cat],
                       fontsize=6.3, linespacing=1.0)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks(range(len(ROUTES)))
    SHORT = ['Review, code reading', 'Tree reference', 'Controls, new experiments', 'Explainer',
             'Reruns, seed spread', 'Numbers audit, scripts']
    ax.set_xticklabels(SHORT, fontsize=6.3, rotation=35, ha='left', rotation_mode='anchor')
    ax.xaxis.tick_top()
    ax.set_xlim(-0.5, len(ROUTES) - 0.5)
    ax.grid(True, color='#e6e6e6', linewidth=0.5, zorder=0)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    counts = [sum(r in routes for _, _, routes, _ in cat) for r in range(len(ROUTES))]
    for r, c in enumerate(counts):
        ax.text(r, n - 0.15, f'{c}', ha='center', va='top', fontsize=6.5, color=MUTED)
    handles = [Line2D([], [], marker=mk, linestyle='', markersize=6, markerfacecolor=col, markeredgecolor='white',
                      label=f'{lab} ({sum(o == i for *_, o in cat)})') for i, (lab, col, mk) in enumerate(OUTCOMES)]
    fig.legend(handles=handles, loc='outside lower center', ncol=2, frameon=False, fontsize=6.3,
               handletextpad=0.3, columnspacing=1.0)
    save(fig, 'fig_routes')
    return {'n_modes': n, 'route_counts': dict(zip(ROUTES, counts)),
            'outcome_counts': {lab: sum(o == i for *_, o in cat) for i, (lab, _, _) in enumerate(OUTCOMES)}}


# ------------------------------------------------------------------ Figure 2: Part B effects
CHECKS = [('1 Duplicates and copies removed', 'dedup'), ('1a Test file only', 'dedup_test'),
          ('1b Training file only', 'dedup_train'), ('2 TTL fields dropped', 'dropttl'),
          ('3 Preprocessing on training data', 'prep'), ('All data checks (1–3)', 'all'),
          ('Tree − release, as released', 'tree'), ('Tree − release, all data checks', 'tree_all')]


def fig_partb():
    R = json.loads((HERE / 'benchmark/partB/results/partB.json').read_text(encoding='utf-8'))

    def get(rel, key):
        if rel == 'B':
            if key == 'tree_all':
                return R['B']['tree_all']['weighted_f1']
            r = R['B']['itv'].get(key)
            return r['weighted_f1'] if r else None
        if key == 'tree':
            return R[rel]['tree_asis_lab20']['tree_minus_release']['acc']
        if key == 'tree_all':
            return R[rel]['tree_all_lab20']['tree_minus_release']['acc']
        r = R[rel]['itv'].get(key)
        return r['vs_asis']['acc'] if r else None

    panels = [('B', 'DGM\nweighted F1'), ('C', 'AOC-IDS\naccuracy'), ('D', 'SSF\naccuracy')]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 3.1), sharey=True, layout='constrained')
    lo = min(get(r, k)['ci95'][0] for r, _ in panels for _, k in CHECKS if get(r, k))
    hi = max(get(r, k)['ci95'][1] for r, _ in panels for _, k in CHECKS if get(r, k))
    for ax, (rel, title) in zip(axes, panels):
        ax.axvspan(-2, 2, color='#ececec', zorder=0, linewidth=0)
        ax.axvline(0, color=MUTED, linewidth=0.6, zorder=1)
        for y, (lab, key) in enumerate(CHECKS):
            r = get(rel, key)
            if r is None:
                ax.text(0, y, 'n/a', ha='center', va='center', fontsize=6.4, color=MUTED)
                continue
            tree = key.startswith('tree')
            col, mk = (ORANGE, 'D') if tree else (BLUE, 'o')
            ax.plot(r['ci95'], [y, y], color=col, linewidth=1.4, solid_capstyle='round', zorder=2)
            ax.scatter(r['diff'], y, s=26, marker=mk, color=col, edgecolors='white', linewidths=0.7, zorder=3)
        ax.set_title(title, fontsize=7, color=INK, pad=3, linespacing=1.1)
        ax.set_xlim(lo - 3, hi + 3)
        ax.grid(True, axis='x', color='#e6e6e6', linewidth=0.5, zorder=0)
        ax.tick_params(length=2, labelsize=6.3)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(range(len(CHECKS)))
    axes[0].set_yticklabels([l for l, _ in CHECKS], fontsize=6.3)
    axes[0].set_ylim(len(CHECKS) - 0.5, -0.5)
    axes[1].set_xlabel('Change in points (mean over five seeds, 95% t interval)', fontsize=7)
    handles = [Line2D([], [], marker='o', color=BLUE, markeredgecolor='white', label='Check applied to the release'),
               Line2D([], [], marker='D', color=ORANGE, markeredgecolor='white', label='Tree reference minus release'),
               plt.Rectangle((0, 0), 1, 1, color='#ececec', label='±2-point reproduction tolerance')]
    fig.legend(handles=handles, loc='outside lower center', ncol=2, frameon=False, fontsize=6.3)
    save(fig, 'fig_partb')
    return {'xlim': [lo, hi]}


if __name__ == '__main__':
    info = {'routes': fig_routes(), 'partb': fig_partb()}
    (OUT / 'figures.json').write_text(json.dumps(info, indent=1), encoding='utf-8')
    print(json.dumps(info, indent=1))
