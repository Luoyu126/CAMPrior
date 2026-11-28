"""Per-iteration curves of a group of route-1' runs (small multiples, one measure per panel, one y-axis each; English labels, no CJK font on the cluster): anchor MIS
at renoise 50 / 10 / 5 steps, the validation statistic of the stopping rule, the start-dependence ratio, and the
generator's own pair cost. Colours are slots 1-4 of the reference categorical palette; marker and line style
repeat the identity so it is never colour alone.

Usage: python experiments/20261128_dsbm_rbsmall/plot.py <out.png> <name1> [<name2> ...]   (run names without the
experiment prefix, e.g. d1_dsbm_w0.35)
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summary import R, rows  # noqa: E402

COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600']
MARKERS = ['o', 's', '^', 'D']
STYLES = ['-', '--', '-.', ':']
PANELS = [('r50', 'Anchor MIS, renoise 50 steps'), ('r10', 'Anchor MIS, renoise 10 steps'),
          ('r5', 'Anchor MIS, renoise 5 steps'), ('val', 'Validation (first 64), stopping statistic'),
          ('sdep', 'Start-dependence ratio (lower = more)'), ('g_cost', "Generator's pair cost d(z, y)")]
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'


def main():
    out, names = sys.argv[1], sys.argv[2:]
    assert len(names) <= 4
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), dpi=150)
    data = {n: rows(os.path.join(R, f'20261128_dsbm_rbsmall_{n}'))[0] for n in names}
    for ax, (key, title) in zip(axes.flat, PANELS):
        for i, n in enumerate(names):
            pts = [(r['it'], r[key]) for r in data[n] if r[key] is not None]
            if not pts:
                continue
            x, y = zip(*pts)
            ax.plot(x, y, color=COLORS[i], marker=MARKERS[i], ls=STYLES[i], lw=2, ms=5, label=n,
                    markeredgecolor='white', markeredgewidth=1)
        ax.set_title(title, fontsize=10, color=INK, loc='left')
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.set_xlabel('iteration', fontsize=8, color=INK2)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=len(names), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, facecolor='white')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
