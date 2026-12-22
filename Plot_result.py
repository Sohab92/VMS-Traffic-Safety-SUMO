"""
Plot_result.py
==============
Draws the figures from the runs you have already done.

Put it in the SUMO_Bridge folder next to the results_*.xlsx files and run it
(press Run in VS Code, or  python Plot_result.py ).

It reads the "Window" sheet of every results_*.xlsx (600-6000 s, warm-up
excluded) and writes into a new  figures/  folder:

    fig_<metric>.png      one grouped bar chart per metric, all strategies
    fig_change_vs_S0.png  one overview: every metric, % change against S0
    fig_tradeoff.png      safety against efficiency - the NSGA-II trade-off
    plotted_data.csv      the exact numbers behind the figures

Nothing is simulated and nothing is overwritten. It only reads the workbooks.

AUTOMATED VEHICLES
------------------
Bridge_simulation.py now writes the AV penetration into the workbook name, so a
run at 20% does not overwrite the run at 0%. This script reads that tag and
treats each penetration as its own series: S5_Combined at 0% and S5_Combined at
20% appear side by side rather than one silently replacing the other.

For comparing AV levels properly, use Plot_batch.py — it reads the full matrix
and has a figure built for that question. This file is for the single-cell runs
Bridge_simulation.py produces while you are checking something.

Needs:  pip install matplotlib openpyxl
"""
import os
import csv
import glob
import re

os.chdir(os.path.dirname(os.path.abspath(__file__)))

SHEET   = 'Window'
OUTDIR  = 'figures'
BASE    = 'S0_NoVMS'          # what "change vs" is measured against
DPI     = 300                 # thesis print quality

# Fixed strategy order. Each strategy always keeps the same colour and marker,
# in every figure, whether or not the others are present.
STRATEGY_ORDER = ['S0_NoVMS', 'S1_Speed', 'S2_Headway',
                  'S3_LaneCtrl', 'S4_HVCtrl', 'S5_Combined']
STRATEGY_COLOR = {
    'S0_NoVMS':    '#2a78d6',   # blue
    'S1_Speed':    '#eb6834',   # orange
    'S2_Headway':  '#1baf7a',   # aqua
    'S3_LaneCtrl': '#eda100',   # yellow
    'S4_HVCtrl':   '#e87ba4',   # magenta
    'S5_Combined': '#008300',   # green
}
STRATEGY_MARKER = {
    'S0_NoVMS': 'o', 'S1_Speed': 's', 'S2_Headway': '^',
    'S3_LaneCtrl': 'D', 'S4_HVCtrl': 'v', 'S5_Combined': 'P',
}
# Demand level colours for the trade-off figure (3 levels only).
DEMAND_COLOR = {80: '#2a78d6', 100: '#eb6834', 120: '#1baf7a'}

INK      = '#0b0b0b'
INK_SOFT = '#52514e'
GRID     = '#dcdcd8'

# (column in the workbook, axis label, which direction is better)
METRICS = [
    ('Avg Speed (m/s)',          'Average speed (m/s)',            'higher'),
    ('Speed Std (m/s)',          'Speed std. deviation (m/s)',     'lower'),
    ('Density (veh/km/lane)',    'Density (veh/km/lane)',          None),
    ('Throughput (veh)',         'Throughput (veh)',               'higher'),
    ('Lane Changes per 100vkm',  'Lane changes per 100 veh-km',    'lower'),
    ('Hard Braking per 100vkm',  'Hard braking per 100 veh-km',    'lower'),
    ('Avg Time Headway (s)',     'Average time headway (s)',       'higher'),
    ('Any per 100vkm',           'Conflicts per 100 veh-km',       'lower'),
    ('TET per 100vkm',           'TET per 100 veh-km',             'lower'),
    ('TIT per 100vkm',           'TIT per 100 veh-km',             'lower'),
]

TRADEOFF_X = 'Avg Speed (m/s)'      # efficiency
TRADEOFF_Y = 'TET per 100vkm'       # safety


# ── reading ──────────────────────────────────────────────────────────────────
def strategy_of(filename):
    """results_S1_Speed_dry_V80_C100.xlsx  ->  S1_Speed

    With an AV tag in the name the penetration becomes part of the series
    label, so two penetrations of the same strategy are two series instead of
    one overwriting the other. A 0% tag is dropped, so a folder of human-only
    runs produces exactly the labels it always did.
    """
    stem = os.path.basename(filename)[len('results_'):-len('.xlsx')]
    p = stem.split('_')
    base = '_'.join(p[:2]) if len(p) >= 2 else stem
    av = next((x for x in p if re.fullmatch(r'AV\d+', x)), None)
    if av and av != 'AV000':
        return f'{base} {int(av[2:])}% AV'
    return base


def base_strategy(label):
    """The strategy a possibly AV-tagged series label belongs to."""
    return label.split(' ')[0]


def load(path):
    from openpyxl import load_workbook
    wb = load_workbook(path, data_only=True)
    if SHEET not in wb.sheetnames:
        return None
    rows = list(wb[SHEET].iter_rows(values_only=True))
    if len(rows) < 2:
        return None
    head = [str(h) for h in rows[0]]
    return {str(dict(zip(head, r)).get('Scenario', '')): dict(zip(head, r))
            for r in rows[1:]}


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ── drawing helpers ──────────────────────────────────────────────────────────
def heading(ax, title, note):
    """Title and sub-note above the plot, clear of the top gridline."""
    ax.text(0, 1.13, title, transform=ax.transAxes,
            color=INK, fontsize=11.5, va='bottom')
    if note:
        ax.text(0, 1.045, note, transform=ax.transAxes,
                color=INK_SOFT, fontsize=8.5, va='bottom')


def style(ax):
    """Recessive grid and axes: the data should be the loudest thing."""
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.xaxis.grid(False)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, length=0, labelsize=9)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(INK_SOFT)


def bar_chart(scen, strategies, values, ylabel, title, note, path):
    """Grouped bars: one group per scenario, one bar per strategy."""
    import matplotlib.pyplot as plt
    import numpy as np

    n = len(strategies)
    x = np.arange(len(scen))
    # a strip of surface between neighbouring bars, so groups read as groups
    total = 0.72
    w = total / n
    gap = 0.06 * w

    fig, ax = plt.subplots(figsize=(max(8.0, 1.05 * len(scen)), 4.6))
    for i, s in enumerate(strategies):
        off = -total / 2 + w * i + w / 2
        ax.bar(x + off, [values[s].get(sc) for sc in scen], w - gap,
               label=s, color=STRATEGY_COLOR[s], linewidth=0)

    ax.set_xticks(x)
    ax.set_xticklabels(scen, rotation=30, ha='right')
    ax.set_ylabel(ylabel, color=INK_SOFT, fontsize=9)
    if len(strategies) == 1:
        title = f'{title} — {strategies[0]}'
    heading(ax, title, note)
    style(ax)
    if len(strategies) >= 2:
        ax.legend(frameon=False, ncol=min(len(strategies), 6),
                  loc='upper center', bbox_to_anchor=(0.5, -0.26),
                  fontsize=9, labelcolor=INK_SOFT)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, facecolor='white')
    plt.close(fig)


def change_chart(metrics, strategies, change, path):
    """One overview: mean % change against S0, every metric on one axis."""
    import matplotlib.pyplot as plt
    import numpy as np

    others = [s for s in strategies if s != BASE]
    if not others:
        return False
    labels = [m[1] for m in metrics]
    x = np.arange(len(labels))
    total, n = 0.72, len(others)
    w = total / n

    fig, ax = plt.subplots(figsize=(max(9.0, 1.15 * len(labels)), 5.0))
    for i, s in enumerate(others):
        off = -total / 2 + w * i + w / 2
        ax.bar(x + off, [change[s].get(m[0]) for m in metrics], w - 0.06 * w,
               label=s, color=STRATEGY_COLOR[s], linewidth=0)
    ax.axhline(0, color=INK_SOFT, linewidth=1)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha='right')
    ax.set_ylabel(f'Change against {BASE} (%)', color=INK_SOFT, fontsize=9)
    title = 'Effect of each VMS strategy, averaged over the 9 scenarios'
    if len(others) == 1:
        title = (f'Effect of {others[0]}, averaged over the 9 scenarios '
                 f'(against {BASE})')
    heading(ax, title, 'Positive = the metric increased. Whether that is good '
                       'depends on the metric.')
    style(ax)
    if len(others) >= 2:
        ax.legend(frameon=False, ncol=min(len(others), 5), loc='upper center',
                  bbox_to_anchor=(0.5, -0.30), fontsize=9, labelcolor=INK_SOFT)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, facecolor='white')
    plt.close(fig)
    return True


def tradeoff_chart(data, strategies, path):
    """Safety against efficiency. Colour = demand level, shape = strategy,
    so neither is carried by colour alone."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    seen_d = []
    for s in strategies:
        for sc, row in data[s].items():
            xv, yv = num(row.get(TRADEOFF_X)), num(row.get(TRADEOFF_Y))
            d = num(row.get('Demand Level (%)'))
            if xv is None or yv is None:
                continue
            d = int(d) if d is not None else 80
            if d not in seen_d:
                seen_d.append(d)
            ax.scatter(xv, yv, s=64, marker=STRATEGY_MARKER[s],
                       facecolor=DEMAND_COLOR.get(d, '#52514e'),
                       edgecolor='white', linewidth=1.2, zorder=3)

    ax.set_xlabel(f'{TRADEOFF_X}   → more efficient',
                  color=INK_SOFT, fontsize=9)
    ax.set_ylabel(f'{TRADEOFF_Y}   → less safe',
                  color=INK_SOFT, fontsize=9)
    heading(ax, 'Safety against efficiency',
            'Bottom-right is best: fast and safe. '
            'This is the trade-off NSGA-II will optimise.')
    style(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)

    handles = [Line2D([], [], marker=STRATEGY_MARKER[s], linestyle='none',
                      markerfacecolor='#52514e', markeredgecolor='white',
                      markersize=8, label=s) for s in strategies]
    handles += [Line2D([], [], marker='o', linestyle='none',
                       markerfacecolor=DEMAND_COLOR[d], markeredgecolor='white',
                       markersize=8, label=f'demand {d}%')
                for d in sorted(seen_d) if d in DEMAND_COLOR]
    ax.legend(handles=handles, frameon=False, ncol=3, loc='upper center',
              bbox_to_anchor=(0.5, -0.16), fontsize=9, labelcolor=INK_SOFT)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, facecolor='white')
    plt.close(fig)


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    try:
        import matplotlib
        matplotlib.use('Agg')
    except ImportError:
        print('matplotlib not installed:  pip install matplotlib')
        return

    files = sorted(glob.glob('results_*.xlsx'))
    if not files:
        print('No results_*.xlsx found in this folder. '
              'Run Bridge_simulation.py first.')
        return

    data, labels = {}, {}
    for f in files:
        try:
            d = load(f)
        except ImportError:
            print('openpyxl not installed:  pip install openpyxl')
            return
        if d:
            data[strategy_of(f)] = d
            labels[strategy_of(f)] = os.path.basename(f)

    strategies = [s for s in STRATEGY_ORDER if s in data]
    strategies += sorted(s for s in data if s not in STRATEGY_ORDER)
    for s in strategies:                     # any unexpected name still plots
        # An AV-tagged series inherits the colour and marker of the strategy
        # it belongs to, so the eye groups by strategy and the AV level is
        # read from the legend rather than from an unrelated colour.
        b = base_strategy(s)
        STRATEGY_COLOR.setdefault(s, STRATEGY_COLOR.get(b, '#52514e'))
        STRATEGY_MARKER.setdefault(s, STRATEGY_MARKER.get(b, 'o'))

    scen = []
    for s in strategies:
        for k in data[s]:
            if k not in scen:
                scen.append(k)

    print('\nWorkbooks found')
    for s in strategies:
        print(f'  {s:<22} {labels[s]}')
    av_series = [s for s in strategies if '% AV' in s]
    if av_series:
        print(f'\n  {len(av_series)} automated-vehicle series detected. '
              f'For a proper\n  comparison across penetration levels use '
              f'Plot_batch.py, which reads\n  the full matrix.')

    os.makedirs(OUTDIR, exist_ok=True)
    table, made = [], []

    for col, ylabel, better in METRICS:
        vals = {s: {sc: num(data[s].get(sc, {}).get(col)) for sc in scen}
                for s in strategies}
        if not any(v is not None for s in strategies for v in vals[s].values()):
            continue
        note = '' if better is None else f'{better} is better'
        p = os.path.join(OUTDIR, 'fig_' + col.split('(')[0].strip()
                         .replace(' ', '_').replace('/', '_') + '.png')
        bar_chart(scen, strategies, vals, ylabel, col, note, p)
        made.append(p)
        for s in strategies:
            for sc in scen:
                table.append({'Metric': col, 'Strategy': s, 'Scenario': sc,
                              'Value': vals[s][sc]})

    change = {}
    if BASE in data:
        for s in strategies:
            if s == BASE:
                continue
            change[s] = {}
            for col, _, _ in METRICS:
                pcts = []
                for sc in scen:
                    b = num(data[BASE].get(sc, {}).get(col))
                    v = num(data[s].get(sc, {}).get(col))
                    if b not in (None, 0) and v is not None:
                        pcts.append((v - b) / b * 100)
                change[s][col] = sum(pcts) / len(pcts) if pcts else None
        p = os.path.join(OUTDIR, 'fig_change_vs_S0.png')
        if change_chart(METRICS, strategies, change, p):
            made.append(p)
    else:
        print(f'\n  {BASE} not found, so the "change vs S0" figure is skipped.')

    p = os.path.join(OUTDIR, 'fig_tradeoff.png')
    tradeoff_chart(data, strategies, p)
    made.append(p)

    csv_path = os.path.join(OUTDIR, 'plotted_data.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['Metric', 'Strategy',
                                          'Scenario', 'Value'])
        w.writeheader()
        w.writerows(table)

    print(f'\n{len(made)} figures written to  {OUTDIR}\\')
    for p in made:
        print('  ' + os.path.basename(p))
    print(f'  plotted_data.csv   (the numbers behind the figures)\n')


if __name__ == '__main__':
    main()
