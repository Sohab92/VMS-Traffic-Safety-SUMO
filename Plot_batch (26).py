"""
Plot_batch.py
=============
Figures from the full matrix — results/batch_results.csv, written by
run_batch.py.

Plot_result.py is for the per-strategy workbooks produced by
Highway_simulation.py, which have one row per scenario. The batch has one row
per scenario AND speed AND compliance AND weather, so it answers different
questions and needs different figures.

Press Run in VS Code, or:  python Plot_batch.py

Writes into figures_batch/ :

    fig_strategy_effect.png     what each strategy does, against S0
    fig_compliance_response.png does compliance matter, and how much
    fig_speed_response.png      which advisory speed works best
    fig_weather.png             dry against rainy/foggy
    fig_tradeoff.png            safety against efficiency, every run
    fig_av.png                  each strategy at 0 / 20 / 40 % AV
    plotted_data.csv            the numbers behind the figures

Needs:  pip install pandas matplotlib
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)

CSV     = os.path.join('results', 'batch_results.csv')
OUTDIR  = 'figures_batch'
BASE    = 'S0_NoVMS'
DPI     = 300

STRATEGY_ORDER = ['S0_NoVMS', 'S1_Speed', 'S2_Headway',
                  'S3_LaneCtrl', 'S4_LargeVeh', 'S5_Combined']
USES_SPEED = ['S1_Speed', 'S4_LargeVeh', 'S5_Combined']

# fixed colour per strategy, never cycled
COLOR = {
    'S0_NoVMS':    '#2a78d6',
    'S1_Speed':    '#eb6834',
    'S2_Headway':  '#1baf7a',
    'S3_LaneCtrl': '#eda100',
    'S4_LargeVeh':   '#e87ba4',
    'S5_Combined': '#008300',
}
MARKER = {'S0_NoVMS': 'o', 'S1_Speed': 's', 'S2_Headway': '^',
          'S3_LaneCtrl': 'D', 'S4_LargeVeh': 'v', 'S5_Combined': 'P'}
WEATHER_COLOR = {'dry': '#2a78d6', 'rainy_foggy': '#eb6834'}
AV_COLOR = {0.0: '#52514e', 0.2: '#1baf7a', 0.4: '#2a78d6',
            0.6: '#eda100', 0.8: '#eb6834', 1.0: '#e87ba4'}

INK, INK_SOFT, GRID = '#0b0b0b', '#52514e', '#dcdcd8'

# (column, axis label, which direction is better)
METRICS = [
    ('Primary Episodes per 100vkm',
     'Primary conflict episodes per 100 veh-km', 'lower'),
    ('TET per 100vkm',          'TET per 100 veh-km',               'lower'),
    ('Avg Speed (m/s)',         'Average speed (m/s)',              'higher'),
    ('Speed Std (m/s)',         'Speed std. deviation (m/s)',       'lower'),
    ('Hard Braking per 100vkm', 'Hard braking per 100 veh-km',      'lower'),
    ('Lane Changes per 100vkm', 'Lane changes per 100 veh-km',      'lower'),
    ('Avg Time Headway (s)',    'Average time headway (s)',         'higher'),
    ('Throughput (veh)',        'Throughput (veh)',                 'higher'),
]
# The safety measure plotted is the PRIMARY conflict rate — the union of the
# TTC, MTTC and DRAC conflict episodes. The same target Stage 3 predicts and
# NSGA-II optimises. 'Any' (all seven criteria) is dominated by PSD and is
# kept only as a fallback for results that predate the Primary column.
SAFETY_FALLBACK = 'Any Episodes per 100vkm'


def style(ax):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.xaxis.grid(False)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, length=0, labelsize=9)
    for l in ax.get_xticklabels() + ax.get_yticklabels():
        l.set_color(INK_SOFT)


def heading(ax, title, note):
    ax.text(0, 1.13, title, transform=ax.transAxes, color=INK,
            fontsize=11.5, va='bottom')
    if note:
        ax.text(0, 1.045, note, transform=ax.transAxes, color=INK_SOFT,
                fontsize=8.5, va='bottom')


def grid_for(n):
    """Panel layout: 2 x 2 for four metrics, a single row for fewer."""
    if n >= 4:
        return 2, (n + 1) // 2
    return 1, n


def fig_legend(fig, names, ncol=6):
    """Legend under the whole figure, not under one panel — a panel-anchored
    legend runs off the edge on a multi-panel grid."""
    from matplotlib.lines import Line2D
    if len(names) < 2:
        return
    fig.legend(handles=[Line2D([], [], marker='o', linestyle='none',
                               markerfacecolor=COLOR.get(n, '#52514e'),
                               markeredgecolor='white', markersize=8, label=n)
                        for n in names],
               frameon=False, ncol=min(ncol, len(names)),
               loc='lower center', bbox_to_anchor=(0.5, 0.0),
               fontsize=9, labelcolor=INK_SOFT)


def legend(ax, names, ncol=6):
    from matplotlib.lines import Line2D
    if len(names) < 2:
        return
    ax.legend(handles=[Line2D([], [], marker='o', linestyle='none',
                              markerfacecolor=COLOR.get(n, '#52514e'),
                              markeredgecolor='white', markersize=8, label=n)
                       for n in names],
              frameon=False, ncol=min(ncol, len(names)), loc='upper center',
              bbox_to_anchor=(0.5, -0.22), fontsize=9, labelcolor=INK_SOFT)


def main():
    try:
        import pandas as pd
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        sys.exit('Install first:  pip install pandas matplotlib')

    if not os.path.exists(CSV):
        sys.exit(f'{CSV} not found — run run_batch.py first.')

    df = pd.read_csv(CSV)
    print(f'\nLoaded {len(df)} runs from {CSV}')

    safety = ('Primary Episodes per 100vkm'
              if 'Primary Episodes per 100vkm' in df.columns
              else SAFETY_FALLBACK)
    if safety == SAFETY_FALLBACK:
        print('  NOTE: "Primary Episodes per 100vkm" not in these results — '
              'falling back to\n        the all-criteria count, which is '
              'dominated by PSD. Re-run the batch\n        with the current '
              'engine to get the Primary measure.')
    else:
        print('  safety measure: Primary conflict episodes '
              '(union of TTC, MTTC, DRAC)')
    metrics = [(c, l, b) for c, l, b in METRICS if c in df.columns]

    for c, _, _ in metrics:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['Compliance'] = pd.to_numeric(df['Compliance'], errors='coerce')
    if 'VMS Speed' in df.columns:
        df['VMS Speed'] = pd.to_numeric(df['VMS Speed'], errors='coerce')

    strategies = [s for s in STRATEGY_ORDER
                  if s in df['VMS Strategy'].unique()]
    os.makedirs(OUTDIR, exist_ok=True)
    made, table = [], []

    # ── 1. what each strategy does, averaged over everything else ────────────
    base = df[df['VMS Strategy'] == BASE]
    others = [s for s in strategies if s != BASE]
    if len(base) and others:
        import numpy as np
        labels = [l for _, l, _ in metrics]
        x = np.arange(len(labels))
        total, n = 0.72, len(others)
        w = total / n
        fig, ax = plt.subplots(figsize=(max(9.0, 1.15 * len(labels)), 5.0))
        for i, s in enumerate(others):
            d = df[df['VMS Strategy'] == s]
            vals = []
            for c, _, _ in metrics:
                b, v = base[c].mean(), d[c].mean()
                vals.append((v - b) / b * 100 if b else 0.0)
                table.append({'Figure': 'strategy_effect', 'Strategy': s,
                              'Metric': c, 'Value': vals[-1]})
            ax.bar(x - total / 2 + w * i + w / 2, vals, w * 0.94,
                   color=COLOR[s], linewidth=0)
        ax.axhline(0, color=INK_SOFT, linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha='right')
        ax.set_ylabel(f'Change against {BASE} (%)', color=INK_SOFT, fontsize=9)
        heading(ax, 'What each VMS strategy does',
                'Averaged over all volumes, weather, speeds and compliance '
                'levels. Positive = the metric increased.')
        style(ax)
        legend(ax, others)
        fig.tight_layout()
        p = os.path.join(OUTDIR, 'fig_strategy_effect.png')
        fig.savefig(p, dpi=DPI, facecolor='white'); plt.close(fig); made.append(p)

    # ── 2. compliance response ───────────────────────────────────────────────
    key = [(safety, 'Conflict episodes per 100 veh-km', 'lower'),
           ('Avg Speed (m/s)', 'Average speed (m/s)', 'higher'),
           ('Speed Std (m/s)', 'Speed std. deviation (m/s)', 'lower'),
           ('Avg Time Headway (s)', 'Average time headway (s)', 'higher')]
    key = [k for k in key if k[0] in df.columns]
    if key:
        nr, nc = grid_for(len(key))
        fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc, 4.2 * nr))
        axes = [axes] if len(key) == 1 else list(axes.flat)
        for ax in axes[len(key):]:
            ax.set_visible(False)
        for ax, (c, lab, _) in zip(axes, key):
            for s in strategies:
                d = df[df['VMS Strategy'] == s]
                g = d.groupby('Compliance')[c].mean().sort_index()
                if len(g) < 2:      # S0 has one compliance level: draw a line
                    if len(g):
                        ax.axhline(g.iloc[0], color=COLOR[s], linewidth=2,
                                   linestyle=(0, (4, 3)))
                    continue
                ax.plot(g.index * 100, g.values, marker=MARKER[s],
                        color=COLOR[s], linewidth=2, markersize=6,
                        markeredgecolor='white')
                for xv, yv in zip(g.index, g.values):
                    table.append({'Figure': 'compliance', 'Strategy': s,
                                  'Metric': c, 'Compliance': xv, 'Value': yv})
            ax.set_xlabel('Compliance (%)', color=INK_SOFT, fontsize=9)
            ax.set_ylabel(lab, color=INK_SOFT, fontsize=9)
            style(ax)
        heading(axes[0], 'Does compliance matter?',
                'Dashed line = S0, which has no sign to comply with.')
        fig_legend(fig, strategies)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        p = os.path.join(OUTDIR, 'fig_compliance_response.png')
        fig.savefig(p, dpi=DPI, facecolor='white'); plt.close(fig); made.append(p)

    # ── 3. advisory speed response, for the strategies that use one ──────────
    sp = [s for s in strategies if s in USES_SPEED]
    if sp and 'VMS Speed' in df.columns and key:
        nr, nc = grid_for(len(key))
        fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc, 4.2 * nr))
        axes = [axes] if len(key) == 1 else list(axes.flat)
        for ax in axes[len(key):]:
            ax.set_visible(False)
        for ax, (c, lab, _) in zip(axes, key):
            for s in sp:
                d = df[(df['VMS Strategy'] == s) & df['VMS Speed'].notna()]
                g = d.groupby('VMS Speed')[c].mean().sort_index()
                if len(g) < 2:
                    continue
                ax.plot(g.index, g.values, marker=MARKER[s], color=COLOR[s],
                        linewidth=2, markersize=6, markeredgecolor='white')
                for xv, yv in zip(g.index, g.values):
                    table.append({'Figure': 'speed', 'Strategy': s,
                                  'Metric': c, 'VMS Speed': xv, 'Value': yv})
            if len(base):
                ax.axhline(base[c].mean(), color=COLOR[BASE], linewidth=2,
                           linestyle=(0, (4, 3)))
            ax.set_xlabel('Speed shown on the sign (km/h)',
                          color=INK_SOFT, fontsize=9)
            ax.set_ylabel(lab, color=INK_SOFT, fontsize=9)
            style(ax)
        heading(axes[0], 'Which advisory speed works best?',
                'Dashed line = S0, no sign at all.')
        fig_legend(fig, sp)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        p = os.path.join(OUTDIR, 'fig_speed_response.png')
        fig.savefig(p, dpi=DPI, facecolor='white'); plt.close(fig); made.append(p)

    # ── 4. weather ───────────────────────────────────────────────────────────
    if 'Weather' in df.columns and df['Weather'].nunique() > 1:
        import numpy as np
        weathers = sorted(df['Weather'].unique())
        x = np.arange(len(strategies))
        w = 0.72 / len(weathers)
        fig, ax = plt.subplots(figsize=(8.4, 4.6))
        for i, wx in enumerate(weathers):
            vals = [df[(df['VMS Strategy'] == s) & (df['Weather'] == wx)]
                    [safety].mean() for s in strategies]
            ax.bar(x - 0.36 + w * i + w / 2, vals, w * 0.94,
                   label=wx, color=WEATHER_COLOR.get(wx, '#52514e'), linewidth=0)
            for s, v in zip(strategies, vals):
                table.append({'Figure': 'weather', 'Strategy': s,
                              'Weather': wx, 'Metric': safety, 'Value': v})
        ax.set_xticks(x); ax.set_xticklabels(strategies, rotation=20, ha='right')
        ax.set_ylabel('Conflict episodes per 100 veh-km',
                      color=INK_SOFT, fontsize=9)
        heading(ax, 'Dry against rainy / foggy', 'lower is better')
        style(ax)
        ax.legend(frameon=False, ncol=2, loc='upper center',
                  bbox_to_anchor=(0.5, -0.22), fontsize=9, labelcolor=INK_SOFT)
        fig.tight_layout()
        p = os.path.join(OUTDIR, 'fig_weather.png')
        fig.savefig(p, dpi=DPI, facecolor='white'); plt.close(fig); made.append(p)

    # ── 5. trade-off, every run ──────────────────────────────────────────────
    if 'Avg Speed (m/s)' in df.columns:
        from matplotlib.lines import Line2D
        fig, ax = plt.subplots(figsize=(7.6, 5.4))
        seen_w = []
        for s in strategies:
            d = df[df['VMS Strategy'] == s]
            for wx, dd in d.groupby('Weather') if 'Weather' in df.columns \
                    else [('all', d)]:
                if wx not in seen_w:
                    seen_w.append(wx)
                ax.scatter(dd['Avg Speed (m/s)'], dd[safety], s=26,
                           marker=MARKER[s],
                           facecolor=WEATHER_COLOR.get(wx, '#52514e'),
                           edgecolor='white', linewidth=0.6, alpha=0.75,
                           zorder=3)
        ax.set_xlabel('Average speed (m/s)   → more efficient',
                      color=INK_SOFT, fontsize=9)
        ax.set_ylabel('Primary conflict episodes per 100 veh-km   → less safe',
                      color=INK_SOFT, fontsize=9)
        heading(ax, 'Safety against efficiency — all runs',
                'Desirable direction: lower conflicts and higher speed. '
                'Shape = strategy, colour = weather.')
        style(ax); ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        h = [Line2D([], [], marker=MARKER[s], linestyle='none',
                    markerfacecolor='#52514e', markeredgecolor='white',
                    markersize=8, label=s) for s in strategies]
        h += [Line2D([], [], marker='o', linestyle='none',
                     markerfacecolor=WEATHER_COLOR.get(wx, '#52514e'),
                     markeredgecolor='white', markersize=8, label=wx)
              for wx in seen_w]
        ax.legend(handles=h, frameon=False, ncol=4, loc='upper center',
                  bbox_to_anchor=(0.5, -0.15), fontsize=9, labelcolor=INK_SOFT)
        fig.tight_layout()
        p = os.path.join(OUTDIR, 'fig_tradeoff.png')
        fig.savefig(p, dpi=DPI, facecolor='white'); plt.close(fig); made.append(p)

    if 'AV Share' in df.columns and df['AV Share'].nunique() > 1:
        import numpy as np
        df['AV Share'] = pd.to_numeric(df['AV Share'], errors='coerce')
        levels = sorted(df['AV Share'].dropna().unique())
        panels = [(safety, 'Conflict episodes per 100 veh-km'),
                  ('Avg Speed (m/s)', 'Average speed (m/s)')]
        panels = [p for p in panels if p[0] in df.columns]
        fig, axes = plt.subplots(1, len(panels),
                                 figsize=(6.2 * len(panels), 4.8))
        axes = [axes] if len(panels) == 1 else list(axes)
        x = np.arange(len(strategies))
        w = 0.72 / len(levels)
        for ax, (c, lab) in zip(axes, panels):
            for i, av in enumerate(levels):
                vals = [df[(df['VMS Strategy'] == s) & (df['AV Share'] == av)]
                        [c].mean() for s in strategies]
                ax.bar(x - 0.36 + w * i + w / 2, vals, w * 0.94,
                       label=f'AV {av:.0%}',
                       color=AV_COLOR.get(round(float(av), 2), '#52514e'),
                       linewidth=0)
                for s, v in zip(strategies, vals):
                    table.append({'Figure': 'av', 'Strategy': s,
                                  'AV Share': av, 'Metric': c, 'Value': v})
            ax.set_xticks(x)
            ax.set_xticklabels(strategies, rotation=20, ha='right')
            ax.set_ylabel(lab, color=INK_SOFT, fontsize=9)
            style(ax)
        heading(axes[0], 'Each strategy at every AV share',
                'Averaged over volume, heavy share, weather, speed and '
                'compliance.')
        axes[0].legend(frameon=False, ncol=len(levels), loc='upper center',
                       bbox_to_anchor=(0.5, -0.22), fontsize=9,
                       labelcolor=INK_SOFT)
        fig.tight_layout()
        p = os.path.join(OUTDIR, 'fig_av.png')
        fig.savefig(p, dpi=DPI, facecolor='white'); plt.close(fig); made.append(p)

    import csv as _csv
    keys = sorted({k for r in table for k in r})
    with open(os.path.join(OUTDIR, 'plotted_data.csv'), 'w', newline='') as f:
        wr = _csv.DictWriter(f, fieldnames=keys)
        wr.writeheader(); wr.writerows(table)

    print(f'\n{len(made)} figures written to {OUTDIR}\\')
    for p in made:
        print('  ' + os.path.basename(p))
    print('  plotted_data.csv\n')


if __name__ == '__main__':
    main()
