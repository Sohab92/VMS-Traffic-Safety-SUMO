"""
tau_sensitivity.py
==================
The small headway sensitivity test requested in the review, in place of adding
1.5 / 2.0 / 2.5 s as a third factor across the whole matrix.

    "Instead, please run a small sensitivity test for tau = 1.5, 2.0, and 2.5 s
     under a few representative traffic conditions, for example one low-volume,
     one observed-volume, and one high-volume/adverse condition. Then we can
     select one reasonable tau value for the final matrix."

WHAT IT RUNS

Three conditions, chosen to span the matrix:

    low        80% volume,  observed large share,  dry
    observed  100% volume,  observed large share,  dry     <- the surveyed case
    adverse   120% volume,  3x observed large,     rainy/foggy

Three advisory headways — 1.5, 2.0, 2.5 s — on S2_Headway, plus S0_NoVMS in
each condition as the reference. 3 x 3 + 3 = 12 runs.

The headway is applied with SUMO's openGap, so the transition is gradual and
rate-controlled rather than a step change in tau.

WHAT TO LOOK AT

For each condition the table shows, against the no-sign baseline:

    headway conflicts   does the advisory do what it is for?
    hard braking        what does it cost to open the gaps?
    all conflicts       does the net effect improve or worsen?
    throughput          what does it cost in capacity?

A reasonable tau is the one that reduces headway conflicts substantially
without a disproportionate rise in braking or loss of throughput, and that does
so consistently across the three conditions rather than only one.

RUN IT

    python tau_sensitivity.py
    python tau_sensitivity.py --taus 1.5 2.0 2.5 3.0
    python tau_sensitivity.py --strategy S5_Combined
    python tau_sensitivity.py --compliance 0.75

Writes tau_sensitivity.csv.
"""
import os
import sys
import csv
import time
import argparse

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import Bridge_simulation as BS

CONDITIONS = [
    ('low',      'S1_D80_L1x',  'dry'),
    ('observed', 'S4_D100_L1x', 'dry'),
    ('adverse',  'S9_D120_L3x', 'rainy_foggy'),
]

REPORT = [
    ('Avg Speed (m/s)',              'avg speed            m/s'),
    ('Throughput (veh)',             'throughput           veh'),
    ('Avg Time Headway (s)',         'avg headway            s'),
    ('Avg Gap (m)',                  'avg gap                m'),
    ('Hard Braking per 100vkm',      'hard braking     /100vkm'),
    ('HEADWAY Episodes per 100vkm',  'headway conflicts/100vkm'),
    ('DRAC Episodes per 100vkm',     'DRAC conflicts   /100vkm'),
    ('Any Episodes per 100vkm',      'all conflicts    /100vkm'),
    ('Teleports',                    'teleports              n'),
    ('Halting Vehicles (mean)',      'halting, mean        veh'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--taus', type=float, nargs='+', default=[1.5, 2.0, 2.5])
    ap.add_argument('--strategy', default='S2_Headway')
    ap.add_argument('--compliance', type=float, default=1.00)
    ap.add_argument('--speed', type=int, default=70)
    ap.add_argument('--av', type=float, default=0.0,
                    help='automated-vehicle penetration, as a fraction of the '
                         'car and taxi flows. Default 0.0 reproduces the '
                         'human-only '
                         'result the advisory headway was chosen on.')
    ap.add_argument('--gui', action='store_true')
    args = ap.parse_args()

    n = len(CONDITIONS) * (len(args.taus) + 1)
    print(f'\nHeadway sensitivity — {args.strategy}, compliance '
          f'{args.compliance:.0%}')
    print(f'advisory headways: {args.taus} s, applied with openGap at '
          f'{BS.TAU_CHANGE_RATE} s/s')
    print(f'automated vehicles: {args.av:.0%} of the car and taxi flows'
          + ('' if args.av <= 0 else
             f"   (AV desired headway {BS.AV_PARAMS.get('tau')} s — an "
             f"advisory\n                    below that leaves an AV "
             f"untouched, see open_gap())"))
    print(f'{len(CONDITIONS)} conditions x ({len(args.taus)} headways + '
          f'baseline) = {n} runs\n')

    rows, t_start = [], time.time()
    for label, scid, weather in CONDITIONS:
        sc = next((s for s in BS.SCENARIOS if s['id'] == scid), None)
        if sc is None:
            sys.exit(f'scenario {scid} not found — check SCENARIOS')
        print(f'--- {label}: {scid}, {weather} '
              f'(demand {sc["demand"]:.0%}, large {sc["large_mult"]}x) ---')
        route_file = BS.make_route_file(sc, av_penetration=args.av)

        runs = {}
        t0 = time.time()
        print('  baseline S0_NoVMS ...', flush=True)
        runs['S0'] = BS.run_scenario(sc, 'S0_NoVMS', weather, args.speed, 1.00,
                                     rep=0, route_file=route_file,
                                     gui=args.gui, show_warnings=False,
                                     tau_s=None, av_penetration=args.av)[1]
        print(f'    {time.time() - t0:.0f} s')

        for tau in args.taus:
            t0 = time.time()
            print(f'  tau = {tau} s ...', flush=True)
            runs[f'{tau}'] = BS.run_scenario(
                sc, args.strategy, weather, args.speed, args.compliance,
                rep=0, route_file=route_file, gui=args.gui,
                show_warnings=False, tau_s=tau,
                av_penetration=args.av)[1]
            print(f'    {time.time() - t0:.0f} s')

        cols = list(runs.keys())
        w = 14
        print('\n' + ' ' * 28 + ''.join(f'{("S0" if c=="S0" else "tau "+c):>{w}}'
                                        for c in cols))
        print('  ' + '-' * (26 + w * len(cols)))
        for key, text in REPORT:
            cells = []
            for c in cols:
                v = runs[c].get(key, '')
                cells.append(f'{v:>{w}.2f}' if isinstance(v, (int, float))
                             else f'{str(v):>{w}}')
            print(f'  {text:<26}' + ''.join(cells))

        base = runs['S0']
        print(f'\n  change against the no-sign baseline:')
        print(f'    {"":<10}{"headway conf":>14}{"hard braking":>14}'
              f'{"all conflicts":>15}{"throughput":>13}')
        for tau in args.taus:
            r = runs[f'{tau}']
            def pct(k):
                b, v = base.get(k), r.get(k)
                if not isinstance(b, (int, float)) or not b:
                    return '     n/a'
                return f'{v / b - 1:+7.1%}'
            print(f'    tau {tau:<6}{pct("HEADWAY Episodes per 100vkm"):>14}'
                  f'{pct("Hard Braking per 100vkm"):>14}'
                  f'{pct("Any Episodes per 100vkm"):>15}'
                  f'{pct("Throughput (veh)"):>13}')
            rows.append({
                'condition': label, 'scenario': scid, 'weather': weather,
                'strategy': args.strategy, 'tau': tau,
                'compliance': args.compliance, 'av_penetration': args.av,
                **{k: r.get(k, '') for k, _ in REPORT},
                **{f'baseline {k}': base.get(k, '') for k, _ in REPORT},
            })
        print()

    # The penetration goes in the filename, or a run at a different AV level
    # silently overwrites the previous one: everything else about the name is
    # identical. weather_sensitivity.py already does this.
    out = ('tau_sensitivity.csv' if args.av <= 0 else
           f'tau_sensitivity_AV{int(round(args.av * 100)):03d}.csv')
    with open(out, 'w', newline='') as f:
        if rows:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    print(f'Finished {n} runs in {(time.time() - t_start) / 60:.0f} min.')
    print(f'  wrote {out}\n')
    print('  Choose the headway that cuts headway conflicts substantially')
    print('  without a disproportionate rise in braking or loss of throughput,')
    print('  and that behaves consistently across all three conditions.\n')


if __name__ == '__main__':
    main()
