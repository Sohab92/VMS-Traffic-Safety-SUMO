"""
weather_sensitivity.py
======================
The sensitivity analysis the review asked for on the adverse-weather headway
multiplier.

    "For the tau increase, if there is no direct published multiplier, describe
     it as a literature-informed modeling assumption and support it with a small
     sensitivity analysis rather than presenting it as a directly established
     physical relationship."

WHAT IS BEING TESTED

Weather_Parameters.md records that the rain/fog multipliers for deceleration
(0.70) and speed factor (0.85) are traceable to published sources, but that no
published figure was found for the desired-time-headway increase. The 1.30 value
is derived: a 20-30% loss of pavement friction lengthens stopping distance by a
factor of 1.25 to 1.43, so a driver preserving the same margin needs a headway
25-43% longer. 1.30 sits inside that band.

This script runs the ends of that band - 1.15, 1.30, 1.45 - so the thesis can
show whether the CONCLUSIONS depend on the exact value.

WHAT TO LOOK AT

The question is not whether the absolute numbers move when the multiplier
changes; they will, because the whole traffic stream is more cautious at 1.45
than at 1.15. The question is whether the VMS strategy's EFFECT RELATIVE TO ITS
OWN BASELINE stays in the same direction and the same rough size.

    stable   the strategy changes conflicts by a similar percentage under all
             three multipliers -> the conclusion does not rest on the assumption
    unstable the sign or the magnitude flips between multipliers -> the
             assumption is load-bearing and must be reported as a limitation

Each multiplier gets its own S0 baseline, because the baseline itself shifts
with the assumption. Comparing a strategy at 1.45 against a baseline at 1.30
would confound the two.

RUN IT

    python weather_sensitivity.py
    python weather_sensitivity.py --strategy S5_Combined
    python weather_sensitivity.py --mults 1.15 1.30 1.45
    python weather_sensitivity.py --tau 2.0
    python weather_sensitivity.py --av 20

Writes weather_sensitivity_AV<share>.csv.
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

import Highway_simulation as BS

CONDITIONS = [
    ('observed', 'S4_D100_L1x'),
    ('adverse',  'S9_D120_L3x'),
]

WEATHER = 'rainy_foggy'

REPORT = [
    ('Avg Speed (m/s)',              'avg speed            m/s'),
    ('Throughput (veh)',             'throughput           veh'),
    ('Avg Time Headway (s)',         'avg headway            s'),
    ('Avg Gap (m)',                  'avg gap                m'),
    ('Hard Braking per 100vkm',      'hard braking     /100vkm'),
    ('HEADWAY Episodes per 100vkm',  'headway conflicts/100vkm'),
    ('TTC Episodes per 100vkm',      'TTC conflicts    /100vkm'),
    ('DRAC Episodes per 100vkm',     'DRAC conflicts   /100vkm'),
    ('Any Episodes per 100vkm',      'all conflicts    /100vkm'),
    ('Collisions',                   'collisions             n'),
    ('Pending Insertions (mean)',    'insertion queue, mean   '),
]

COMPARE = [
    ('HEADWAY Episodes per 100vkm', 'headway conflicts'),
    ('TTC Episodes per 100vkm',     'TTC conflicts'),
    ('Hard Braking per 100vkm',     'hard braking'),
    ('Any Episodes per 100vkm',     'all conflicts'),
    ('Throughput (veh)',            'throughput'),
]


def pct(new, base):
    if not isinstance(base, (int, float)) or not base:
        return None
    if not isinstance(new, (int, float)):
        return None
    return new / base - 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mults', type=float, nargs='+',
                    default=[1.15, 1.30, 1.45])
    ap.add_argument('--strategy', default='S2_Headway')
    ap.add_argument('--compliance', type=float, default=1.00)
    ap.add_argument('--speed', type=int, default=70)
    ap.add_argument('--tau', type=float, default=BS.VMS_TAU[0])
    ap.add_argument('--gui', action='store_true')
    ap.add_argument('--av', type=int, default=0, choices=[0, 20, 40, 60, 80, 100])
    args = ap.parse_args()

    keep = BS.WEATHER_VEHICLE_EFFECTS[WEATHER]['tau_mult']
    n = len(CONDITIONS) * len(args.mults) * 2

    print(f'\nAdverse-weather headway assumption — sensitivity')
    print(f'strategy {args.strategy}, compliance {args.compliance:.0%}, '
          f'advisory headway {args.tau} s')
    print(f'tau multipliers tested: {args.mults}  '
          f'(the model uses {keep})')
    print(f'{len(CONDITIONS)} conditions x {len(args.mults)} multipliers x '
          f'(baseline + strategy) = {n} runs')
    print(f'weather {WEATHER}; deceleration and speed-factor multipliers are '
          f'unchanged throughout\n')

    rows, t_start = [], time.time()
    try:
        for label, scid in CONDITIONS:
            scid = f'{scid}_AV{args.av}'
            sc = next((s for s in BS.SCENARIOS if s['id'] == scid), None)
            if sc is None:
                sys.exit(f'scenario {scid} not found — check SCENARIOS')
            print(f'--- {label}: {scid} '
                  f'(demand {sc["demand"]:.0%}, large {sc["large_mult"]}x) ---')
            route_file = BS.make_route_file(sc)

            runs = {}
            for m in args.mults:
                BS.WEATHER_VEHICLE_EFFECTS[WEATHER]['tau_mult'] = m
                for tag, strat, comp, tau in (
                        ('S0', 'S0_NoVMS', 1.00, None),
                        ('VMS', args.strategy, args.compliance, args.tau)):
                    t0 = time.time()
                    print(f'  tau_mult {m}  {strat} ...', flush=True)
                    runs[(m, tag)] = BS.run_scenario(
                        sc, strat, WEATHER, args.speed, comp, rep=0,
                        route_file=route_file, gui=args.gui,
                        show_warnings=False, tau_s=tau)[1]
                    print(f'    {time.time() - t0:.0f} s')

            cols = [(m, t) for m in args.mults for t in ('S0', 'VMS')]
            w = 14
            head = ''.join(f'{f"{m} {t}":>{w}}' for m, t in cols)
            print('\n' + ' ' * 28 + head)
            print('  ' + '-' * (26 + w * len(cols)))
            for key, text in REPORT:
                cells = []
                for c in cols:
                    v = runs[c].get(key, '')
                    cells.append(f'{v:>{w}.2f}' if isinstance(v, (int, float))
                                 else f'{str(v):>{w}}')
                print(f'  {text:<26}' + ''.join(cells))

            print(f'\n  {args.strategy} against its OWN baseline, '
                  f'under each assumption:')
            print('    ' + ' ' * 20
                  + ''.join(f'{f"tau x{m}":>16}' for m in args.mults))
            for key, text in COMPARE:
                cells = []
                for m in args.mults:
                    p = pct(runs[(m, 'VMS')].get(key),
                            runs[(m, 'S0')].get(key))
                    cells.append(f'{p:>+15.1%} ' if p is not None
                                 else f'{"n/a":>16}')
                print(f'    {text:<20}' + ''.join(cells))

            for m in args.mults:
                rows.append({
                    'condition': label, 'scenario': scid, 'weather': WEATHER,
                    'tau_mult': m, 'strategy': args.strategy,
                    'advisory_tau': args.tau, 'compliance': args.compliance,
                    'AV Share': args.av / 100,
                    **{f'S0 {k}': runs[(m, 'S0')].get(k, '')
                       for k, _ in REPORT},
                    **{f'VMS {k}': runs[(m, 'VMS')].get(k, '')
                       for k, _ in REPORT},
                    **{f'change {k}': (pct(runs[(m, 'VMS')].get(k),
                                           runs[(m, 'S0')].get(k)) or '')
                       for k, _ in COMPARE},
                })
            print()
    finally:
        BS.WEATHER_VEHICLE_EFFECTS[WEATHER]['tau_mult'] = keep

    out_csv = f'weather_sensitivity_AV{args.av}.csv'
    with open(out_csv, 'w', newline='') as f:
        if rows:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    print(f'Finished {n} runs in {(time.time() - t_start) / 60:.0f} min.')
    print(f'  wrote {out_csv}\n')
    print('  The multiplier is only load-bearing if the strategy\'s effect')
    print('  against its own baseline changes direction, or changes size')
    print('  substantially, between 1.15 and 1.45. If the percentages stay')
    print('  close, the conclusions do not depend on the assumed value and')
    print('  that can be stated in the thesis.\n')


if __name__ == '__main__':
    main()
