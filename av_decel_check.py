"""
av_decel_check.py
=================
A small diagnostic that separates two things the full AV batch mixes together.

THE QUESTION

The AV type carries a deceleration of 3.0 m/s^2 where a normal car carries 4.5.
Four measures read that number directly:

    Hard braking    counts a step braking harder than 3.06 m/s^2. An AV whose
                    controller stops at 3.0 never crosses it, so AVs are
                    under-counted and look BETTER.
    PSD             gap divided by the follower's stopping distance. A smaller
                    deceleration lengthens the stopping distance, so AVs look
                    WORSE.
    PICUD           uses the follower's deceleration directly. Same direction.
    DER             flags when DRAC exceeds the follower's own deceleration, so
                    the threshold drops from 4.5 to 3.0 and AVs look WORSE.

So one parameter pushes one measure up and three down, and the full batch
cannot say how much of any change is behaviour and how much is arithmetic.

HOW THIS SEPARATES THEM

Each penetration is run twice: once with the AV deceleration from the source,
and once with the AV given the SAME deceleration as a human car. Everything
else about the AV — the ACC model, tau 1.5, sigma 0.1, speedFactor 1,
speedDev 0 — is identical in both.

    human only              no AVs at all
    AV at source decel      the real experiment
    AV at human decel       the control

Reading the result is then two subtractions:

    control  -  human only      = what the AV BEHAVIOUR does
    real     -  control         = what the DECELERATION NUMBER does

If the second difference is small, the parameter is not driving the result and
the batch can be reported as it stands. If it is large, it has to be reported
as a limitation, or the parameter has to be reconsidered.

The primary measure is printed as a check on the method itself: TTC, MTTC and
DRAC use fixed thresholds, so the deceleration number should move it very
little. If it moves a lot, something else is going on and the run should be
investigated before trusting any of it.

RUN IT

    python av_decel_check.py
    python av_decel_check.py --gui
    python av_decel_check.py --scenario S9_D120_L3x --weather rainy_foggy
    python av_decel_check.py --avs 0.20 0.40 --strategies S0_NoVMS S5_Combined

Ten runs by default, roughly an hour and a half on one core. Writes
av_decel_check.csv.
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

HUMAN_CAR_DECEL = 4.5

REPORT = [
    ('Hard Braking per 100vkm',   'hard braking     /100vkm', 'reads decel'),
    ('PSD Episodes per 100vkm',   'PSD conflicts    /100vkm', 'reads decel'),
    ('PICUD Episodes per 100vkm', 'PICUD conflicts  /100vkm', 'reads decel'),
    ('CPI Episodes per 100vkm',   'DER conflicts    /100vkm', 'reads decel'),
    ('Primary Episodes per 100vkm',
     'PRIMARY conflicts/100vkm', 'fixed thresholds'),
    ('TTC Episodes per 100vkm',   'TTC conflicts    /100vkm', 'fixed'),
    ('MTTC Episodes per 100vkm',  'MTTC conflicts   /100vkm', 'fixed'),
    ('DRAC Episodes per 100vkm',  'DRAC conflicts   /100vkm', 'fixed'),
    ('Avg Speed (m/s)',           'avg speed            m/s', ''),
    ('Throughput (veh)',          'throughput           veh', ''),
    ('Avg Time Headway (s)',      'avg headway            s', ''),
    ('AV Share (obs)',            'AV share observed       ', 'check'),
    ('Effective Compliance',      'effective compliance    ', 'check'),
]

AFFECTED = ['Hard Braking per 100vkm', 'PSD Episodes per 100vkm',
            'PICUD Episodes per 100vkm', 'CPI Episodes per 100vkm']
CONTROLLED = 'Primary Episodes per 100vkm'


def variants(avs):
    """(label, penetration, av_decel). None means no AVs at all."""
    src = BS.AV_PARAMS.get('decel')
    out = [('human only', 0.0, None)]
    for a in avs:
        out.append((f'AV {a:.0%}, decel {src}', a, src))
        out.append((f'AV {a:.0%}, decel {HUMAN_CAR_DECEL}', a, HUMAN_CAR_DECEL))
    return out


def mean_of(rows, key):
    vals = [r.get(key) for r in rows]
    vals = [v for v in vals if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else ''


def sd_of(rows, key):
    vals = [r.get(key) for r in rows]
    vals = [v for v in vals if isinstance(v, (int, float))]
    if len(vals) < 2:
        return ''
    m = sum(vals) / len(vals)
    return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5


def run_one(sc, strategy, av, decel, args, rep):
    """One run, with the AV deceleration temporarily overridden.

    The route file is rebuilt immediately before every run because the AV
    deceleration is written into the vType inside it. Two variants at the same
    penetration share a filename, so a file built earlier would be the wrong
    one — rebuilding is what keeps the control honest.
    """
    keep = BS.AV_PARAMS.get('decel')
    if decel is not None:
        BS.AV_PARAMS['decel'] = decel
    try:
        route_file = BS.make_route_file(sc, av_penetration=av)
        _, mw = BS.run_scenario(
            sc, strategy, args.weather, args.speed, args.compliance,
            rep=rep, route_file=route_file, gui=args.gui,
            show_warnings=False, tau_s=args.tau, av_penetration=av)
    finally:
        BS.AV_PARAMS['decel'] = keep
    return mw


def num(v):
    return v if isinstance(v, (int, float)) else None


def pct(new, base):
    b, n = num(base), num(new)
    if b is None or n is None or b == 0:
        return None
    return n / b - 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenario', default='S4_D100_L1x',
                    help='default is the surveyed case: 100%% demand, observed '
                         'large share')
    ap.add_argument('--weather', default='dry')
    ap.add_argument('--strategies', nargs='+',
                    default=['S0_NoVMS', 'S5_Combined'])
    ap.add_argument('--avs', type=float, nargs='+', default=[0.20, 0.40])
    ap.add_argument('--compliance', type=float, default=1.00)
    ap.add_argument('--speed', type=int, default=90)
    ap.add_argument('--tau', type=float, default=2.0)
    ap.add_argument('--rep', type=int, default=0)
    ap.add_argument('--reps', type=int, default=1,
                    help='replications per variant. ONE IS NOT ENOUGH: a '
                         'single run of this network varies by roughly a fifth '
                         'on the conflict measures, which is larger than the '
                         'effect being looked for. Use 10, the same number the '
                         'main batch uses.')
    ap.add_argument('--gui', action='store_true')
    args = ap.parse_args()

    sc = next((s for s in BS.SCENARIOS if s['id'] == args.scenario), None)
    if sc is None:
        sys.exit(f'--scenario must be one of {[s["id"] for s in BS.SCENARIOS]}')

    src = BS.AV_PARAMS.get('decel')
    if src is None:
        sys.exit('AV_PARAMS["decel"] is not set in Bridge_simulation.py — '
                 'there is nothing to test.')
    if abs(src - HUMAN_CAR_DECEL) < 1e-9:
        sys.exit(f'The AV deceleration is already {src}, the same as a human '
                 f'car. There is no artefact to separate.')

    vs = variants(args.avs)
    n = len(vs) * len(args.strategies) * args.reps

    print(f'\nAV deceleration — is it the behaviour or the number?')
    print(f'  scenario {sc["id"]}   weather {args.weather}   '
          f'compliance {args.compliance:.0%}')
    print(f'  advisory speed {args.speed} km/h   advisory headway {args.tau} s'
          f'   seed {args.rep}')
    print(f'  AV deceleration from the source : {src} m/s2')
    print(f'  AV deceleration in the control  : {HUMAN_CAR_DECEL} m/s2 '
          f'(a human car)')
    print(f'  everything else about the AV is identical in both: '
          f'{ {k: v for k, v in BS.AV_PARAMS.items() if v is not None and k != "decel"} }')
    print(f'  {len(vs)} variants x {len(args.strategies)} strategies x '
          f'{args.reps} replications = {n} runs')
    if args.reps < 10:
        print(f'\n  WARNING: {args.reps} replication(s). A single run of this')
        print(f'  network varies by roughly a fifth on the conflict measures,')
        print(f'  which is bigger than the effect being looked for. Anything')
        print(f'  smaller than that variation cannot be told from noise here.')
        print(f'  Use --reps 10 for an answer you can rely on.')
    print()

    rows, t0_all = [], time.time()
    results, spread = {}, {}

    for strategy in args.strategies:
        print(f'=== {strategy} ===')
        for label, av, decel in vs:
            t0 = time.time()
            print(f'  {label} ...', flush=True)
            reps = []
            for rep in range(args.reps):
                mw = run_one(sc, strategy, av, decel, args, args.rep + rep)
                reps.append(mw)
                rows.append({'scenario': sc['id'], 'weather': args.weather,
                             'strategy': strategy, 'variant': label,
                             'av_penetration': av,
                             'av_decel': decel if decel is not None else '',
                             'rep': args.rep + rep,
                             **{k: mw.get(k, '') for k, _, _ in REPORT}})
            # The variant is represented by the MEAN over its replications, so
            # the comparison below is between means and not between two single
            # runs that happened to fall either side of the spread.
            results[(strategy, label)] = {k: mean_of(reps, k)
                                          for k, _, _ in REPORT}
            spread[(strategy, label)] = {k: sd_of(reps, k)
                                         for k, _, _ in REPORT}
            print(f'    {time.time() - t0:.0f} s '
                  f'({args.reps} rep{"s" if args.reps > 1 else ""})')
        print()

    for strategy in args.strategies:
        cols = [l for l, _, _ in vs]
        w = max(16, max(len(c) for c in cols) + 2)
        print(f'\n{strategy}')
        print(' ' * 28 + ''.join(f'{c:>{w}}' for c in cols))
        print('  ' + '-' * (26 + w * len(cols)))
        for key, text, note in REPORT:
            cells = []
            for c in cols:
                v = results[(strategy, c)].get(key, '')
                cells.append(f'{v:>{w}.3f}' if isinstance(v, (int, float))
                             else f'{str(v):>{w}}')
            tag = f'  <- {note}' if note in ('reads decel',
                                             'fixed thresholds') else ''
            print(f'  {text:<26}' + ''.join(cells) + tag)

        print(f'\n  SPLITTING THE EFFECT, for each penetration:')
        print(f'    behaviour = control minus human only   '
              f'(the ACC model, tau, sigma)')
        print(f'    number    = real minus control         '
              f'(the deceleration alone)\n')
        base = results[(strategy, 'human only')]
        for a in args.avs:
            real = results[(strategy, f'AV {a:.0%}, decel {src}')]
            ctrl = results[(strategy, f'AV {a:.0%}, decel {HUMAN_CAR_DECEL}')]
            print(f'    --- {a:.0%} penetration ---')
            print(f'      {"measure":<26}{"behaviour":>14}{"number":>14}'
                  f'{"run noise":>13}  which dominates')
            for key in AFFECTED + [CONTROLLED]:
                beh = pct(ctrl.get(key), base.get(key))
                nmb = pct(real.get(key), ctrl.get(key))
                if beh is None or nmb is None:
                    continue
                # How big is one run's own scatter, as a share of the mean?
                # An effect smaller than that cannot be separated from noise,
                # whatever the two percentages happen to say.
                sd = spread.get((strategy, f'AV {a:.0%}, decel {src}'),
                                {}).get(key, '')
                m = real.get(key)
                noise = (sd / m) if isinstance(sd, (int, float)) and \
                    isinstance(m, (int, float)) and m else None
                if noise is not None and max(abs(beh), abs(nmb)) < noise:
                    verdict = 'BELOW THE NOISE'
                elif abs(nmb) > abs(beh) * 2:
                    verdict = 'THE NUMBER'
                elif abs(beh) > abs(nmb) * 2:
                    verdict = 'the behaviour'
                else:
                    verdict = 'both, mixed'
                if key == CONTROLLED:
                    verdict += '  (expect behaviour)'
                ntxt = f'{noise:>+12.1%}' if noise is not None else f'{"-":>12}'
                print(f'      {key:<26}{beh:>+13.1%}{nmb:>+13.1%}{ntxt}'
                      f'  {verdict}')
            print()

    out = (f"av_decel_check_{sc['id']}_{args.weather}"
           f"_R{args.reps}.csv")
    with open(out, 'w', newline='') as f:
        if rows:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    print(f'Finished {n} runs in {(time.time() - t0_all) / 60:.0f} min.')
    print(f'  wrote {out}\n')
    print('  HOW TO READ IT')
    print('    If "number" is small for the four affected measures, the')
    print('    deceleration is not driving the result and the full batch can')
    print('    be reported as it stands.')
    print('    If "number" is large, say so in the thesis as a limitation, or')
    print('    reconsider the parameter with your supervisor.')
    print('    The primary measure should be driven by the behaviour, not the')
    print('    number. If it is not, stop and find out why before trusting')
    print('    anything else here.\n')
    print('  The "run noise" column is the scatter of the replications, as a')
    print('  share of the mean. Any effect smaller than that number cannot be')
    print('  separated from chance here, however the other two columns read.\n')
    print('  This is a diagnostic, not a result — it tells you whether the')
    print('  question is worth worrying about, not by how much.\n')


if __name__ == '__main__':
    main()
