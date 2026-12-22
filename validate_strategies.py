"""
validate_strategies.py
======================
The validation run the supervisor asked for before the final batch. It checks
the implementations he flagged — S2, S3, S4 and S5 — by running each against
the no-sign baseline, and, where there was a defect to demonstrate, twice: once
as it was, once as it is now.

    S0 baseline            no sign, for reference
    S2 gap at once         the old behaviour: the advisory headway written
                           straight to tau with setTau() the instant the
                           vehicle passes the sign
    S2 gap gradual         the new behaviour: openGap() opens the headway at
                           TAU_CHANGE_RATE and holds it
    S3 mode 512            the old lane-change mode — blocks strategic changes
                           too, so vehicles cannot reach their exit lane
    S3 mode 1541           the new mode — blocks only the discretionary motives
    S4 large-veh           no old/new pair: the defect was that large vehicles
                           stopped being recognised once the sign changed them,
                           so the check is that the large-vehicle metrics report
                           real values and the right-lane rule moves them
    S5 old                 512 + setTau
    S5 new                 1541 + openGap + large-vehicle lane ordering fixed

It reports lane occupancy, queues, halting vehicles, throughput, teleports and
lane overloading, plus the headway and braking measures, and every surrogate
safety measure separately rather than only the combined count.

READ THE TABLE LIKE THIS
------------------------
  TELEPORTS alone          means little — the baseline teleports a few too.
                           A deadlock is standing traffic AND teleports above
                           the baseline rate.
  Throughput far below S0  read it together with the insertion queue: at 120%
                           volume the network cannot accept all the demand even
                           with no sign, so throughput there measures capacity,
                           not demand served.
  Lane share max ~0.33     traffic evenly spread over 3 lanes (healthy)
  Lane share max > 0.6     one lane is carrying most of the traffic
  large share observed     must be near the baseline value in EVERY column. A
                           blank or 0.000 means large vehicles are being lost
                           after the sign changes them.
  flicker ratio            how much of the episode count was a pair crossing a
                           threshold back and forth. Near 1.0 is clean; well
                           above 1.0 means the raw count was inflated.
  PSD / PICUD              fire during ordinary following at their definitional
                           thresholds, so judge safety on TTC, MTTC, DRAC,
                           headway, hard braking and collisions.

AUTOMATED VEHICLES
------------------
--av runs the whole check at a given penetration. It defaults to 0.0, the
human-only fleet the original validation was done on.

At a non-zero penetration two of the columns change meaning, and the script
says so when it runs. An automated vehicle complies by construction, so the
compliance level no longer describes the whole fleet; and the AV type carries
its own deceleration, which is what the PSD, PICUD and DER measures use as the
follower's braking capability. Neither is a fault — but a column read without
knowing it will be misread.

RUN IT
------
    python validate_strategies.py --gui
    python validate_strategies.py                    headless, faster
    python validate_strategies.py --scenario S4_D100_L1x
    python validate_strategies.py --only S3          just the S3 pair
    python validate_strategies.py --av 0.20          with 20% automated cars

Defaults to the worst case in the matrix — 120% volume, 3x the observed large
share, 100% compliance — because that is where the breakdown was strongest.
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

OLD_LC_MODE = 512
NEW_LC_MODE = BS.LC_MODE_NO_DISCRETIONARY

REPORT = [
    ('Avg Speed (m/s)',          'avg speed            m/s'),
    ('Throughput (veh)',         'throughput           veh'),
    ('Halting Vehicles (mean)',  'halting, mean        veh'),
    ('Halting Vehicles (max)',   'halting, max         veh'),
    ('Teleports',                'TELEPORTS              n'),
    ('Collisions',               'collisions             n'),
    ('Occupancy (%)',            'occupancy              %'),
    ('Density (veh/km/lane)',    'density     veh/km/lane'),
    ('Mean Time Loss (s)',       'mean time loss         s'),
    ('Lane 0 Share',             'lane 0 share            '),
    ('Lane 1 Share',             'lane 1 share            '),
    ('Lane 2 Share',             'lane 2 share            '),
    ('Lane Share Max',           'BUSIEST LANE share      '),
    ('Lane Imbalance',           'lane imbalance          '),
    ('Heavy Share (obs)',        'large share observed    '),
    ('AV Share (obs)',           'AV share observed       '),
    ('Avg AV Speed (m/s)',       'AV avg speed         m/s'),
    ('Avg Heavy Speed (m/s)',    'large avg speed      m/s'),
    ('Heavy Lane 0 Share',       'large in lane 0         '),
    ('Heavy Lane 1 Share',       'large in lane 1         '),
    ('Heavy Lane 2 Share',       'large in lane 2         '),
    ('Lane Changes per 100vkm',  'lane changes     /100vkm'),
    ('Avg Time Headway (s)',     'avg headway            s'),
    ('Avg Gap (m)',              'avg gap                m'),
    ('Hard Braking per 100vkm',  'HARD BRAKING     /100vkm'),
    ('HEADWAY Episodes per 100vkm', 'headway conflicts/100vkm'),
    ('DRAC Episodes per 100vkm', 'DRAC conflicts   /100vkm'),
    ('DRAC ALT Episodes per 100vkm', 'DRAC alt (3.0)   /100vkm'),
    ('TTC Episodes per 100vkm',  'TTC conflicts    /100vkm'),
    ('MTTC Episodes per 100vkm', 'MTTC conflicts   /100vkm'),
    ('PICUD Episodes per 100vkm', 'PICUD conflicts  /100vkm'),
    ('PSD Episodes per 100vkm',  'PSD conflicts    /100vkm'),
    ('CPI Episodes per 100vkm',  'DER conflicts    /100vkm'),
    ('Any Episodes per 100vkm',  'all conflicts    /100vkm'),
    ('Any Episodes',             'all conflicts, raw n   '),
    ('HEADWAY Episodes',         'headway conflicts, raw '),
    ('TTC Episodes',             'TTC conflicts, raw     '),
    ('MTTC Episodes',            'MTTC conflicts, raw    '),
    ('PICUD Episodes',           'PICUD conflicts, raw   '),
    ('PSD Episodes',             'PSD conflicts, raw     '),
    ('CPI Episodes',             'DER conflicts, raw     '),
    ('PSD Flicker Ratio',        'PSD flicker ratio      '),
    ('HEADWAY Flicker Ratio',    'headway flicker ratio  '),
    ('Any Flicker Ratio',        'all-conflict flicker   '),
    ('VMS Residence Max (s)',    'RESIDENCE, max         s'),
    ('VMS Residence Mean (s)',   'residence, mean        s'),
    ('VMS Gap Re-arms',          'gap control re-arms   n'),
    ('Inserted (veh)',           'INSERTED             veh'),
    ('Pending Insertions (mean)', 'insertion queue, mean  '),
    ('Pending Insertions (max)', 'insertion queue, max   '),
    ('Veh-km',                   'exposure          vehkm'),
]


def run(sc, strategy, compliance, args, route_file, label,
        lc_mode=None, tau_ramp=None):
    """Run one variant, temporarily overriding the settings it varies."""
    spec = BS.VMS_STRATEGIES[strategy]
    keep_lc, keep_rate = spec['lc'], BS.TAU_CHANGE_RATE
    keep_mode = BS.TAU_APPLY_MODE
    if lc_mode is not None:
        spec['lc'] = lc_mode
    if tau_ramp is not None:
        # tau_ramp == 0 reproduces the OLD behaviour, and it does it the way
        # the old code actually did it — setTau(), one step, no controller.
        # The previous attempt emulated it with an enormous openGap change
        # rate, which SUMO does not apply: that column came out identical to
        # the baseline, so it was comparing the new behaviour against nothing.
        if tau_ramp == 0:
            BS.TAU_APPLY_MODE = 'setTau'
        else:
            BS.TAU_CHANGE_RATE = 1.0 / tau_ramp
    print(f'  running {label} ...', flush=True)
    t0 = time.time()
    try:
        _, mw = BS.run_scenario(sc, strategy, args.weather, args.speed,
                                compliance, rep=0, route_file=route_file,
                                gui=args.gui, show_warnings=False,
                                tau_s=args.tau, av_penetration=args.av)
    finally:
        spec['lc'], BS.TAU_CHANGE_RATE = keep_lc, keep_rate
        BS.TAU_APPLY_MODE = keep_mode
    print(f'    {time.time() - t0:.0f} s')
    return mw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenario', default='S9_D120_L3x')
    ap.add_argument('--weather', default='dry')
    ap.add_argument('--compliance', type=float, default=1.00)
    ap.add_argument('--speed', type=int, default=70)
    ap.add_argument('--tau', type=float, default=2.0)
    ap.add_argument('--av', type=float, default=0.0,
                    help='automated-vehicle penetration, as a fraction of the '
                         'car and taxi flows. Default 0.0 is the human-only '
                         'fleet the '
                         'original validation was done on.')
    ap.add_argument('--only', default='',
                    help='S2, S3, S4 or S5 — default: all')
    ap.add_argument('--gui', action='store_true')
    args = ap.parse_args()

    sc = next((s for s in BS.SCENARIOS if s['id'] == args.scenario), None)
    if sc is None:
        sys.exit(f'--scenario must be one of {[s["id"] for s in BS.SCENARIOS]}')

    print(f'\nScenario {sc["id"]}   demand {sc["demand"]:.0%}   '
          f'large {sc["large_mult"]}x observed   weather {args.weather}')
    print(f'compliance {args.compliance:.0%}   advisory speed {args.speed} km/h'
          f'   advisory headway {args.tau} s')
    print(f'automated vehicles {args.av:.0%} of the car and taxi flows')
    print(f'lane-change mode: old {OLD_LC_MODE}, new {NEW_LC_MODE}   '
          f'headway via openGap, rate {BS.TAU_CHANGE_RATE} s/s\n')

    if args.av > 0:
        av_decel = BS.AV_PARAMS.get('decel')
        print('  TWO COLUMNS CHANGE MEANING AT A NON-ZERO PENETRATION:')
        print(f'    compliance   an AV complies by construction, so '
              f'{args.compliance:.0%} describes\n'
              f'                 the HUMAN fleet only. The realised figure is '
              f'reported\n'
              f'                 as "Effective Compliance" on the result row.')
        if av_decel is not None:
            print(f'    PSD / PICUD / DER   these use the follower\'s own '
                  f'deceleration as b_i.\n'
                  f'                 An AV carries {av_decel} m/s2 where a car '
                  f'carries 4.5, so an\n'
                  f'                 AV is flagged more readily on those three '
                  f'measures. TTC,\n'
                  f'                 MTTC and DRAC use fixed thresholds and are '
                  f'unaffected.\n')

    route_file = BS.make_route_file(sc, av_penetration=args.av)
    want = args.only.upper()
    out = {}

    out['S0 baseline'] = run(sc, 'S0_NoVMS', 1.00, args, route_file,
                             'S0_NoVMS (baseline)')

    if want in ('', 'S2'):
        out['S2 gap at once'] = run(sc, 'S2_Headway', args.compliance, args,
                                    route_file, 'S2, headway applied at once',
                                    tau_ramp=0.0)
        out['S2 gap gradual'] = run(sc, 'S2_Headway', args.compliance, args,
                                   route_file, 'S2, headway opened gradually')

    if want in ('', 'S3'):
        out[f'S3 mode {OLD_LC_MODE}'] = run(
            sc, 'S3_LaneCtrl', args.compliance, args, route_file,
            f'S3, old mode {OLD_LC_MODE}', lc_mode=OLD_LC_MODE)
        out[f'S3 mode {NEW_LC_MODE}'] = run(
            sc, 'S3_LaneCtrl', args.compliance, args, route_file,
            f'S3, new mode {NEW_LC_MODE}', lc_mode=NEW_LC_MODE)

    if want in ('', 'S4'):
        # S4 has no old/new pair: its defect was that large vehicles stopped
        # being recognised once the sign changed their speed, so the check is
        # simply that the large-vehicle metrics now report real values and that
        # the right-lane rule actually moves them.
        out['S4 large-veh'] = run(sc, 'S4_LargeVeh', args.compliance, args,
                                  route_file, 'S4, large-vehicle control')

    if want in ('', 'S5'):
        out['S5 old'] = run(sc, 'S5_Combined', args.compliance, args,
                            route_file, 'S5, old mode + instant tau',
                            lc_mode=OLD_LC_MODE, tau_ramp=0.0)
        out['S5 new'] = run(sc, 'S5_Combined', args.compliance, args,
                            route_file, 'S5, new mode + ramped tau')

    cols = list(out.keys())
    w = max(15, max(len(c) for c in cols) + 2)
    print('\n' + ' ' * 28 + ''.join(f'{c:>{w}}' for c in cols))
    print('  ' + '-' * (26 + w * len(cols)))
    for key, label in REPORT:
        cells = []
        for c in cols:
            v = out[c].get(key, '')
            cells.append(f'{v:>{w}.3f}' if isinstance(v, (int, float))
                         else f'{str(v):>{w}}')
        print(f'  {label:<26}' + ''.join(cells))

    base = out['S0 baseline']
    base_t = base.get('Throughput (veh)', 0) or 1
    base_b = base.get('Hard Braking per 100vkm', 0) or 1
    base_tp = base.get('Teleports', 0)
    base_h = base.get('Halting Vehicles (mean)', 0)

    print(f'\n  against the S0 baseline '
          f'({base_tp} teleports, {base_h:.0f} halting):')
    for c in cols[1:]:
        t = out[c].get('Throughput (veh)', 0)
        tp = out[c].get('Teleports', 0)
        h = out[c].get('Halting Vehicles (mean)', 0)
        b = out[c].get('Hard Braking per 100vkm', 0)

        # A deadlock is not "any teleport" — this network teleports a few
        # vehicles even with no strategy at all. It is standing traffic plus
        # teleports well above the baseline's own rate.
        deadlock = (h > max(5.0, base_h * 5) and tp > max(3, base_tp * 2))
        flag = '  <-- DEADLOCK' if deadlock else ''
        print(f'    {c:<18} throughput {t / base_t:6.1%}   '
              f'hard braking {b / base_b:6.1%}   '
              f'{tp} teleports, {h:.0f} halting{flag}')

    obs = out['S0 baseline'].get('Heavy Share (obs)', '')
    if isinstance(obs, (int, float)):
        print(f'\n  large-vehicle check (baseline observed share {obs:.4f}):')
        for c in cols:
            sh = out[c].get('Heavy Share (obs)', '')
            l0 = out[c].get('Heavy Lane 0 Share', '')
            ok = isinstance(sh, (int, float)) and sh > 0
            print(f'    {c:<18} share {sh if sh != "" else "MISSING":<10} '
                  f'lane 0 {l0 if l0 != "" else "MISSING":<10}'
                  f'{"" if ok else "   <-- NOT COUNTED"}')
        print('    Every column must show a share near the baseline value. A '
              'blank or 0.000\n    means large vehicles are still being lost '
              'after the sign changes them.')

    if args.av > 0:
        av_obs = out['S0 baseline'].get('AV Share (obs)', '')
        print(f'\n  automated-vehicle check (specified {args.av:.1%} of cars):')
        for c in cols:
            sh = out[c].get('AV Share (obs)', '')
            ec = out[c].get('Effective Compliance', '')
            ok = isinstance(sh, (int, float)) and sh > 0
            print(f'    {c:<18} AV share {sh if sh != "" else "MISSING":<10} '
                  f'effective compliance {ec if ec != "" else "-":<10}'
                  f'{"" if ok else "   <-- NOT COUNTED"}')
        print('    The observed AV share is of ALL vehicles, so it is lower '
              'than the\n    specified share of cars — cars are not the whole '
              'fleet. A blank or\n    0.000 means the AV type is not being '
              'recognised after the sign\n    changes it, which is the same '
              'fault the large-vehicle check looks for.')

    print('\n  Read it this way. A few teleports appear even in the baseline, '
          'so teleports\n  alone mean nothing — what marks a deadlock is '
          'standing traffic (halting well\n  above zero) together with '
          'teleports above the baseline rate. A strategy that\n  holds '
          'throughput near the baseline with no standing traffic is '
          'restricting\n  behaviour, which is a real result; the cost it pays '
          'in throughput and braking\n  is a genuine trade-off, not an '
          'artefact.\n')

    # Named after the scenario, the compliance level and the AV penetration, so
    # a second run cannot silently overwrite the first one's results.
    tag = (f"{sc['id']}_{args.weather}_C{int(args.compliance * 100)}"
           f"_AV{int(round(args.av * 100)):03d}")
    if want:
        tag = f'{want}_{tag}'
    path = f'validate_{tag}.csv'
    with open(path, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['metric'] + cols)
        for key, label in REPORT:
            wr.writerow([key] + [out[c].get(key, '') for c in cols])
    print(f'  wrote {path}\n')


if __name__ == '__main__':
    main()
