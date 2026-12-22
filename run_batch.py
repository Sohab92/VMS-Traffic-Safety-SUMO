"""
run_batch.py
============
Runs the full factor matrix in parallel.

Bridge_simulation.py runs ONE cell at a time — good for testing and for the
SUMO-GUI check. This sweeps the four settings it leaves fixed (speed limit,
VMS strategy, compliance, weather) across all 9 volume/heavy scenarios and all
repetitions, using several CPU cores at once.

Two ways to use it:

  A. Press Run in VS Code (or  python run_batch.py ). It uses the settings in
     the "Run settings" block below — edit GO, REPS and CORES there.

  B. From a terminal, overriding those settings:
        python run_batch.py                       show the plan, run nothing
        python run_batch.py --go
        python run_batch.py --go --reps 3 --cores 10
        python run_batch.py --go --resume         continue after a stop

Normally no SUMO window opens. If an IT policy blocks sumo.exe but allows
sumo-gui.exe, add --gui (or set USE_GUI = True below) and the batch will use
the GUI binary instead: a window opens and closes for every run. Use fewer
cores in that case.

Results are appended to results/batch_results.csv as each run finishes, so
nothing is lost if the machine stops. --resume skips whatever is already in
that file. At the end an Excel workbook is written from it.

AUTOMATED-VEHICLE PENETRATION
-----------------------------
AV_LEVELS adds the penetration rate as a factor. 0.0 is deliberately ABSENT,
because the 0 % case is the batch that has already been run: every vehicle in
those 10 260 runs is human-driven, so that file IS the 0 % level. Re-running it
would only risk producing a baseline that no longer matches the one the paper
reports.

Set AV_LEVELS = [0.0] to reproduce the original matrix, or prepend 0.0 to
rebuild every level from scratch.

The penetration is a share of the CAR AND TAXI flows, not of all traffic. Vans,
buses and the metrobus stay human-driven at every level, so 100 % AV means every
car and taxi is automated while 10.5 % of the traffic is still human.

For the 0 % results to remain a valid baseline, NOTHING else may change: same
SUMO version, same network, same seeds, same human vehicle-type parameters,
same step length, same analysis window. Keep a copy of the current results
folder before starting.
"""
import os
import sys
import csv
import time
import argparse
import multiprocessing as mp

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import Bridge_simulation as BS
import traci_dynamic_interactions as TDI

# ── Run settings (used when no command-line arguments are given) ─────────────
GO     = True    # False = print the plan and stop. Set True to actually run.
REPS   = 10     # repetitions per combination — the roadmap asks for 10
CORES  = 10      # CPU cores to use at once

# Normally the batch runs sumo.exe with no window. On a machine where an IT
# policy (Windows Device Guard / Application Control) blocks sumo.exe while
# allowing sumo-gui.exe, set this True: every run then opens a SUMO window that
# starts and closes by itself. It works, but the machine is unusable while the
# batch runs, so use fewer cores. Ask IT to allow sumo.exe and set this back.
USE_GUI = False
RESUME = False   # True = skip runs already in results/batch_results.csv

# ── What to sweep ────────────────────────────────────────────────────────────
# From the supervisor's factor table. Volume and heavy ratio are already the
# 9 scenarios inside Bridge_simulation.SCENARIOS.
#
# VMS_SPEEDS are the speeds the SIGN DISPLAYS, not a road limit. Per the
# supervisor they "should be applied only in the speed-related VMS strategies,
# not as a general road speed limit factor for all scenarios", so they are
# crossed only with the strategies whose 'uses_speed' flag is True — S1, S4 and
# S5. For S2 and S3 the speed factor has no meaning and a single placeholder
# run is made instead of four identical ones.
VMS_SPEEDS = [60, 70, 80, 90]
STRATEGIES = ['S0_NoVMS', 'S1_Speed', 'S2_Headway', 'S3_LaneCtrl',
              'S4_LargeVeh', 'S5_Combined']
COMPLIANCE = [0.25, 0.50, 0.75, 1.00]
WEATHERS   = ['dry', 'rainy_foggy']

# Automated-vehicle penetration. See the note at the top of this file: 0.0 is
# deliberately absent because the existing batch already is the 0 % level.
AV_LEVELS = [0.20, 0.40, 0.60, 0.80, 1.00]

# The advisory headway the sign asks for, in seconds. Crossed only with the
# strategies whose 'uses_tau' flag is True — S2 and S5.
#
#   [2.0]             1026 runs per repetition — the matrix you already ran
#   [1.5, 2.0, 2.5]   1746 runs per repetition — the supervisor's point 4
#
# Leave it at [2.0] unless he asks for the three levels.
VMS_TAUS = [2.0]
NO_TAU_PLACEHOLDER = 2.0

# S0_NoVMS has no compliance dimension — "no sign at 25% compliance" is the
# same simulation as "no sign at 100%", and it has no advisory speed either, so
# it contributes exactly one cell per scenario and weather.
#
# NOTE for the AV matrix: this remains true with AVs present. An AV complies
# with a sign by construction, but under S0 there is no sign to comply with, so
# an AV behaves the same at every compliance level and S0 still contributes one
# cell per scenario, weather and AV level.
CROSS_S0_WITH_COMPLIANCE = False

# The speed used for the strategies that ignore it. Recorded as blank in the
# output so it cannot be mistaken for a swept level.
NO_SPEED_PLACEHOLDER = 90

RESULTS_DIR = os.path.join(_HERE, 'results')
CSV_WINDOW  = os.path.join(RESULTS_DIR, 'batch_results.csv')
CSV_FULL    = os.path.join(RESULTS_DIR, 'batch_results_incl_warmup.csv')

BASE_PORT = 8800


def av_tag(av):
    """Filename- and run-id-safe label for a penetration rate."""
    return f'AV{int(round(av * 100)):03d}'


def build_tasks(reps, resume):
    """One task = one row of the final table."""
    done = set()
    if resume and os.path.exists(CSV_WINDOW):
        with open(CSV_WINDOW, newline='') as f:
            for r in csv.DictReader(f):
                done.add(r.get('run_id', ''))

    tasks, port, skipped = [], BASE_PORT, 0
    for sc in BS.SCENARIOS:
        for av in AV_LEVELS:
            for weather in WEATHERS:
                for strategy in STRATEGIES:
                    uses_speed = BS.VMS_STRATEGIES[strategy]['uses_speed']
                    uses_tau = BS.VMS_STRATEGIES[strategy]['uses_tau']
                    speeds = (VMS_SPEEDS if uses_speed
                              else [NO_SPEED_PLACEHOLDER])
                    taus = VMS_TAUS if uses_tau else [NO_TAU_PLACEHOLDER]
                    if (strategy == 'S0_NoVMS'
                            and not CROSS_S0_WITH_COMPLIANCE):
                        levels = [1.00]
                    else:
                        levels = COMPLIANCE
                    for speed in speeds:
                      for tau in taus:
                        for comp in levels:
                            for rep in range(reps):
                                vtag = f'V{speed}' if uses_speed else 'Vna'
                                ttag = f'T{tau}' if uses_tau else 'Tna'
                                rid = (f"{sc['id']}_{av_tag(av)}_{strategy}"
                                       f"_{weather}_{vtag}_{ttag}"
                                       f"_C{int(comp*100)}_R{rep}")
                                if rid in done:
                                    skipped += 1
                                    continue
                                tasks.append({
                                    'run_id': rid, 'sc': sc,
                                    'strategy': strategy,
                                    'weather': weather, 'speed': speed,
                                    'tau': tau, 'av': av,
                                    'compliance': comp, 'rep': rep,
                                    'port': port, 'gui': USE_GUI,
                                })
                                port += 1
    return tasks, skipped


def cells_per_scenario_weather():
    """One row per strategy, for the plan printout."""
    rows, total = [], 0
    for s in STRATEGIES:
        uses = BS.VMS_STRATEGIES[s]['uses_speed']
        uses_tau = BS.VMS_STRATEGIES[s]['uses_tau']
        n_sp = len(VMS_SPEEDS) if uses else 1
        n_tau = len(VMS_TAUS) if uses_tau else 1
        n_c = (1 if (s == 'S0_NoVMS' and not CROSS_S0_WITH_COMPLIANCE)
               else len(COMPLIANCE))
        n = n_sp * n_tau * n_c
        rows.append((s, n_sp if uses else '-', n_tau if uses_tau else '-',
                     n_c, n))
        total += n
    return rows, total


def run_task(task):
    """Executed in a worker process. Never raises — a failed run must not
    bring down the whole batch."""
    t0 = time.time()
    try:
        route_file = os.path.join(
            _HERE, f"rou_{task['sc']['id']}_{av_tag(task['av'])}.xml")
        m, mw = BS.run_scenario(
            task['sc'], task['strategy'], task['weather'],
            task['speed'], task['compliance'],
            rep=task['rep'], route_file=route_file,
            port=task['port'], gui=task.get('gui', False),
            show_warnings=False,
            tau_s=task.get('tau'),
            av_penetration=task['av'])
        for d in (m, mw):
            d['run_id'] = task['run_id']
            # the 50 m conflict profile is a list of rows, not a scalar — it
            # belongs in the single-run workbook, not in a flat CSV column
            d.pop('_section_profile', None)
        return task['run_id'], m, mw, round(time.time() - t0, 1), None
    except Exception as e:
        return task['run_id'], None, None, round(time.time() - t0, 1), \
            f'{type(e).__name__}: {e}'


def append_row(row, path):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()), extrasaction='ignore')
        if new:
            w.writeheader()
        w.writerow(row)


def check_outputs(resume, archive):
    """Refuse to append a new batch onto an old one.

    The result files are APPENDED to as each run finishes, which is what makes
    the batch resumable after a stop. The same property makes it easy to mix a
    pilot batch and the final batch into one file without noticing, because
    nothing goes wrong and nothing is reported — the rows simply accumulate.

    So: if the files already exist and this is not a --resume, stop and say so.
    --archive moves them aside and starts clean.
    """
    existing = [p for p in (CSV_WINDOW, CSV_FULL) if os.path.exists(p)]
    if not existing or resume:
        return

    if archive:
        stamp = time.strftime('%Y%m%d_%H%M%S')
        dest = os.path.join(RESULTS_DIR, f'archive_{stamp}')
        os.makedirs(dest, exist_ok=True)
        for p in existing:
            os.replace(p, os.path.join(dest, os.path.basename(p)))
        xlsx = os.path.join(RESULTS_DIR, 'batch_results.xlsx')
        if os.path.exists(xlsx):
            os.replace(xlsx, os.path.join(dest, os.path.basename(xlsx)))
        print(f'\nArchived the previous results to {dest}')
        print('Starting with clean output files.\n')
        return

    rows = {}
    for p in existing:
        try:
            with open(p, newline='') as f:
                rows[p] = max(0, sum(1 for _ in f) - 1)
        except Exception:
            rows[p] = '?'

    print('\n  STOP — results from a previous batch are already here:\n')
    for p in existing:
        print(f'    {p}   ({rows[p]} runs)')
    print('\n  This script APPENDS, so continuing would mix the previous batch')
    print('  into this one. Choose one:\n')
    print('    python run_batch.py --go --archive     move them aside, start '
          'clean')
    print('    python run_batch.py --go --resume      continue the previous '
          'batch')
    print('\n  or move results/ somewhere yourself and run again.\n')
    print('  NOTE: if the existing file is your 0 % AV baseline, do NOT '
          'archive it\n  and do NOT append to it. Move it somewhere safe '
          'first, run the AV\n  levels into a clean results folder, and '
          'combine the two afterwards.\n')
    sys.exit(1)


def main():
    global USE_GUI
    ap = argparse.ArgumentParser()
    # Defaults come from the Run settings block at the top, so pressing Run
    # in VS Code works; a command-line flag overrides them.
    ap.add_argument('--go', action='store_true', default=GO,
                    help='actually run; without it only the plan is printed')
    ap.add_argument('--reps', type=int, default=REPS)
    ap.add_argument('--cores', type=int, default=CORES)
    ap.add_argument('--resume', action='store_true', default=RESUME,
                    help='skip runs already in the results CSV')
    ap.add_argument('--gui', action='store_true', default=USE_GUI,
                    help='use sumo-gui.exe instead of sumo.exe — needed if an '
                         'IT policy blocks sumo.exe. Windows will open and '
                         'close for every run; use fewer cores.')
    ap.add_argument('--seconds-per-run', type=float, default=500.0,
                    help='only used for the time estimate. 500 s is what the '
                         'first full batch actually averaged on 10 cores')
    ap.add_argument('--archive', action='store_true',
                    help='move existing result files into a timestamped '
                         'archive folder and start clean')
    args = ap.parse_args()
    USE_GUI = args.gui

    if BS.av_params_incomplete():
        print('\n  STOP — the AV vehicle-type parameters are still unset.\n')
        print('  Open Bridge_simulation.py, find AV_PARAMS, and fill in the')
        print('  values you are citing from the literature. Every entry that')
        print('  is left as None is inherited unchanged from the human type,')
        print('  which would make an "AV" behave exactly like a human driver')
        print('  except for always complying with the sign.\n')
        print('  If that IS what you intend — compliance-only AVs, with no')
        print('  car-following difference — set AV_PARAMS_DELIBERATELY_EMPTY')
        print('  = True in Bridge_simulation.py and say so in the thesis.\n')
        sys.exit(1)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    check_outputs(args.resume, args.archive)
    tasks, skipped = build_tasks(args.reps, args.resume)

    rows, per_cell = cells_per_scenario_weather()
    print(f'\nPlan')
    print(f'  scenarios (volume x heavy) : {len(BS.SCENARIOS)}')
    print(f'  weather                    : {WEATHERS}')
    print(f'  AV penetration             : {[f"{a:.0%}" for a in AV_LEVELS]}')
    print(f'  VMS advisory speeds        : {VMS_SPEEDS} '
          f'(speed-related strategies only)')
    print(f'  VMS advisory headways      : {VMS_TAUS} s '
          f'(headway-related strategies only)')
    print(f'  compliance                 : {COMPLIANCE}')
    print(f'  repetitions                : {args.reps}')
    print(f'  cores                      : {args.cores}')
    if USE_GUI:
        print(f'  SUMO binary                : sumo-gui.exe  '
              f'({args.cores} windows will open and close repeatedly)')
    print()
    print(f"  {'strategy':<14}{'speeds':>8}{'tau':>6}{'compliance':>12}"
          f"{'cells':>8}")
    print('  ' + '-' * 48)
    for name, n_sp, n_tau, n_c, n in rows:
        print(f'  {name:<14}{str(n_sp):>8}{str(n_tau):>6}{n_c:>12}{n:>8}')
    print(f"  {'':<14}{'':>8}{'':>6}{'per scenario/weather/AV':>12}"
          f"{per_cell:>8}")
    print()
    total = per_cell * len(BS.SCENARIOS) * len(WEATHERS) * len(AV_LEVELS)
    print(f'  combinations               : {per_cell} x {len(BS.SCENARIOS)} '
          f'scenarios x {len(WEATHERS)} weather x {len(AV_LEVELS)} AV = '
          f'{total}')
    if skipped:
        print(f'  already done (resume)      : {skipped}')
    print(f'  RUNS TO DO                 : {len(tasks)}')
    hrs = len(tasks) * args.seconds_per_run / args.cores / 3600
    print(f'  estimated                  : {hrs:.1f} h  ({hrs/24:.1f} days) '
          f'at {args.seconds_per_run:.0f}s per run')

    if not args.go:
        print('\n  Nothing was run.')
        print('  To start: set GO = True at the top of this file, '
              'or add --go on the command line.\n')
        return
    if not tasks:
        print('\n  Nothing left to do.\n')
        return

    # Route files depend on the scenario AND the AV penetration, so build all
    # of them once up front rather than regenerating them inside every worker.
    print('\nBuilding route files ...')
    for sc in BS.SCENARIOS:
        for av in AV_LEVELS:
            BS.make_route_file(sc, av_penetration=av)

    print(f'\nRunning {len(tasks)} simulations on {args.cores} cores ...\n')
    t_start, done_n, failed = time.time(), 0, 0

    with mp.Pool(processes=args.cores) as pool:
        for rid, m, mw, secs, err in pool.imap_unordered(run_task, tasks):
            done_n += 1
            if err is None:
                append_row(mw, CSV_WINDOW)
                append_row(m,  CSV_FULL)
                note = f"{mw.get('Conflict_Any_Count', '?')} conflicts"
            else:
                failed += 1
                note = f'FAILED  {err}'

            elapsed = time.time() - t_start
            rate = done_n / elapsed
            eta = (len(tasks) - done_n) / rate / 3600 if rate else 0
            print(f'[{done_n}/{len(tasks)}] {rid}  {secs}s  {note}   '
                  f'| {failed} failed | ETA {eta:.1f} h', flush=True)

    print(f'\nFinished. {done_n - failed} succeeded, {failed} failed.')
    print(f'  {CSV_WINDOW}')
    print(f'  {CSV_FULL}')

    # one workbook from the CSVs, for reading
    try:
        with open(CSV_WINDOW, newline='') as f:
            win = list(csv.DictReader(f))
        with open(CSV_FULL, newline='') as f:
            full = list(csv.DictReader(f))
        TDI.write_excel({'Window': win, 'Incl warmup': full},
                        os.path.join(RESULTS_DIR, 'batch_results.xlsx'))
    except Exception as e:
        print(f'  (could not write the workbook: {e} — the CSVs are complete)')


if __name__ == '__main__':
    main()
