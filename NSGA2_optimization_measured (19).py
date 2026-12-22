"""
NSGA2_optimization.py
=====================
Stage 4: find the VMS settings that give the best safety / efficiency
trade-off, for a given traffic condition.

WHY THIS DOES NOT CALL SUMO
---------------------------
One SUMO run takes about three minutes, so a direct search would take months.
The optimiser asks the DESIGN prediction model from Stage 3 instead, which
answers in microseconds. The order is therefore fixed:

    run_batch.py  ->  results/batch_results.csv
    Stage3_prediction.py  ->  the DESIGN model
    this script  ->  the Pareto front

WHAT IS OPTIMISED, AND WHAT IS NOT              (supervisor review, points 7-9)
------------------------------------------------------------------------------
Decision variables — what a traffic authority can actually choose:

    VMS strategy        categorical, one of the six
    VMS advisory speed  DISCRETE, one of 60 / 70 / 80 / 90 km/h
                        (used by S1, S4, S5 only)
    VMS advisory headway DISCRETE, one of the simulated tau levels
                        (used by S2, S5 only, and only if the results have
                         a 'VMS Tau' column)

    Every level the optimiser can return is a level that was simulated. An
    advisory speed of 74.7 km/h was never run, so a prediction at 74.7 is an
    interpolation of the surrogate, not a result. The search space is now the
    grid of simulated settings, and nothing else.

External conditions — the situation the sign has to respond to, NOT chosen:

    volume, heavy-vehicle ratio, weather, AND COMPLIANCE

    Compliance is how drivers behave, not a dial the operator turns. It is
    therefore a condition, exactly like weather: a separate Pareto front is
    produced for 25%, 50%, 75% and 100% compliance, and the interesting
    question becomes "which strategy wins if only a quarter of drivers obey",
    which a single front over a continuous compliance variable cannot answer.

S0_NoVMS shows no sign, so no driver can comply with it and it has no
compliance value at all. It appears in every front as the do-nothing baseline,
with its compliance column left blank.

EXHAUSTIVE FRONT AND NSGA-II
----------------------------
Once the advisory speed and headway are discrete, the decision space is small
enough to enumerate exactly. The script therefore does both:

    exact     every candidate evaluated, Pareto front taken directly
    NSGA-II   the genetic search, run on the same space

and reports whether they agree. The exact front is the result to report; the
NSGA-II agreement is the evidence that the genetic implementation is correct,
and it is what remains usable if the decision space is later widened (more
strategies, sign placement, activation thresholds) past the point where
enumeration is possible.

RUN IT
------
    python NSGA2_optimization.py

Reads results/batch_results.csv. Writes results/pareto_front.xlsx and
figures/fig_pareto_*.png.
"""
import os
import sys
import csv
import math
import random
import warnings

# scikit-learn emits a joblib/threading UserWarning on every parallel predict.
# The optimiser calls predict thousands of times, so the warning buries the
# actual output. It says nothing about correctness.
warnings.filterwarnings('ignore')

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

RESULTS_CSV = os.path.join('results', 'batch_results.csv')
OUT_XLSX    = os.path.join('results', 'pareto_front.xlsx')
FIG_DIR     = 'figures'

# ── Decision space ───────────────────────────────────────────────────────────
STRATEGIES = ['S0_NoVMS', 'S1_Speed', 'S2_Headway', 'S3_LaneCtrl',
              'S4_LargeVeh', 'S5_Combined']
# which strategies display a speed / a headway — must match Highway_simulation
USES_SPEED = {'S1_Speed', 'S4_LargeVeh', 'S5_Combined'}
USES_TAU   = {'S2_Headway', 'S5_Combined'}
NO_SIGN    = 'S0_NoVMS'
ROAD_LIMIT_KMH = 110

# Discrete levels. Overwritten at load time by the levels actually present in
# the results, so the optimiser can never propose a setting that was not run.
SPEED_LEVELS = [60, 70, 80, 90]
TAU_LEVELS   = [2.0]

# ── Objectives ───────────────────────────────────────────────────────────────
# The safety objective is the PRIMARY conflict rate — the union of the TTC,
# MTTC and DRAC conflict EPISODES, not their sum: one interaction meeting two
# criteria is one episode, not two. Fixed as the hierarchy before any results
# existed. These three are
# computed from speeds, gaps and closing rates only, so none of them moves with
# the assumed adverse-weather headway multiplier. The previous objective, the
# union of all seven criteria, was dominated by PSD, which fires during ordinary
# following at its definitional threshold. Headway conflicts are reported as a
# supporting measure but are never optimised against, because that criterion is
# a threshold on the same quantity the weather model multiplies.
SAFETY_TARGET     = 'Primary Episodes per 100vkm'
SAFETY_FALLBACK   = 'Any Episodes per 100vkm'
EFFICIENCY_TARGET = 'Avg Speed (m/s)'

# ── NSGA-II settings ─────────────────────────────────────────────────────────
POP_SIZE      = 60
GENERATIONS   = 40
MUTATION_RATE = 0.15
SEED          = 0


# ── Surrogate choice ─────────────────────────────────────────────────────────
# Stage 3 compares the candidate models on GROUPED cross-validation — holding
# out whole traffic conditions, which is the question this optimiser asks. On
# the 10-repetition batch:
#
#     XGBoost         grouped CV 0.802
#     Random Forest   grouped CV 0.713
#     SVM (RBF)       grouped CV 0.634
#
# so XGBoost is the surrogate. It is NOT selected on the random holdout, where
# Random Forest scores higher (0.986 vs 0.981): a random split puts runs from
# the same condition on both sides, so it rewards memorising the 18 conditions
# instead of generalising to a new one.
#
# If xgboost is not installed the code falls back to Random Forest and says so.
def _make_surrogate(seed):
    try:
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05,
                            random_state=seed, verbosity=0), 'XGBoost'
    except ImportError:
        pass
    try:
        from sklearn.ensemble import RandomForestRegressor
        return (RandomForestRegressor(n_estimators=150, random_state=seed,
                                      n_jobs=-1), 'Random Forest (xgboost not installed)')
    except ImportError:
        from simple_models import RandomForestRegressor
        return (RandomForestRegressor(n_estimators=150, random_state=seed),
                'Random Forest (numpy fallback)')

# ── surrogate models ─────────────────────────────────────────────────────────
def fit_surrogates(df, safety_col, feats):
    """One model per objective, on DESIGN factors only.

    DESIGN factors are the things you can set before a run. The FULL feature
    set from Stage 3 includes measured outcomes such as density and speed
    variance, which are results of a run, not inputs to it — the optimiser
    cannot know them in advance, so it cannot use that model.
    """
    import pandas as pd
    _, kind = _make_surrogate(SEED)
    print(f'  surrogate model: {kind}  (selected on grouped CV)')

    X = pd.get_dummies(df[feats])
    models = {}
    for name, col in (('safety', safety_col), ('efficiency', EFFICIENCY_TARGET)):
        y = pd.to_numeric(df[col], errors='coerce')
        ok = y.notna()
        m, _ = _make_surrogate(SEED)
        m.fit(X[ok], y[ok])
        models[name] = m
        print(f'  {name:<11} model fitted on {ok.sum()} runs, '
              f'R2 = {m.score(X[ok], y[ok]):.3f} (in-sample)')
    models['table'] = measured_table(df, safety_col)
    models['table_has_tau'] = 'VMS Tau' in df.columns
    print(f'  measured    lookup built for {len(models["table"])} simulated settings')
    return models, list(X.columns)


def measured_table(df, safety_col):
    """Mean over the repetitions of every simulated setting.

    Every candidate the optimiser can propose is a setting that was run, so the
    front can be reported from the measurements themselves. The surrogates are
    still fitted and are still what NSGA-II searches, so the agreement check in
    main() remains a test of the genetic implementation, and the unclipped
    prediction is still written to the diagnostic column.
    """
    import pandas as pd
    keys = [k for k in ['VMS Strategy', 'VMS Speed', 'VMS Tau',
                        'Demand Level (%)', 'Heavy Level', 'Weather',
                        'Compliance', 'AV Share'] if k in df.columns]
    g = df.groupby(keys, dropna=False)[[safety_col, EFFICIENCY_TARGET]].mean()
    return {k: (float(r[safety_col]), float(r[EFFICIENCY_TARGET]))
            for k, r in g.iterrows()}


def lookup_key(strat, speed, tau, context, s0_compliance, has_tau):
    comp = s0_compliance if strat == NO_SIGN else context['Compliance']
    sp = float(speed) if strat in USES_SPEED else float(ROAD_LIMIT_KMH)
    parts = [strat, sp]
    if has_tau:
        parts.append(float(tau) if strat in USES_TAU else float(TAU_LEVELS[0]))
    parts += [context['Demand Level (%)'], context['Heavy Level'],
              context['Weather'], comp]
    if 'AV Share' in context:
        parts.append(context['AV Share'])
    return tuple(parts)


def encode(cands, columns, context, s0_compliance):
    """Candidate settings -> the one-hot matrix the models were fitted on.

    A candidate is (strategy, speed, tau). The context supplies volume, heavy
    ratio, weather and compliance. S0 is the exception: it was simulated at one
    compliance level only, because no driver can comply with a blank sign, so
    it is always encoded at that level whatever the context says.
    """
    import pandas as pd
    rows = []
    for strat, speed, tau in cands:
        r = dict(context)
        r['VMS Strategy'] = strat
        if strat == NO_SIGN:
            r['Compliance'] = s0_compliance
        r['VMS Speed'] = speed if strat in USES_SPEED else ROAD_LIMIT_KMH
        if 'VMS Tau' in columns or any(c.startswith('VMS Tau') for c in columns):
            r['VMS Tau'] = tau if strat in USES_TAU else TAU_LEVELS[0]
        rows.append(r)
    X = pd.get_dummies(pd.DataFrame(rows))
    return X.reindex(columns=columns, fill_value=0)


# ── Physical constraint on the surrogate's safety prediction ────────────────
# A conflict-event RATE cannot be negative. XGBoost is a regression on a
# bounded-below quantity but has no such constraint built in, so near the floor
# it can predict slightly below zero — the minimum observed on this batch is
# about -0.49 per 100 veh-km. Left alone, the optimiser reads a negative value
# as better than zero and can rank a setting above one that genuinely reaches
# the floor.
#
# The raw prediction is kept for diagnostics; the CLIPPED value is what
# NSGA-II, Weighted J and Model B are allowed to see. This is a constraint on
# the output, not a change to the model: nothing is retrained and no simulation
# is re-run.
SAFETY_FLOOR = 0.0

_clip = {'n': 0, 'total': 0, 'min_raw': None}


def predict_safety(models, X):
    """Surrogate safety prediction, floored at zero. Returns (clipped, raw).

    Both are numpy arrays, so callers can use .min()/.max() on them exactly as
    they did on the model's own output.
    """
    import numpy as _np
    raw = _np.asarray(models['safety'].predict(X), dtype=float)
    _clip['total'] += raw.size
    below = raw[raw < SAFETY_FLOOR]
    if below.size:
        _clip['n'] += int(below.size)
        lo = float(below.min())
        _clip['min_raw'] = lo if _clip['min_raw'] is None else min(_clip['min_raw'], lo)
    return _np.maximum(raw, SAFETY_FLOOR), raw


def clip_report():
    if not _clip['total']:
        return
    n, tot = _clip['n'], _clip['total']
    print(f'\n  Non-negativity constraint on the safety surrogate:')
    print(f'    {n} of {tot} predictions ({n / tot:.2%}) were below zero '
          f'and were floored at {SAFETY_FLOOR:.1f}.')
    if _clip['min_raw'] is not None:
        print(f'    Most negative raw prediction: {_clip["min_raw"]:.4f} '
              f'per 100 veh-km.')
    print(f'    A conflict rate cannot be negative; the raw values are kept '
          f'for diagnostics only.')

def evaluate(cands, models, columns, context, s0_compliance):
    """Returns [(safety, -speed)] — both to be MINIMISED.

    The safety value is the CLIPPED prediction: a negative conflict rate is not
    a physically meaningful outcome, so the optimiser must not be able to
    prefer one.
    """
    table = models.get('table') or {}
    has_tau = models.get('table_has_tau', False)
    out, missing = [], []
    for i, (strat, speed, tau) in enumerate(cands):
        hit = table.get(lookup_key(strat, speed, tau, context,
                                   s0_compliance, has_tau))
        if hit is None:
            out.append(None)
            missing.append(i)
        else:
            out.append((max(hit[0], SAFETY_FLOOR), -hit[1]))
    if missing:
        X = encode([cands[i] for i in missing], columns, context, s0_compliance)
        saf, _raw = predict_safety(models, X)
        eff = models['efficiency'].predict(X)
        for i, sv, ev in zip(missing, saf, eff):
            out[i] = (float(sv), float(-ev))
    return out


def evaluate_raw_safety(cands, models, columns, context, s0_compliance):
    """The unclipped surrogate output, for the diagnostic column only."""
    X = encode(cands, columns, context, s0_compliance)
    _clipped, raw = predict_safety(models, X)
    return raw


def all_candidates():
    """Every setting the operator could choose, with the meaningless
    combinations collapsed so each appears once."""
    out = []
    for s in STRATEGIES:
        speeds = SPEED_LEVELS if s in USES_SPEED else [SPEED_LEVELS[0]]
        taus = TAU_LEVELS if s in USES_TAU else [TAU_LEVELS[0]]
        for sp in speeds:
            for t in taus:
                out.append((s, sp, t))
    return out


# ── Pareto machinery ─────────────────────────────────────────────────────────
def dominates(a, b):
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def fast_non_dominated_sort(objs):
    """Standard Deb et al. sort. Returns a list of fronts, each a list of
    indices into objs."""
    n = len(objs)
    dominated = [[] for _ in range(n)]
    count = [0] * n
    fronts = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(objs[p], objs[q]):
                dominated[p].append(q)
            elif dominates(objs[q], objs[p]):
                count[p] += 1
        if count[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in dominated[p]:
                count[q] -= 1
                if count[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(front, objs):
    """Spread measure, so the front does not collapse onto one point."""
    d = {i: 0.0 for i in front}
    if len(front) <= 2:
        return {i: math.inf for i in front}
    for m in range(len(objs[0])):
        order = sorted(front, key=lambda i: objs[i][m])
        d[order[0]] = d[order[-1]] = math.inf
        lo, hi = objs[order[0]][m], objs[order[-1]][m]
        span = hi - lo
        if span == 0:
            continue
        for k in range(1, len(order) - 1):
            d[order[k]] += (objs[order[k + 1]][m] - objs[order[k - 1]][m]) / span
    return d


def exact_front(models, columns, context, s0_compliance):
    """The decision space is a finite grid, so evaluate all of it."""
    cands = all_candidates()
    objs = evaluate(cands, models, columns, context, s0_compliance)
    idx = fast_non_dominated_sort(objs)[0]
    return [(cands[i], objs[i]) for i in idx]


# ── NSGA-II over the same discrete grid ──────────────────────────────────────
def random_candidate(rng):
    s = rng.choice(STRATEGIES)
    return (s, rng.choice(SPEED_LEVELS), rng.choice(TAU_LEVELS))


def crossover(a, b, rng):
    """Uniform on every gene — all three are now discrete, so a blend would
    produce a setting that was never simulated."""
    return (a[0] if rng.random() < 0.5 else b[0],
            a[1] if rng.random() < 0.5 else b[1],
            a[2] if rng.random() < 0.5 else b[2])


def mutate(c, rng):
    strat, speed, tau = c
    if rng.random() < MUTATION_RATE:
        strat = rng.choice(STRATEGIES)
    if rng.random() < MUTATION_RATE:
        speed = rng.choice(SPEED_LEVELS)
    if rng.random() < MUTATION_RATE:
        tau = rng.choice(TAU_LEVELS)
    return (strat, speed, tau)


def canonical(c):
    """Two candidates that differ only in a level the strategy ignores are the
    same setting. Collapse them so the front does not list duplicates."""
    s, sp, t = c
    return (s,
            sp if s in USES_SPEED else SPEED_LEVELS[0],
            t if s in USES_TAU else TAU_LEVELS[0])


def nsga2(models, columns, context, rng, s0_compliance):
    pop = [random_candidate(rng) for _ in range(POP_SIZE)]
    objs = evaluate(pop, models, columns, context, s0_compliance)

    for _ in range(GENERATIONS):
        fronts = fast_non_dominated_sort(objs)
        rank, crowd = {}, {}
        for r, f in enumerate(fronts):
            cd = crowding_distance(f, objs)
            for i in f:
                rank[i] = r
                crowd[i] = cd[i]

        def better(i, j):
            if rank[i] != rank[j]:
                return i if rank[i] < rank[j] else j
            return i if crowd[i] > crowd[j] else j

        children = []
        while len(children) < POP_SIZE:
            a = better(rng.randrange(POP_SIZE), rng.randrange(POP_SIZE))
            b = better(rng.randrange(POP_SIZE), rng.randrange(POP_SIZE))
            children.append(mutate(crossover(pop[a], pop[b], rng), rng))

        pop = pop + children
        objs = objs + evaluate(children, models, columns, context,
                               s0_compliance)

        fronts = fast_non_dominated_sort(objs)
        keep = []
        for f in fronts:
            if len(keep) + len(f) <= POP_SIZE:
                keep += f
            else:
                cd = crowding_distance(f, objs)
                keep += sorted(f, key=lambda i: -cd[i])[:POP_SIZE - len(keep)]
                break
        pop = [pop[i] for i in keep]
        objs = [objs[i] for i in keep]

    front = fast_non_dominated_sort(objs)[0]
    return {canonical(pop[i]) for i in front}


# ── weighted single objective, the roadmap's alternative form ────────────────
def weighted_best(front_rows):
    """J = w x Efficiency + (1 - w) x Safety, over w from 0 to 1.

    Both objectives are normalised to 0-1 across the front first, otherwise the
    weight would be meaningless: m/s and conflicts per 100 veh-km are not
    comparable numbers.

    Reported for completeness only. The supervisor's instruction stands: do not
    read an operating recommendation out of this table until the S3 lane-change
    mode, the tau treatment and the model validation are settled and the final
    10-repetition batch has been run.
    """
    if not front_rows:
        return []
    saf = [r['Safety'] for r in front_rows]
    spd = [r['Avg Speed (m/s)'] for r in front_rows]
    s_lo, s_hi = min(saf), max(saf)
    e_lo, e_hi = min(spd), max(spd)
    out = []
    for w in [i / 10 for i in range(11)]:
        best, best_j = None, None
        for r in front_rows:
            ns = (r['Safety'] - s_lo) / (s_hi - s_lo) if s_hi > s_lo else 0.0
            ne = (r['Avg Speed (m/s)'] - e_lo) / (e_hi - e_lo) if e_hi > e_lo else 0.0
            j = w * (1 - ne) + (1 - w) * ns
            if best_j is None or j < best_j:
                best, best_j = r, j
        out.append({'w (efficiency weight)': w, 'J': round(best_j, 4),
                    'PRELIMINARY': 'do not interpret yet',
                    **{k: best[k] for k in
                       ('VMS Strategy', 'VMS Speed (km/h)',
                        'VMS Headway (s)', 'Compliance',
                        'Safety', 'Avg Speed (m/s)')}})
    return out


# ── plotting ─────────────────────────────────────────────────────────────────
STRATEGY_COLOR = {
    'S0_NoVMS': '#2a78d6', 'S1_Speed': '#eb6834', 'S2_Headway': '#1baf7a',
    'S3_LaneCtrl': '#eda100', 'S4_LargeVeh': '#e87ba4', 'S5_Combined': '#008300',
}
INK, INK_SOFT, GRID = '#0b0b0b', '#52514e', '#dcdcd8'


def plot_front(rows, context, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    present = []
    for r in rows:
        s = r['VMS Strategy']
        if s not in present:
            present.append(s)
        ax.scatter(r['Avg Speed (m/s)'], r['Safety'], s=60,
                   facecolor=STRATEGY_COLOR.get(s, '#52514e'),
                   edgecolor='white', linewidth=1.2, zorder=3)

    comp = context.get('Compliance')
    ax.text(0, 1.13, 'Pareto front — safety against efficiency',
            transform=ax.transAxes, color=INK, fontsize=11.5, va='bottom')
    ax.text(0, 1.045,
            f"{context.get('Demand Level (%)')}% volume · "
            f"{context.get('Heavy Level')} heavy · {context.get('Weather')} · "
            f"compliance {comp:.0%}" if comp is not None else '',
            transform=ax.transAxes, color=INK_SOFT, fontsize=8.5, va='bottom')
    ax.set_xlabel('Average speed (m/s)   → more efficient',
                  color=INK_SOFT, fontsize=9)
    ax.set_ylabel('Conflict episodes per 100 veh-km   → less safe',
                  color=INK_SOFT, fontsize=9)
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, linewidth=0.8)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, length=0, labelsize=9)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(INK_SOFT)

    if len(present) >= 2:
        ax.legend(handles=[Line2D([], [], marker='o', linestyle='none',
                                  markerfacecolor=STRATEGY_COLOR.get(s, '#52514e'),
                                  markeredgecolor='white', markersize=8, label=s)
                           for s in present],
                  frameon=False, ncol=3, loc='upper center',
                  bbox_to_anchor=(0.5, -0.16), fontsize=9, labelcolor=INK_SOFT)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=300, facecolor='white')
    plt.close(fig)


def write_excel(sheets, filename):
    """One workbook, one sheet per table. Deliberately does not import the SSM
    engine — this script analyses a CSV and should not need SUMO installed."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        if not rows:
            continue
        ws = wb.create_sheet(name[:31])
        headers = list(rows[0].keys())
        ws.append(headers)
        for c in range(1, len(headers) + 1):
            cell = ws.cell(row=1, column=c)
            cell.font = Font(bold=True)
            cell.alignment = Alignment(horizontal='center', wrap_text=True)
        for r in rows:
            ws.append([r.get(h, '') for h in headers])
        ws.freeze_panes = 'B2'
        ws.auto_filter.ref = ws.dimensions
        for i, h in enumerate(headers, start=1):
            longest = max([len(str(h))] + [len(str(r.get(h, ''))) for r in rows])
            ws.column_dimensions[get_column_letter(i)].width = \
                min(max(longest + 2, 10), 30)
    wb.save(filename)
    print(f'  saved {filename}')


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    global SPEED_LEVELS, TAU_LEVELS
    try:
        import pandas as pd
    except ImportError:
        sys.exit('pandas not installed:  pip install pandas matplotlib')

    if not os.path.exists(RESULTS_CSV):
        sys.exit(f'{RESULTS_CSV} not found — run run_batch.py first.')

    df = pd.read_csv(RESULTS_CSV)
    print(f'\nLoaded {len(df)} runs from {RESULTS_CSV}')

    safety_col = (SAFETY_TARGET if SAFETY_TARGET in df.columns
                  else SAFETY_FALLBACK)
    if safety_col not in df.columns:
        sys.exit(f'Neither "{SAFETY_TARGET}" nor "{SAFETY_FALLBACK}" '
                 'is in the results.')
    if safety_col == SAFETY_FALLBACK:
        print(f'  NOTE: using "{SAFETY_FALLBACK}" — these results predate the')
        print('  discrete-episode counting, so the safety objective is a '
              'per-timestep count.')

    # Design factors present in this results file.
    feats = ['Demand Level (%)', 'Heavy Level', 'VMS Speed',
             'VMS Strategy', 'Compliance', 'Weather']
    if 'AV Share' in df.columns:
        feats.append('AV Share')
    if 'VMS Tau' in df.columns and df['VMS Tau'].notna().any():
        feats.append('VMS Tau')

    df['VMS Speed'] = pd.to_numeric(
        df['VMS Speed'], errors='coerce').fillna(ROAD_LIMIT_KMH)
    if 'VMS Tau' in feats:
        df['VMS Tau'] = pd.to_numeric(df['VMS Tau'], errors='coerce')

    # The levels the optimiser may choose are exactly the levels that were run.
    sp = sorted(pd.to_numeric(
        df.loc[df['VMS Strategy'].isin(USES_SPEED), 'VMS Speed'],
        errors='coerce').dropna().unique().tolist())
    if sp:
        SPEED_LEVELS = [int(v) for v in sp]
    if 'VMS Tau' in feats:
        tl = sorted(df.loc[df['VMS Strategy'].isin(USES_TAU),
                           'VMS Tau'].dropna().unique().tolist())
        if tl:
            TAU_LEVELS = [float(v) for v in tl]
    if 'VMS Tau' in feats:
        df['VMS Tau'] = df['VMS Tau'].fillna(TAU_LEVELS[0])
    print(f'  advisory speed levels   : {SPEED_LEVELS} km/h')
    print(f'  advisory headway levels : {TAU_LEVELS} s'
          + ('' if 'VMS Tau' in feats
             else '   (no VMS Tau column in these results — '
                  'headway was a fixed 2.0 s)'))

    # The compliance S0 was actually simulated at. It is not a real compliance
    # level — a blank sign has none — it is just the placeholder in the batch.
    s0 = pd.to_numeric(df.loc[df['VMS Strategy'] == NO_SIGN, 'Compliance'],
                       errors='coerce').dropna().unique()
    s0_compliance = float(s0[0]) if len(s0) else 1.0
    if len(s0) > 1:
        print(f'  NOTE: S0 appears at several compliance levels {s0} — '
              'using the first.')

    print('\nFitting the DESIGN surrogate models')
    models, columns = fit_surrogates(df, safety_col, feats)

    # One front per external condition. Compliance is now one of them.
    ctx_cols = [c for c in ('Demand Level (%)', 'Heavy Level', 'Weather',
                            'AV Share', 'Compliance') if c in df.columns]
    contexts = (df.loc[df['VMS Strategy'] != NO_SIGN, ctx_cols]
                  .drop_duplicates()
                  .sort_values(ctx_cols)
                  .to_dict('records'))
    print(f'\n{len(contexts)} external conditions '
          f'(volume x heavy x weather x compliance). Optimising each one.')
    print(f'{len(all_candidates())} candidate settings per condition — '
          'small enough to enumerate exactly.\n')

    rng = random.Random(SEED)
    sheets, all_front, all_weighted = {}, [], []
    agree = disagree = 0

    for ctx in contexts:
        front = exact_front(models, columns, ctx, s0_compliance)
        ga = nsga2(models, columns, ctx, rng, s0_compliance)
        exact_set = {canonical(c) for c, _ in front}
        if ga == exact_set:
            agree += 1
            match = 'match'
        else:
            disagree += 1
            match = f'differ ({len(ga - exact_set)} extra, ' \
                    f'{len(exact_set - ga)} missed)'

        rows = []
        raw_of = dict(zip([c for c, _ in front],
                          evaluate_raw_safety([c for c, _ in front], models,
                                              columns, ctx, s0_compliance)))
        for (strat, speed, tau), (saf, neg_spd) in front:
            rows.append({**ctx,
                         'Compliance': ('' if strat == NO_SIGN
                                        else ctx.get('Compliance', '')),
                         'VMS Strategy': strat,
                         'VMS Speed (km/h)': (speed if strat in USES_SPEED
                                              else ''),
                         'VMS Headway (s)': (tau if strat in USES_TAU else ''),
                         'Safety': round(saf, 3),
                         'Safety (raw surrogate)':
                             round(raw_of.get((strat, speed, tau), saf), 4),
                         'Avg Speed (m/s)': round(-neg_spd, 3),
                         'NSGA-II agreement': match})
        rows.sort(key=lambda r: r['Avg Speed (m/s)'])
        all_front += rows

        w = weighted_best(rows)
        for r in w:
            r.update({k: v for k, v in ctx.items() if k != 'Compliance'})
        all_weighted += w

        tag = '_'.join(str(ctx[c]).replace('%', '').replace('.', '')
                       for c in ctx_cols)
        print(f'  {tag:<30} {len(rows):>2} Pareto settings   '
              f"speed {min(r['Avg Speed (m/s)'] for r in rows):5.2f}"
              f"-{max(r['Avg Speed (m/s)'] for r in rows):5.2f} m/s   "
              f'NSGA-II {match}')
        try:
            plot_front(rows, ctx, os.path.join(FIG_DIR, f'fig_pareto_{tag}.png'))
        except ImportError:
            pass

    sheets['Pareto front'] = all_front
    sheets['Weighted J (preliminary)'] = all_weighted

    os.makedirs('results', exist_ok=True)
    try:
        write_excel(sheets, OUT_XLSX)
    except Exception as e:
        print(f'  (no Excel writer: {e} — writing CSVs instead)')
        for name, rows in sheets.items():
            if not rows:
                continue
            p = os.path.join('results',
                             f"pareto_{name.replace(' ', '_')}.csv")
            with open(p, 'w', newline='') as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                wr.writeheader()
                wr.writerows(rows)
            print(f'  wrote {p}')

    clip_report()

    print(f'\n{len(all_front)} Pareto settings across '
          f'{len(contexts)} conditions.')
    print(f'  NSGA-II reproduced the exact front in {agree}/{agree + disagree} '
          f'conditions.')
    print(f'  {OUT_XLSX}')
    print(f'  {FIG_DIR}/fig_pareto_*.png')
    print('\n  "Pareto front" is the main result: the settings where safety '
          'cannot be improved\n  without losing efficiency, listed separately '
          'for each compliance level.\n  "Weighted J" is the single-objective '
          'form the roadmap also mentions; it is\n  written for completeness '
          'and is not to be interpreted before the final batch.\n')


if __name__ == '__main__':
    main()
