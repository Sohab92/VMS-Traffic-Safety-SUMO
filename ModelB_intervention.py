"""
ModelB_intervention.py
======================
Model B from the roadmap — the Intervention Selection Model.

    "Model B: Intervention Selection Model.
     The input would be the current traffic condition.
     The output would be the recommended VMS message, recommended speed limit,
     or recommended following distance warning.
     ... if we want to call the study a decision-support system, this would
     make the framework much stronger."

Model A (Stage3_prediction.py) answers "how risky is this condition".
NSGA-II answers "what is the best trade-off in this condition".
Model B answers the operator's actual question: **what do I put on the sign?**

HOW IT IS BUILT
---------------
Two steps, and it matters that they are separate.

  1. LABELLING. For every traffic condition in the results, every candidate
     sign setting is scored with the DESIGN surrogate from Stage 3, and the
     best one is selected under a stated policy weight w:

         J = w x (normalised inefficiency) + (1 - w) x (normalised risk)

     w = 0   pure safety      w = 1   pure efficiency
     This produces a decision table: condition + policy -> recommended sign.

  2. LEARNING. A classifier is fitted on that table, so the system can answer
     for a condition that was never simulated. This is the part that makes it
     a model rather than a lookup, and it is validated by holding out whole
     Demand x Heavy x Weather conditions.

WHAT THIS MODEL IS NOT
----------------------
It is built on the Stage 3 surrogate, which is built on the batch results, so
it inherits whatever they get wrong. Two limits in particular follow the
recommendations wherever they are quoted:

  - The surrogate predicts a conflict RATE, not a crash rate. Nothing here is
    calibrated against observed collisions on this bridge, because no such data
    was available, so a recommendation is "fewer simulated conflicts", never
    "fewer crashes".
  - Compliance is treated as a condition, not a choice. A recommendation at
    100% compliance describes a situation an operator cannot create by putting
    up a sign.

The weight w is a POLICY CHOICE, not a result. The model reports the whole
range so the trade-off is visible; it does not pick w.

Compliance is an input here because it changes the answer. In live operation it
would have to be estimated rather than known, which is a limitation to state.

RUN IT
------
    python ModelB_intervention.py

Reads results/batch_results.csv. Writes results/modelB_intervention.xlsx.
"""
import os
import sys
import warnings

warnings.filterwarnings('ignore')

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    import numpy as np
    import pandas as pd
except ImportError:
    sys.exit('Needs pandas and numpy:  pip install pandas numpy scikit-learn')

HAVE_SKLEARN = True
try:
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.base import clone
except ImportError:
    HAVE_SKLEARN = False
    try:
        from simple_models import RandomForestRegressor
    except ImportError:
        sys.exit('Needs scikit-learn, or simple_models.py in this folder.')

try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False

RESULTS_CSV = os.path.join('results', 'batch_results.csv')
OUT_XLSX    = os.path.join('results', 'modelB_intervention.xlsx')

STRATEGIES = ['S0_NoVMS', 'S1_Speed', 'S2_Headway', 'S3_LaneCtrl',
              'S4_LargeVeh', 'S5_Combined']
USES_SPEED = {'S1_Speed', 'S4_LargeVeh', 'S5_Combined'}
USES_TAU   = {'S2_Headway', 'S5_Combined'}
NO_SIGN    = 'S0_NoVMS'
ROAD_LIMIT_KMH = 90

SPEED_LEVELS = [60, 70, 80, 90]
TAU_LEVELS   = [2.0]

# The safety objective is the PRIMARY conflict rate — the union of the TTC,
# MTTC and DRAC conflict EPISODES, not their sum: one interaction that meets
# two of the three criteria is one episode, not two. This is the same target
# Stage 3 predicts and NSGA-II optimises, so all three stages now share one
# safety definition. THW, PSD and PICUD remain supporting outputs.
SAFETY_TARGET     = 'Primary Episodes per 100vkm'
SAFETY_FALLBACK   = 'Any Episodes per 100vkm'
EFFICIENCY_TARGET = 'Avg Speed (m/s)'

GROUP_COLS = ['Demand Level (%)', 'Heavy Level', 'Weather']
WEIGHTS = [round(i / 10, 1) for i in range(11)]
SEED = 0

# The sign text for each strategy. Kept here rather than imported from
# Bridge_simulation, because that module needs SUMO installed and this one
# only reads a CSV.
MESSAGE = {
    'S0_NoVMS':    '(no sign)',
    'S1_Speed':    'Reduce your speed to {v:.0f} km/h on the bridge',
    'S2_Headway':  'Increase your following distance',
    'S3_LaneCtrl': 'Avoid unnecessary lane changes on the bridge',
    'S4_LargeVeh': 'Large vehicles use the right lane, max {v:.0f} km/h',
    'S5_Combined': 'Speed {v:.0f} / keep distance / avoid unnecessary '
                   'lane changes / large vehicles right',
}


def message_for(strategy, speed, weather, demand):
    """Must stay identical to Bridge_simulation.sign_text().

    The condition is a PREFIX on the strategy's own message, never a
    replacement: the displayed text has to name every action the model applies
    to a complying vehicle, and no action it does not apply. Note that `demand`
    arrives here as a percentage (120) where Bridge_simulation uses a fraction
    (1.2); that is the only difference.
    """
    if strategy == NO_SIGN:
        return MESSAGE[strategy]

    if strategy == 'S1_Speed' and speed >= 90:
        body = 'Speed harmonization is active at the bridge entrance'
    else:
        body = MESSAGE[strategy].format(v=speed)

    if weather == 'rainy_foggy':
        return f'Rain and fog - {body[0].lower()}{body[1:]}'
    if float(demand) >= 120:
        return f'Heavy traffic - {body[0].lower()}{body[1:]}'
    return body


def all_candidates():
    out = []
    for s in STRATEGIES:
        speeds = SPEED_LEVELS if s in USES_SPEED else [SPEED_LEVELS[0]]
        taus = TAU_LEVELS if s in USES_TAU else [TAU_LEVELS[0]]
        for sp in speeds:
            for t in taus:
                out.append((s, sp, t))
    return out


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


def fit_surrogates(df, safety_col, feats):
    """The same DESIGN models NSGA-II uses. Inputs are settable before a run."""
    X = pd.get_dummies(df[feats])
    models = {}
    for name, col in (('safety', safety_col), ('efficiency', EFFICIENCY_TARGET)):
        y = pd.to_numeric(df[col], errors='coerce')
        ok = y.notna()
        m, _ = _make_surrogate(SEED)
        m.fit(X[ok], y[ok])
        models[name] = m
        print(f'  {name:<11} surrogate fitted on {ok.sum()} runs, '
              f'R2 = {m.score(X[ok], y[ok]):.3f} (in-sample)')
    return models, list(X.columns)


def score_candidates(cands, models, columns, context, s0_compliance, has_tau):
    rows = []
    for strat, speed, tau in cands:
        r = dict(context)
        r['VMS Strategy'] = strat
        if strat == NO_SIGN:
            r['Compliance'] = s0_compliance
        r['VMS Speed'] = speed if strat in USES_SPEED else ROAD_LIMIT_KMH
        if has_tau:
            r['VMS Tau'] = tau if strat in USES_TAU else TAU_LEVELS[0]
        rows.append(r)
    X = pd.get_dummies(pd.DataFrame(rows)).reindex(columns=columns, fill_value=0)
    saf, _raw = predict_safety(models, X)
    return saf, models['efficiency'].predict(X)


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


# ── Tie-breaking ─────────────────────────────────────────────────────────────
# The weighted objective J can be exactly equal for several candidates, and at
# the ends of the weight range it routinely is: at w = 0 every candidate whose
# predicted conflict rate was clipped to the floor scores J = 0, and at w = 1
# every candidate at the fastest predicted speed does. np.argmin returns the
# FIRST of those, which is simply whichever the candidate list happened to put
# earliest — so the recommendation could be dominated by another candidate that
# was equally good on the objective being weighted and strictly better on the
# other one.
#
# Ties are resolved lexicographically: lowest predicted conflict rate first,
# then highest predicted speed. That ordering is correct at both ends. At w = 0
# the tie is on safety, so the speed rule decides; at w = 1 the tie is on speed,
# so the safety rule decides. A recommendation chosen this way cannot be
# dominated by another candidate in the same condition.
TIE_TOL = 1e-9


def pick_best(j, saf, eff):
    """Index of the best candidate under J, with ties resolved by the objectives.

    Returns the index into the candidate arrays. j, saf and eff must be numpy
    arrays of the same length.
    """
    tied = np.flatnonzero(j <= j.min() + TIE_TOL)
    if tied.size == 1:
        return int(tied[0])
    order = np.lexsort((-eff[tied], saf[tied]))
    return int(tied[order[0]])


def build_decision_table(df, models, columns, ctx_cols, s0_compliance, has_tau):
    """Step 1 — label every condition, at every policy weight."""
    cands = all_candidates()
    contexts = (df.loc[df['VMS Strategy'] != NO_SIGN, ctx_cols]
                  .drop_duplicates().sort_values(ctx_cols).to_dict('records'))
    print(f'\n{len(contexts)} conditions x {len(WEIGHTS)} policy weights '
          f'x {len(cands)} candidate signs')

    table = []
    for ctx in contexts:
        saf, eff = score_candidates(cands, models, columns, ctx,
                                    s0_compliance, has_tau)
        s_lo, s_hi = saf.min(), saf.max()
        e_lo, e_hi = eff.min(), eff.max()
        for w in WEIGHTS:
            ns = (saf - s_lo) / (s_hi - s_lo) if s_hi > s_lo else saf * 0
            ne = (eff - e_lo) / (e_hi - e_lo) if e_hi > e_lo else eff * 0
            j = w * (1 - ne) + (1 - w) * ns
            i = pick_best(np.asarray(j, dtype=float),
                          np.asarray(saf, dtype=float),
                          np.asarray(eff, dtype=float))
            strat, speed, tau = cands[i]
            table.append({
                **ctx,
                'w (efficiency weight)': w,
                'Recommended Strategy': strat,
                'Recommended Speed (km/h)': (speed if strat in USES_SPEED
                                             else ''),
                'Recommended Headway (s)': (tau if strat in USES_TAU else ''),
                'Sign Message': message_for(strat, speed, ctx.get('Weather'),
                                            ctx.get('Demand Level (%)', 0)),
                'Predicted Safety': round(float(saf[i]), 3),
                'Predicted Avg Speed (m/s)': round(float(eff[i]), 3),
                'J': round(float(j[i]), 4),
            })
    return pd.DataFrame(table)


def learn_selector(tbl, ctx_cols):
    """Step 2 — fit a classifier on the decision table and validate it by
    holding out whole traffic conditions."""
    feats = [c for c in ctx_cols] + ['w (efficiency weight)']
    X = pd.get_dummies(tbl[feats])
    groups = tbl[[c for c in GROUP_COLS if c in tbl.columns]] \
        .astype(str).agg(' | '.join, axis=1)

    models = {'Random Forest': RandomForestClassifier(
        n_estimators=300, random_state=SEED, n_jobs=-1)}
    if HAVE_XGB:
        models['XGBoost'] = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.1,
            random_state=SEED, verbosity=0)
    else:
        print('  (xgboost not installed — pip install xgboost to include it)')

    targets = {'Recommended Strategy': tbl['Recommended Strategy']}
    for col in ('Recommended Speed (km/h)', 'Recommended Headway (s)'):
        v = tbl[col].replace('', np.nan)
        if v.notna().any():
            targets[col] = tbl[col].astype(str)

    rows, fitted = [], {}
    n_groups = groups.nunique()
    for tname, y in targets.items():
        codes, labels = pd.factorize(y)
        for mname, mdl in models.items():
            accs = []
            for tr, te in GroupKFold(n_splits=min(6, n_groups)).split(
                    X, codes, groups):
                # XGBoost requires the training labels to be 0..k-1 with no
                # gaps. A fold whose training set is missing a class breaks
                # that, so relabel inside the fold and map back afterwards.
                present = np.unique(codes[tr])
                remap = {c: i for i, c in enumerate(present)}
                ytr = np.array([remap[c] for c in codes[tr]])
                m = clone(mdl)
                m.fit(X.iloc[tr], ytr)
                pred = present[m.predict(X.iloc[te])]
                accs.append(float((pred == codes[te]).mean()))
            m = clone(mdl)
            m.fit(X, codes)
            fitted[(tname, mname)] = (m, labels)
            rows.append({'Target': tname, 'Model': mname,
                         'Grouped CV accuracy': round(float(np.mean(accs)), 4),
                         'Grouped CV std': round(float(np.std(accs)), 4),
                         'Classes': len(labels),
                         'Majority-class baseline':
                             round(float(y.value_counts(normalize=True).iloc[0]), 4)})
            print(f'  {tname:<28} {mname:<14} '
                  f'grouped CV accuracy {np.mean(accs):.3f} '
                  f'(+-{np.std(accs):.3f})   '
                  f'baseline {y.value_counts(normalize=True).iloc[0]:.3f}')
    return pd.DataFrame(rows), fitted, list(X.columns)


def write_excel(sheets, filename):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment
        from openpyxl.utils import get_column_letter
    except ImportError:
        for name, rows in sheets.items():
            p = os.path.join('results',
                             f'modelB_{name.replace(" ", "_")}.csv')
            pd.DataFrame(rows).to_csv(p, index=False)
            print(f'  saved {p}')
        return
    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        rows = rows if isinstance(rows, list) else rows.to_dict('records')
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
                min(max(longest + 2, 10), 42)
    wb.save(filename)
    print(f'  saved {filename}')


def main():
    global SPEED_LEVELS, TAU_LEVELS
    if not os.path.exists(RESULTS_CSV):
        sys.exit(f'{RESULTS_CSV} not found — run run_batch.py first.')
    if not HAVE_SKLEARN:
        sys.exit('Model B needs scikit-learn:  pip install scikit-learn')

    df = pd.read_csv(RESULTS_CSV)
    print(f'\nLoaded {len(df)} runs from {RESULTS_CSV}')
    print(f'  backend: scikit-learn'
          f'{" + xgboost" if HAVE_XGB else " (xgboost not installed)"}')

    safety_col = (SAFETY_TARGET if SAFETY_TARGET in df.columns
                  else SAFETY_FALLBACK)
    if safety_col not in df.columns:
        sys.exit(f'Neither "{SAFETY_TARGET}" nor "{SAFETY_FALLBACK}" '
                 'is in the results.')

    feats = ['Demand Level (%)', 'Heavy Level', 'VMS Speed',
             'VMS Strategy', 'Compliance', 'Weather', 'AV Penetration']
    if 'AV Penetration' in df.columns:
        df['AV Penetration'] = pd.to_numeric(
            df['AV Penetration'], errors='coerce').fillna(0.0)
    else:
        df['AV Penetration'] = 0.0
    has_tau = 'VMS Tau' in df.columns and df['VMS Tau'].notna().any()
    if has_tau:
        feats.append('VMS Tau')

    df['VMS Speed'] = pd.to_numeric(
        df['VMS Speed'], errors='coerce').fillna(ROAD_LIMIT_KMH)
    sp = sorted(pd.to_numeric(
        df.loc[df['VMS Strategy'].isin(USES_SPEED), 'VMS Speed'],
        errors='coerce').dropna().unique().tolist())
    if sp:
        SPEED_LEVELS = [int(v) for v in sp]
    if has_tau:
        df['VMS Tau'] = pd.to_numeric(df['VMS Tau'], errors='coerce')
        tl = sorted(df.loc[df['VMS Strategy'].isin(USES_TAU),
                           'VMS Tau'].dropna().unique().tolist())
        if tl:
            TAU_LEVELS = [float(v) for v in tl]
        df['VMS Tau'] = df['VMS Tau'].fillna(TAU_LEVELS[0])
    print(f'  advisory speeds  : {SPEED_LEVELS} km/h')
    print(f'  advisory headways: {TAU_LEVELS} s')

    s0 = pd.to_numeric(df.loc[df['VMS Strategy'] == NO_SIGN, 'Compliance'],
                       errors='coerce').dropna().unique()
    s0_compliance = float(s0[0]) if len(s0) else 1.0

    print('\nStep 1 — fitting the DESIGN surrogates')
    models, columns = fit_surrogates(df, safety_col, feats)

    # AV penetration is a condition the operator reads, not one they set, so
    # it joins weather and compliance as part of the context the recommended
    # sign has to respond to.
    ctx_cols = [c for c in ('Demand Level (%)', 'Heavy Level', 'Weather',
                            'Compliance', 'AV Penetration')
                if c in df.columns]
    tbl = build_decision_table(df, models, columns, ctx_cols,
                              s0_compliance, has_tau)
    print(f'  decision table: {len(tbl)} rows')

    print('\nStep 2 — learning the selector, validated on unseen conditions')
    scores, fitted, _ = learn_selector(tbl, ctx_cols)

    share = (tbl['Recommended Strategy'].value_counts(normalize=True)
             .rename('share').reset_index())
    share.columns = ['VMS Strategy', 'Share of recommendations']
    print('\nWhich sign gets recommended, across all conditions and weights:')
    for _, r in share.iterrows():
        bar = '#' * int(round(40 * r['Share of recommendations']))
        print(f"  {r['VMS Strategy']:<14}{r['Share of recommendations']:7.1%}  {bar}")

    by_w = (tbl.groupby(['w (efficiency weight)', 'Recommended Strategy'])
              .size().rename('n').reset_index())

    os.makedirs('results', exist_ok=True)
    write_excel({
        'Decision table': tbl,
        'Selector accuracy': scores,
        'Recommendation share': share,
        'By policy weight': by_w,
    }, OUT_XLSX)

    clip_report()

    print('\nDone.')
    print('  "Decision table" is Model B\'s output: for each traffic condition')
    print('  and each policy weight, the sign to display.')
    print('  "Selector accuracy" is how well a classifier reproduces that')
    print('  mapping for conditions it has never seen — the number that says')
    print('  whether this generalises or is only a lookup table.\n')
    print('  NOTE: built on the Stage 3 surrogate, which is built on the')
    print('  batch, so it inherits whatever they get wrong. The surrogate')
    print('  predicts a CONFLICT rate, not a crash rate — nothing here is')
    print('  calibrated against observed collisions on this bridge. And')
    print('  compliance is a condition, not a dial: a recommendation at 100%')
    print('  compliance describes a situation a sign cannot by itself create.\n')


if __name__ == '__main__':
    main()
