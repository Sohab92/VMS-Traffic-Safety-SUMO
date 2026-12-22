"""
Stage3_prediction.py
====================
Stage 3 of the plan: prediction and decision mechanism.

Reads the results produced by run_batch.py. Does NOT run SUMO.

    python Stage3_prediction.py

Two parts, matching the plan:

  1. THRESHOLD-BASED RISK
     "if TTC < 2 s ... if DRAC > 3.35 ... if THW < 1.5 ... if speed standard
     deviation is high" — each run is labelled risky or not by these rules,
     and the rules are combined into a risk score.

  2. PREDICTION MODELS
     Multiple Linear Regression, Random Forest, XGBoost, SVM and Gaussian
     Process Regression are fitted and compared, and the variable importance
     is reported — "understand which variables affect safety risk the most".

TWO FEATURE SETS, and why it matters
------------------------------------
The plan lists volume, speed, speed std, heavy ratio, density, VMS strategy,
compliance, weather and lane-changing rate as Model A inputs. But half of those
are RESULTS of a run, not settings you choose: you cannot know the average
speed or the lane-changing rate before running the simulation.

  DESIGN  — only what you set: volume, heavy ratio, speed limit, VMS strategy,
            compliance, weather. This model can predict risk for a condition
            that has never been simulated, and it is the ONLY model NSGA-II
            can use, because the optimiser can only choose design factors.

  FULL    — design factors plus the measured traffic state. Explains more of
            the variance and answers "which variables affect risk", but cannot
            forecast, because its inputs are outputs.

Both are fitted. Report both: the FULL model for the explanation, the DESIGN
model for the optimisation stage.

THREE SAFETY INDICATORS
-----------------------
    python Stage3_prediction.py                     all three, one after another
    python Stage3_prediction.py --target conflict   primary conflict episodes
    python Stage3_prediction.py --target harsh      moderate + severe deceleration
    python Stage3_prediction.py --target collision  run with at least one collision

Each indicator writes its own workbook, results/stage3_prediction_<target>.xlsx.
"""
import os
import sys
import argparse
import warnings

warnings.filterwarnings('ignore')

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)

try:
    import numpy as np
    import pandas as pd
except ImportError:
    sys.exit('Needs pandas and numpy:  pip install pandas numpy scikit-learn')

# scikit-learn if it is installed, otherwise the numpy implementations in
# simple_models.py. Both give the same calls, so nothing below changes.
HAVE_SKLEARN = True
try:
    from sklearn.model_selection import (train_test_split, cross_val_score,
                                         KFold, GroupKFold, LeaveOneGroupOut)
    from sklearn.base import clone
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.svm import SVR
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    from sklearn.metrics import r2_score, mean_absolute_error
    from sklearn.inspection import permutation_importance
    BACKEND = 'scikit-learn'
except ImportError:
    HAVE_SKLEARN = False
    try:
        from simple_models import (LinearRegression, RandomForestRegressor,
                                   GradientBoostingRegressor,
                                   train_test_split, r2_score,
                                   permutation_importance, BACKEND)
    except ImportError:
        sys.exit('Needs either scikit-learn, or simple_models.py in this '
                 'folder.')

    def mean_absolute_error(a, b):
        return float(np.mean(np.abs(np.asarray(a, dtype=float)
                                    - np.asarray(b, dtype=float))))

try:
    from xgboost import XGBRegressor
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False

# ── Config ───────────────────────────────────────────────────────────────────
RESULTS_CSV = os.path.join('results', 'batch_results.csv')
OUT_XLSX    = os.path.join('results', 'stage3_prediction.xlsx')

# What the models predict. 'Any per 100vkm' is normalised by exposure, so it is
# comparable across volume levels — a raw count is not.
# 'Any Episodes per 100vkm' counts each conflict ONCE, on the step it begins.
# The older 'Any per 100vkm' counted every timestep a conflict persisted, which
# mixes a time measure with a distance measure: slow the traffic and the number
# rises even when behaviour is unchanged. Episodes are the honest exposure rate.
#
# THE SAFETY HIERARCHY, FIXED BEFORE THE RESULTS EXIST    (supervisor review)
#
# 'Primary Episodes per 100vkm' is the union of the TTC, MTTC and DRAC
# CONFLICT EPISODES — not their sum. One interaction that meets two of the
# three criteria is one episode, not two: the same near-miss must not be
# counted as several separate events. All three are measures computed from
# speeds, gaps and closing rates alone. None of them is
# affected by the assumed adverse-weather headway multiplier, so they can carry
# the verdict in wet-weather cells as well as dry ones.
#
# It replaces 'Any Episodes per 100vkm', which is the union of all seven
# criteria and was found to equal the PSD count to within 0.1% in every column
# measured: PSD < 1 and PICUD < 0 are definitional thresholds that fire during
# ordinary motorway following, so the combined count was a PSD measure wearing
# another name.
#
# Time headway is modelled and reported as a SUPPORTING measure, deliberately
# not as the target: the criterion THW < 1.5 s is a threshold on the same
# quantity the weather model multiplies, and the weather sensitivity analysis
# showed its sign reversing between tau x1.30 and x1.45 for that reason.
TARGET = 'Primary Episodes per 100vkm'
TARGET_FALLBACK = 'Any Episodes per 100vkm'   # results predating the hierarchy

TARGET_CHOICES = {
    'conflict':  'Primary Episodes per 100vkm',
    'harsh':     'Harsh Braking per 100vkm',
    'collision': 'Collision Run',
}

LEAKAGE = {
    'Harsh Braking per 100vkm': ['Decel Moderate per 100vkm',
                                 'Decel Severe per 100vkm',
                                 'Hard Braking per 100vkm'],
}

# Reported alongside the target in the output, never optimised against.
SUPPORTING_TARGETS = ['HEADWAY Episodes per 100vkm', 'Any Episodes per 100vkm',
                      'PSD Episodes per 100vkm', 'PICUD Episodes per 100vkm']

# ── Risk characterisation ────────────────────────────────────────────────────
# WHY THE OLD BINARY LABEL WAS REPLACED          (supervisor review, point 6)
#
# TTC < 2 s, DRAC > 3.35 m/s^2 and THW < 1.5 s describe ONE interaction between
# ONE pair of vehicles at ONE instant. Applying them to the AVERAGE of a
# 60-minute run asks a different and much weaker question: the mean TTC over
# every following pair on the section is dominated by the safe pairs, so it sits
# far above 2 s in almost every run and the rule almost never fires — or, in a
# congested run, it collapses for a reason that has nothing to do with the
# strategy. Either way the resulting Risky / Not-Risky flag is not the
# threshold the plan intended; it is a threshold on an average.
#
# The thresholds are applied where they belong instead: inside the SSM engine,
# once per interaction, per timestep. What reaches this file is the RATE at
# which they were crossed, already normalised by exposure. Those rates are the
# honest run-level risk description, and they are combined into one continuous
# index rather than a yes/no label.
RISK_COMPONENTS = [
    'TTC Episodes per 100vkm',
    'DRAC Episodes per 100vkm',
    'HEADWAY Episodes per 100vkm',
    'TET per 100vkm',
    'TIT per 100vkm',
    'Hard Braking per 100vkm',
]
# Fallbacks if the results predate discrete-episode counting.
RISK_COMPONENT_FALLBACK = {
    'TTC Episodes per 100vkm':     'TTC per 100vkm',
    'DRAC Episodes per 100vkm':    'DRAC per 100vkm',
    'HEADWAY Episodes per 100vkm': 'HEADWAY per 100vkm',
}

# Bands cut from the index distribution. These are RELATIVE — "riskier than
# most runs in this matrix" — and must be reported as such. An absolute
# crash-risk classification would need observed crash data, which this study
# does not have.
RISK_BANDS = [(0.25, 'Low'), (0.75, 'Moderate'), (1.01, 'High')]

# The run-mean threshold checks are kept, but only as a diagnostic table. They
# are NOT used to label a run any more.
DIAGNOSTIC_RULES = {
    'Mean TTC below 2 s':   ('Avg TTC (s)',          '<',  2.0),
    'Mean DRAC above 3.35': ('Avg DRAC (m/s^2)',     '>',  3.35),
    'Mean THW below 1.5 s': ('Avg Time Headway (s)', '<',  1.5),
}

# ── Grouped validation ───────────────────────────────────────────────────────
# A plain random split puts runs from the SAME traffic condition on both sides
# of the split — 9 volume/heavy combinations x 2 weathers, each with dozens of
# VMS settings. The model then only has to interpolate between settings it has
# already seen under that condition, and the R2 flatters it. Grouping by the
# condition forces it to predict a condition it has never met, which is the
# question the optimiser will actually ask.
GROUP_COLS = ['Demand Level (%)', 'Heavy Level', 'Weather', 'AV Share']

# ── Feature sets ─────────────────────────────────────────────────────────────
DESIGN_FEATURES = [
    'Demand Level (%)',        # volume
    'Heavy Level',             # heavy vehicle ratio  (categorical)
    'VMS Speed',               # the speed the SIGN SHOWS. Blank for the
                               # strategies that do not use one (S0/S2/S3) —
                               # filled with the road limit below so the column
                               # stays numeric.
    'VMS Strategy',            # categorical
    'Compliance',
    'Weather',                 # categorical
    'AV Share',
]

# Added to DESIGN automatically when the results contain it — see main().
TAU_FEATURE = 'VMS Tau'
DEFAULT_TAU = 2.0

# What 'VMS Speed' means when the strategy does not display one.
ROAD_LIMIT_KMH = 110

STATE_FEATURES = [            # measured, only available after the run
    'Avg Speed (m/s)',
    'Speed Std (m/s)',
    'Density (veh/km/lane)',
    'Occupancy (%)',
    'Heavy Share (obs)',
    'Lane Changes per 100vkm',
    'Lane Speed Range (m/s)',
    'Hard Braking per 100vkm',
    'Halting Vehicles (mean)',
    # graded severity and lateral behaviour, added with the Wang et al. (2025)
    # thresholds. Harmless if absent — missing columns are dropped on load.
    'Decel Severe per 100vkm',
    'Decel Moderate per 100vkm',
    'Avg LCS (m/s)',
    'LCS Severe per 100vkm',
]

CATEGORICAL = ['VMS Strategy', 'Weather', 'Heavy Level']


def write_excel(sheets, filename):
    """One workbook, one sheet per table. Falls back to CSV without openpyxl.
    Deliberately does not import the SSM engine — this script analyses a CSV
    and should not need SUMO installed."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment
        from openpyxl.utils import get_column_letter
    except ImportError:
        for name, rows in sheets.items():
            path = os.path.join('results',
                                f'stage3_{name.replace(" ", "_")}.csv')
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f'  saved {path}')
        return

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
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, float):
                    cell.number_format = '0.0000'
    wb.save(filename)
    print(f'  saved {filename}')


# ─────────────────────────────────────────────────────────────────────────────
def load():
    if not os.path.exists(RESULTS_CSV):
        sys.exit(f'{RESULTS_CSV} not found.\n'
                 f'Run the simulations first:  python run_batch.py --go')
    df = pd.read_csv(RESULTS_CSV)
    print(f'Loaded {len(df)} runs from {RESULTS_CSV}')
    if len(df) < 50:
        print(f'  !! only {len(df)} rows — too few to fit a model you can '
              f'trust. Aim for a few hundred.')
    return df


def add_risk_index(df):
    """Part 1: a continuous, exposure-normalised risk index.

    Each component is a rate at which a plan threshold was crossed, per
    100 veh-km, so it is already comparable across volume levels. Each is
    standardised across the matrix and the standardised values are averaged.
    Higher means riskier, relative to the rest of the matrix.
    """
    print('\n── Risk index (rates, not run averages) ────────────────────────')
    used, z = [], pd.DataFrame(index=df.index)

    for col in RISK_COMPONENTS:
        src = col
        if src not in df.columns:
            src = RISK_COMPONENT_FALLBACK.get(col)
            if src is None or src not in df.columns:
                print(f'  {col:<32} not in the results — skipped')
                continue
            print(f'  {col:<32} using "{src}" (per-timestep count)')
        v = pd.to_numeric(df[src], errors='coerce')
        sd = v.std()
        if not sd or pd.isna(sd):
            print(f'  {src:<32} constant across runs — skipped')
            continue
        z[col] = (v - v.mean()) / sd
        used.append(src)
        print(f'  {src:<32} mean {v.mean():9.2f}   sd {sd:8.2f}')

    if not used:
        sys.exit('None of the risk components are in the results.')

    df['Safety Index'] = z.mean(axis=1)
    r = df['Safety Index'].rank(pct=True)
    band = pd.Series('High', index=df.index)
    prev = 0.0
    for q, name in RISK_BANDS:
        band[(r > prev) & (r <= q)] = name
        prev = q
    df['Risk Band'] = band

    print(f'\n  Safety Index = mean z-score of {len(used)} rate components')
    print(f'  range {df["Safety Index"].min():.2f} to '
          f'{df["Safety Index"].max():.2f}')
    for name in ('Low', 'Moderate', 'High'):
        n = int((df['Risk Band'] == name).sum())
        print(f'    {name:<9} {n:>5} runs ({n / len(df):5.1%})')
    print('  Bands are RELATIVE to this matrix, not an absolute crash risk.')

    print('\n  Run-mean threshold checks (diagnostic only, not used to label):')
    diag = []
    for name, (col, op, limit) in DIAGNOSTIC_RULES.items():
        if col not in df.columns:
            print(f'    {name:<24} column "{col}" not in the results')
            continue
        v = pd.to_numeric(df[col], errors='coerce')
        fires = (v < limit) if op == '<' else (v > limit)
        print(f'    {name:<24} fires on {fires.mean():6.1%} of runs   '
              f'(run means span {v.min():.2f} to {v.max():.2f})')
        diag.append({'Check': name, 'Column': col,
                     'Threshold': f'{op} {limit}',
                     'Share of runs firing': round(float(fires.mean()), 4),
                     'Run-mean min': round(float(v.min()), 3),
                     'Run-mean max': round(float(v.max()), 3),
                     'Note': 'run average, not an interaction-level threshold'})
    return df, diag


def add_derived(df):
    """Build the harsh-braking and collision indicators from existing columns.

    Harsh braking is the moderate plus severe deceleration rate (Wang et al.
    2025 bands), per 100 veh-km. Collision Run is 1 when the run had at least
    one SUMO collision and 0 otherwise, so its mean is the collision
    probability.
    """
    mod, sev = 'Decel Moderate per 100vkm', 'Decel Severe per 100vkm'
    if mod in df.columns and sev in df.columns:
        df['Harsh Braking per 100vkm'] = (pd.to_numeric(df[mod], errors='coerce')
                                          + pd.to_numeric(df[sev], errors='coerce'))
    if 'Collisions' in df.columns:
        df['Collision Run'] = (pd.to_numeric(df['Collisions'], errors='coerce')
                               .fillna(0) > 0).astype(int)
    return df


def prepare(df, features):
    """One-hot the categorical columns, drop rows with missing values."""
    use = [f for f in features if f in df.columns]
    missing = [f for f in features if f not in df.columns]
    if missing:
        print(f'  (not in the results, skipped: {missing})')
    X = df[use].copy()
    for c in use:
        if c not in CATEGORICAL:
            X[c] = pd.to_numeric(X[c], errors='coerce')
    X = pd.get_dummies(X, columns=[c for c in CATEGORICAL if c in use],
                       drop_first=False)
    y = pd.to_numeric(df[TARGET], errors='coerce')
    ok = X.notna().all(axis=1) & y.notna()
    have = [c for c in GROUP_COLS if c in df.columns]
    g = (df.loc[ok, have].astype(str).agg(' | '.join, axis=1) if have
         else pd.Series('all', index=df.index[ok]))
    return X[ok].astype(float), y[ok], g


def models():
    if not HAVE_SKLEARN:
        # Without scikit-learn there is no SVM and no Gaussian process. The
        # roadmap lists five candidate methods with an "or", so linear
        # regression, random forest and gradient boosting satisfy it — but say
        # so in the thesis rather than implying all five were compared.
        return {
            'Multiple Linear Regression': LinearRegression(),
            'Random Forest':              RandomForestRegressor(
                                              n_estimators=200,
                                              random_state=0),
            'Gradient Boosting':          GradientBoostingRegressor(
                                              n_estimators=200, max_depth=3,
                                              learning_rate=0.08,
                                              random_state=0),
        }
    m = {
        'Multiple Linear Regression': make_pipeline(StandardScaler(),
                                                    LinearRegression()),
        'Random Forest':              RandomForestRegressor(
                                          n_estimators=300, random_state=0,
                                          n_jobs=-1),
        'SVM (RBF)':                  make_pipeline(StandardScaler(),
                                                    SVR(C=10.0, epsilon=0.1)),
        'Gaussian Process':           make_pipeline(
                                          StandardScaler(),
                                          GaussianProcessRegressor(
                                              kernel=ConstantKernel() * RBF()
                                                     + WhiteKernel(),
                                              normalize_y=True,
                                              random_state=0)),
    }
    if HAVE_XGB:
        m['XGBoost'] = XGBRegressor(n_estimators=400, max_depth=5,
                                    learning_rate=0.05, random_state=0,
                                    verbosity=0)
    else:
        print('  (xgboost not installed — pip install xgboost to include it)')
    return m


def _kfold_r2(model, X, y, k=5, seed=0):
    """Five-fold cross-validated R2, for when scikit-learn is not available.

    A fresh copy of the model is fitted on each training fold — reusing one
    fitted object would leak the previous fold's fit into the next score.
    """
    import copy
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    idx = np.random.default_rng(seed).permutation(len(y))
    folds = np.array_split(idx, k)
    out = []
    for i in range(k):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        m = copy.deepcopy(model)
        m.fit(X[tr], y[tr])
        out.append(r2_score(y[te], m.predict(X[te])))
    return np.array(out)


def _grouped_r2(model, X, y, groups, n_splits=6):
    """Cross-validated R2 where no traffic condition is split across folds."""
    import copy
    Xv, yv = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    gv = np.asarray(groups)
    uniq = list(dict.fromkeys(gv.tolist()))
    n_splits = min(n_splits, len(uniq))
    if n_splits < 2:
        return np.array([np.nan])
    if HAVE_SKLEARN:
        splitter = GroupKFold(n_splits=n_splits).split(Xv, yv, gv)
        make = lambda: clone(model)
    else:
        blocks = [uniq[i::n_splits] for i in range(n_splits)]
        splitter = (((~np.isin(gv, b)).nonzero()[0], np.isin(gv, b).nonzero()[0])
                    for b in blocks)
        make = lambda: copy.deepcopy(model)
    out = []
    for tr, te in splitter:
        m = make()
        m.fit(Xv[tr], yv[tr])
        out.append(r2_score(yv[te], m.predict(Xv[te])))
    return np.array(out)


def leave_one_condition_out(model, X, y, groups):
    """Point 5: predict an ENTIRELY unseen Demand x Heavy x Weather condition.

    Every condition takes its turn as the held-out one. Nothing from that
    volume / heavy ratio / weather combination is in the training set, so this
    is the closest the matrix can come to asking the model about a condition
    that was never simulated.
    """
    import copy
    Xv, yv = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    gv = np.asarray(groups)
    rows = []
    for g in dict.fromkeys(gv.tolist()):
        te = (gv == g)
        tr = ~te
        if te.sum() < 3 or tr.sum() < 20:
            continue
        m = clone(model) if HAVE_SKLEARN else copy.deepcopy(model)
        m.fit(Xv[tr], yv[tr])
        p = m.predict(Xv[te])
        rows.append({'Held-out condition': g, 'Runs': int(te.sum()),
                     'R2': round(float(r2_score(yv[te], p)), 4),
                     'MAE': round(float(mean_absolute_error(yv[te], p)), 4)})
    return rows


def fit_and_compare(X, y, groups, label):
    print(f'\n── {label} model: {X.shape[1]} features, {len(X)} runs, '
          f'{groups.nunique()} traffic conditions ────────')
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)
    rows, fitted, grouped = [], {}, {}

    for name, mdl in models().items():
        # Gaussian Process is O(n^3); skip it on large samples
        if name == 'Gaussian Process' and len(Xtr) > 2000:
            print(f'  {name:<28} skipped (too many rows for a GP)')
            continue
        try:
            mdl.fit(Xtr, ytr)
            pred = mdl.predict(Xte)
            r2, mae = r2_score(yte, pred), mean_absolute_error(yte, pred)
            cv = (cross_val_score(mdl, X, y,
                                  cv=KFold(5, shuffle=True, random_state=0),
                                  scoring='r2')
                  if HAVE_SKLEARN else _kfold_r2(mdl, X, y))
            gcv = _grouped_r2(mdl, X, y, groups)
            rows.append({'Model': name, 'Feature Set': label,
                         'R2 (random holdout)': round(r2, 4),
                         'R2 (random 5-fold)': round(cv.mean(), 4),
                         'R2 (random 5-fold std)': round(cv.std(), 4),
                         'R2 (grouped CV)': round(float(np.nanmean(gcv)), 4),
                         'R2 (grouped CV std)': round(float(np.nanstd(gcv)), 4),
                         'MAE': round(mae, 4)})
            fitted[name] = mdl
            grouped[name] = float(np.nanmean(gcv))
            print(f'  {name:<28} random R2={r2:6.3f}   '
                  f'random CV={cv.mean():6.3f}   '
                  f'GROUPED CV={np.nanmean(gcv):6.3f} '
                  f'(+-{np.nanstd(gcv):.3f})   MAE={mae:8.3f}')
        except Exception as e:
            print(f'  {name:<28} failed: {type(e).__name__}: {e}')

    if grouped:
        rank = sorted(grouped.items(), key=lambda kv: -kv[1])
        print(f'\n  Ranked by GROUPED CV (the criterion that matters):')
        for i, (name, g) in enumerate(rank):
            mark = '  <-- selected' if i == 0 else ''
            print(f'    {i+1}. {name:<28} {g:6.3f}{mark}')
        if len(rank) > 1 and rank[0][1] - rank[1][1] < 0.02:
            print(f'    NOTE: {rank[0][0]} and {rank[1][0]} are within 0.02 — '
                  f'treat them as equivalent\n          and keep whichever the '
                  f'optimiser already uses.')
    return pd.DataFrame(rows), fitted, (Xte, yte), grouped


def importance(fitted, X, Xte, yte, label, best=None):
    """Which variables affect risk the most.

    `best` is chosen by GROUPED cross-validation, not by the random holdout.
    The random split lets a model see the same traffic condition in training
    and testing, so it rewards memorising the 18 conditions rather than
    generalising to a new one. Reporting importances from a model selected that
    way would describe the wrong model.
    """
    if best is None:
        best = max(fitted, key=lambda k: r2_score(yte, fitted[k].predict(Xte)))
    print(f'\n  Variable importance from the best model by grouped CV '
          f'({best}):')
    mdl = fitted[best]

    if hasattr(mdl, 'feature_importances_'):
        imp = pd.Series(mdl.feature_importances_, index=X.columns)
        how = 'built-in'
    else:
        r = permutation_importance(mdl, Xte, yte, n_repeats=10, random_state=0)
        imp = pd.Series(r.importances_mean, index=X.columns)
        how = 'permutation'

    imp = imp.sort_values(ascending=False)
    for k, v in imp.head(12).items():
        bar = '#' * int(round(40 * v / max(imp.max(), 1e-9)))
        print(f'    {k:<34}{v:8.4f}  {bar}')

    return pd.DataFrame({'Feature': imp.index, 'Importance': imp.values,
                         'Model': best, 'Method': how, 'Feature Set': label})


def run_target(df, design, diag, key):
    """Fit and compare the models for one safety indicator and write its workbook."""
    global TARGET
    TARGET = TARGET_CHOICES[key]
    if key == 'conflict' and TARGET not in df.columns:
        if TARGET_FALLBACK in df.columns:
            print(f'  "{TARGET}" not found — falling back to '
                  f'"{TARGET_FALLBACK}".')
            TARGET = TARGET_FALLBACK
        else:
            print(f'  Target column "{TARGET}" is not in the results — skipped.')
            return
    if TARGET not in df.columns:
        print(f'  Target column "{TARGET}" is not in the results — skipped.')
        return

    print(f'\n════════ TARGET: {key}  ({TARGET}) ════════')
    state = [f for f in STATE_FEATURES if f not in LEAKAGE.get(TARGET, [])]
    dropped = [f for f in STATE_FEATURES if f not in state]
    if dropped:
        print(f'  removed from the FULL features because they make up the '
              f'target: {dropped}')

    sheets = {}
    all_scores, all_imp, all_loco = [], [], []

    for label, feats in (('DESIGN', design),
                         ('FULL', design + state)):
        X, y, groups = prepare(df, feats)
        if len(X) < 30:
            print(f'\n  {label}: only {len(X)} usable rows — skipping.')
            continue
        scores, fitted, (Xte, yte), grouped = fit_and_compare(
            X, y, groups, label)
        scores['Target'] = key
        all_scores.append(scores)
        if fitted:
            best = (max(grouped, key=grouped.get) if grouped else
                    max(fitted, key=lambda k: r2_score(yte, fitted[k].predict(Xte))))
            if best.startswith('SVM'):
                trees = {k: v for k, v in grouped.items()
                         if k in ('Random Forest', 'XGBoost') and k in fitted}
                if trees:
                    chosen = max(trees, key=trees.get)
                    print(f'\n  {best} has the highest grouped R2, but it is too slow '
                          f'for the 108 refits of the leave-one-condition-out test.')
                    print(f'  Importance and the leave-one-condition-out test use '
                          f'{chosen}, the best tree model, instead.')
                    best = chosen
            imp = importance(fitted, X, Xte, yte, label, best=best)
            imp['Target'] = key
            all_imp.append(imp)
            loco = leave_one_condition_out(fitted[best], X, y, groups)
            for r in loco:
                r.update({'Feature Set': label, 'Model': best, 'Target': key})
            all_loco += loco
            if loco:
                rr = [r['R2'] for r in loco]
                print(f'\n  Leave-one-condition-out ({best}): '
                      f'mean R2 {np.mean(rr):.3f}, '
                      f'worst {min(rr):.3f} on '
                      f'"{min(loco, key=lambda r: r["R2"])["Held-out condition"]}"')

    if all_scores:
        sheets['Model comparison'] = pd.concat(all_scores).to_dict('records')
    if all_loco:
        sheets['Unseen condition test'] = all_loco
    if all_imp:
        sheets['Variable importance'] = pd.concat(all_imp).to_dict('records')
    if diag:
        sheets['Run-mean diagnostics'] = diag
    sheets['Risk index'] = df[[c for c in
        ['Scenario', 'Demand Level (%)', 'Heavy Level', 'VMS Strategy',
         'Weather', 'AV Share', 'VMS Speed', TAU_FEATURE, 'Compliance',
         'Safety Index', 'Risk Band', TARGET]
        if c in df.columns]].to_dict('records')

    out = OUT_XLSX.replace('.xlsx', f'_{key}.xlsx')
    write_excel(sheets, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='all',
                    choices=['all'] + list(TARGET_CHOICES),
                    help='which safety indicator to model (default: all three)')
    args = ap.parse_args()

    df = load()
    df = add_derived(df)

    if 'VMS Speed' in df.columns:
        df['VMS Speed'] = pd.to_numeric(
            df['VMS Speed'], errors='coerce').fillna(ROAD_LIMIT_KMH)

    design = list(DESIGN_FEATURES)
    if TAU_FEATURE in df.columns and df[TAU_FEATURE].notna().any():
        df[TAU_FEATURE] = pd.to_numeric(
            df[TAU_FEATURE], errors='coerce').fillna(DEFAULT_TAU)
        design.append(TAU_FEATURE)
        print(f'  "{TAU_FEATURE}" found — added to the DESIGN features.')
    else:
        print(f'  no "{TAU_FEATURE}" column — these results used a fixed '
              'advisory headway.')

    print(f'  backend: {BACKEND if not HAVE_SKLEARN else "scikit-learn"}'
          f'{"  + xgboost" if HAVE_XGB else "  (xgboost not installed)"}')

    df, diag = add_risk_index(df)

    keys = list(TARGET_CHOICES) if args.target == 'all' else [args.target]
    for key in keys:
        run_target(df, design, diag, key)

    print('\nDone.')
    print('  Report the GROUPED CV R2, not the random one: the random split '
          'lets the model\n  see the same traffic condition in training and '
          'testing, which inflates it.')
    print('  The DESIGN model is the one NSGA-II will use in the optimisation')
    print('  stage — it is the only one whose inputs the optimiser can set.')


if __name__ == '__main__':
    main()
