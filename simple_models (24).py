"""
simple_models.py
================
The few machine-learning pieces this project needs, written with numpy only.

WHY THIS EXISTS
---------------
scikit-learn could not be installed on the study machine — pip was unable to
reach the package index, though the same machine browses the web normally.
Rather than block the analysis on a network problem, the models are
implemented here directly.

The classes below take the same calls as their scikit-learn equivalents
(fit, predict, score), so Stage3_prediction.py and NSGA2_optimization.py use
whichever is available and behave the same either way. If scikit-learn is
installed later, both scripts prefer it automatically and nothing needs
changing.

WHAT IS IMPLEMENTED
    LinearRegression          ordinary least squares
    DecisionTreeRegressor     CART, variance reduction, histogram splits
    RandomForestRegressor     bagged trees with feature subsampling
    GradientBoostingRegressor stagewise trees on the residual
    train_test_split, r2_score, permutation_importance

The roadmap asks for "Random Forest, XGBoost, SVM, Gaussian Process
Regression, or Multiple Linear Regression" — an or, not an and. Random forest,
gradient boosting and linear regression are covered here. SVM and Gaussian
process regression are not; if they are wanted, scikit-learn has to be
installed.

Written for the size of data this study produces — about a thousand rows and a
few dozen columns. It is not meant to be a general-purpose library.
"""
import numpy as np

__all__ = ['LinearRegression', 'DecisionTreeRegressor',
           'RandomForestRegressor', 'GradientBoostingRegressor',
           'train_test_split', 'r2_score', 'permutation_importance',
           'BACKEND']

BACKEND = 'simple_models (numpy only)'

N_BINS = 32          # candidate split points per feature


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def train_test_split(X, y, test_size=0.25, random_state=None):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(random_state)
    idx = rng.permutation(len(y))
    cut = int(round(len(y) * (1.0 - test_size)))
    tr, te = idx[:cut], idx[cut:]
    return X[tr], X[te], y[tr], y[te]


class LinearRegression:
    """Ordinary least squares, solved with numpy's least-squares routine."""

    def __init__(self, **_):
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        A = np.column_stack([np.ones(len(X)), X])
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        self.intercept_, self.coef_ = float(beta[0]), beta[1:]
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    def score(self, X, y):
        return r2_score(y, self.predict(X))


class _Node:
    __slots__ = ('feature', 'threshold', 'left', 'right', 'value')

    def __init__(self):
        self.feature = -1
        self.threshold = 0.0
        self.left = None
        self.right = None
        self.value = 0.0


class DecisionTreeRegressor:
    """CART for regression.

    Splits are chosen to maximise the reduction in squared error. Candidate
    thresholds are the quantiles of each feature rather than every observed
    value — with a thousand rows that is the same answer for a fraction of the
    work, and it is what the fast implementations do too.
    """

    def __init__(self, max_depth=12, min_samples_leaf=2, max_features=None,
                 random_state=None, **_):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.root = None
        self.n_features_ = 0

    # ── fitting ─────────────────────────────────────────────────────────────
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.n_features_ = X.shape[1]
        self._rng = np.random.default_rng(self.random_state)

        # Bin every column once, up front. Splits are then chosen from bin
        # edges, and the search for the best split becomes three bincounts per
        # feature instead of a pass over the rows for every candidate
        # threshold — the difference between seconds and minutes.
        self._edges = []
        Xb = np.empty(X.shape, dtype=np.int16)
        for j in range(self.n_features_):
            e = np.unique(np.quantile(X[:, j],
                                      np.linspace(0, 1, N_BINS + 1)[1:-1]))
            self._edges.append(e)
            Xb[:, j] = np.searchsorted(e, X[:, j], side='left')
        self._Xb = Xb
        self._y = y
        self.root = self._build(np.arange(len(y)), 0)
        del self._Xb, self._y
        return self

    def _n_split_features(self):
        n = self.n_features_
        if self.max_features in ('sqrt', 'auto'):
            return max(1, int(np.sqrt(n)))
        if isinstance(self.max_features, (int, np.integer)):
            return max(1, min(int(self.max_features), n))
        if isinstance(self.max_features, float):
            return max(1, int(round(self.max_features * n)))
        return n

    def _build(self, idx, depth):
        y = self._y[idx]
        node = _Node()
        node.value = float(y.mean()) if len(y) else 0.0
        if (depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf
                or float(y.max() - y.min()) == 0.0):
            return node

        k = self._n_split_features()
        feats = (self._rng.choice(self.n_features_, size=k, replace=False)
                 if k < self.n_features_ else np.arange(self.n_features_))

        n_tot = float(len(y))
        s_tot = float(y.sum())
        q_tot = float((y * y).sum())
        parent_sse = q_tot - s_tot * s_tot / n_tot

        best_gain, best_j, best_bin = 0.0, -1, -1
        for j in feats:
            b = self._Xb[idx, j]
            nb = len(self._edges[j]) + 1
            if nb < 2:
                continue
            cnt = np.bincount(b, minlength=nb).astype(float)
            sy = np.bincount(b, weights=y, minlength=nb)
            sq = np.bincount(b, weights=y * y, minlength=nb)

            nl = np.cumsum(cnt)[:-1]
            sl = np.cumsum(sy)[:-1]
            ql = np.cumsum(sq)[:-1]
            nr = n_tot - nl
            sr = s_tot - sl
            qr = q_tot - ql

            ok = (nl >= self.min_samples_leaf) & (nr >= self.min_samples_leaf)
            if not ok.any():
                continue
            with np.errstate(divide='ignore', invalid='ignore'):
                sse = (ql - sl * sl / nl) + (qr - sr * sr / nr)
            gain = np.where(ok, parent_sse - sse, -np.inf)
            i = int(np.argmax(gain))
            if gain[i] > best_gain:
                best_gain, best_j, best_bin = float(gain[i]), int(j), i

        if best_j < 0:
            return node

        mask = self._Xb[idx, best_j] <= best_bin
        node.feature = best_j
        # the threshold in the original units, for predict()
        node.threshold = float(self._edges[best_j][best_bin])
        node.left = self._build(idx[mask], depth + 1)
        node.right = self._build(idx[~mask], depth + 1)
        return node

    # ── prediction ──────────────────────────────────────────────────────────
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        out = np.empty(len(X))
        stack = [(self.root, np.arange(len(X)))]
        while stack:
            node, idx = stack.pop()
            if node.left is None or len(idx) == 0:
                out[idx] = node.value
                continue
            go_left = X[idx, node.feature] <= node.threshold
            stack.append((node.left, idx[go_left]))
            stack.append((node.right, idx[~go_left]))
        return out

    def score(self, X, y):
        return r2_score(y, self.predict(X))


class RandomForestRegressor:
    """Bagged trees. Each tree sees a bootstrap sample of the rows and, at
    every split, a random subset of the columns — which is what makes the
    trees disagree enough for averaging to help."""

    def __init__(self, n_estimators=200, max_depth=12, min_samples_leaf=2,
                 max_features=1.0, random_state=None, n_jobs=None, **_):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.random_state)
        n = len(y)
        self.trees = []
        for b in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)          # bootstrap
            t = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=int(rng.integers(0, 2 ** 31 - 1)))
            t.fit(X[idx], y[idx])
            self.trees.append(t)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if not self.trees:
            return np.zeros(len(X))
        acc = np.zeros(len(X))
        for t in self.trees:
            acc += t.predict(X)
        return acc / len(self.trees)

    def score(self, X, y):
        return r2_score(y, self.predict(X))


class GradientBoostingRegressor:
    """Shallow trees fitted one after another on what the previous ones got
    wrong. Stands in for XGBoost, which is the same idea with more
    engineering."""

    def __init__(self, n_estimators=150, learning_rate=0.1, max_depth=3,
                 random_state=None, **_):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        self.init_ = 0.0
        self.trees = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.init_ = float(y.mean())
        pred = np.full(len(y), self.init_)
        self.trees = []
        rng = np.random.default_rng(self.random_state)
        for _ in range(self.n_estimators):
            resid = y - pred
            t = DecisionTreeRegressor(
                max_depth=self.max_depth, min_samples_leaf=2,
                random_state=int(rng.integers(0, 2 ** 31 - 1)))
            t.fit(X, resid)
            pred += self.learning_rate * t.predict(X)
            self.trees.append(t)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        out = np.full(len(X), self.init_)
        for t in self.trees:
            out += self.learning_rate * t.predict(X)
        return out

    def score(self, X, y):
        return r2_score(y, self.predict(X))


class _Result:
    def __init__(self, mean, std):
        self.importances_mean = mean
        self.importances_std = std


def permutation_importance(model, X, y, n_repeats=5, random_state=None, **_):
    """How much worse the model gets when one column is shuffled.

    Shuffling a column destroys its relationship with the target while leaving
    everything else intact, so the drop in R2 is that column's contribution.
    Unlike a tree's built-in importance, this works for any model and is
    measured on the data you care about.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(random_state)
    base = r2_score(y, model.predict(X))
    means, stds = [], []
    for j in range(X.shape[1]):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            rng.shuffle(Xp[:, j])
            drops.append(base - r2_score(y, model.predict(Xp)))
        means.append(float(np.mean(drops)))
        stds.append(float(np.std(drops)))
    return _Result(np.array(means), np.array(stds))
