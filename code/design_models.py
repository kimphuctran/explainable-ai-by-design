"""Small, explicit statistical models used by Explainable AI by Design.

All feature-map fitting belongs to the supplied training array.  Native score
terms reconstruct the fitted score; they are not causal or clinical effects.
Only NumPy, SciPy and scikit-learn are required by this module.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def versions():
    cpu_model = platform.processor() or "not reported"
    cpu_file = Path("/proc/cpuinfo")
    if cpu_file.exists():
        for line in cpu_file.read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    memory_gib = None
    memory_file = Path("/proc/meminfo")
    if memory_file.exists():
        first = next((x for x in memory_file.read_text().splitlines() if x.startswith("MemTotal:")), None)
        if first:
            memory_gib = int(first.split()[1])/1024**2
    quota = None
    limit_file = Path("/sys/fs/cgroup/memory.max")
    if limit_file.exists() and limit_file.read_text().strip() != "max":
        quota = int(limit_file.read_text().strip())/1024**3
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "hardware": {"cpu_model": cpu_model, "logical_cpus_reported": os.cpu_count(),
                         "memory_gib_reported": memory_gib, "container_memory_limit_gib": quota,
                         "timing_note": "Shared execution environment; single-thread numerical runs are wall-clock measurements, not isolated hardware benchmarks."},
            "packages": {p: importlib.metadata.version(p) for p in
                         ("numpy", "scipy", "scikit-learn", "matplotlib", "pandas", "threadpoolctl")}}


def write_json(path, value):
    def convert(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value, indent=2, default=convert, allow_nan=False) + "\n")


class AdditiveMap:
    """Centered linear or cubic B-spline blocks, one block per raw column.

    Five training-quantile knots are requested. Duplicate knots are removed.
    Columns with at most three distinct training values use a linear block.
    Full spline blocks are kept; the fitted coefficient ridge resolves their
    partition-of-unity null directions. Extrapolation is constant.
    """
    def __init__(self, kind="spline", n_knots=5, interactions=()):
        self.kind, self.n_knots = kind, n_knots
        self.interactions = tuple(tuple(pair) for pair in interactions)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.n_fit_, self.d_ = X.shape
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        self.transformers_, self.means_, self.slices_, blocks = [], [], [], []
        self.knots_ = []
        start = 0
        for j in range(self.d_):
            values = np.unique(Z[:, j])
            if self.kind == "linear" or len(values) <= 3:
                tr, B, knots = None, Z[:, j:j+1], []
            else:
                knots = np.unique(np.quantile(Z[:, j], np.linspace(0, 1, self.n_knots)))
                tr = SplineTransformer(knots=knots[:, None], degree=3,
                                       include_bias=True, extrapolation="constant")
                B = tr.fit_transform(Z[:, j:j+1])
            mean = B.mean(axis=0)
            B = B - mean
            blocks.append(B)
            self.transformers_.append(tr)
            self.means_.append(mean)
            self.knots_.append(np.asarray(knots).tolist())
            self.slices_.append(slice(start, start + B.shape[1]))
            start += B.shape[1]
        self.main_slices_ = self.slices_.copy()
        self.term_features_ = [(j,) for j in range(self.d_)]
        self.pair_means_ = []
        for j, k in self.interactions:
            if not (0 <= j < k < self.d_):
                raise ValueError("Interaction indices must satisfy 0 <= j < k < number of features.")
            raw = np.einsum("ni,nj->nij", blocks[j], blocks[k]).reshape(len(X), -1)
            mean = raw.mean(axis=0)
            self.pair_means_.append(mean)
            blocks.append(raw-mean)
            self.slices_.append(slice(start, start+raw.shape[1]))
            self.term_features_.append((j, k))
            start += raw.shape[1]
        self.p_ = start
        self.penalty_ = np.zeros((start, start))
        for sl, tr in zip(self.slices_, self.transformers_):
            q = sl.stop - sl.start
            if tr is not None and q >= 3:
                D = np.diff(np.eye(q), n=2, axis=0)
                self.penalty_[sl, sl] = D.T @ D
        for (j, k), sl in zip(self.interactions, self.slices_[self.d_:]):
            sj, sk = self.main_slices_[j], self.main_slices_[k]
            qj, qk = sj.stop-sj.start, sk.stop-sk.start
            self.penalty_[sl, sl] = (np.kron(self.penalty_[sj, sj], np.eye(qk))
                                    +np.kron(np.eye(qj), self.penalty_[sk, sk]))
        self.training_design_ = np.column_stack(blocks)
        return self

    def transform(self, X):
        Z = self.scaler_.transform(np.asarray(X, dtype=float))
        out = []
        for j, (tr, mean) in enumerate(zip(self.transformers_, self.means_)):
            B = Z[:, j:j+1] if tr is None else tr.transform(Z[:, j:j+1])
            out.append(B - mean)
        for (j, k), mean in zip(self.interactions, self.pair_means_):
            out.append(np.einsum("ni,nj->nij", out[j], out[k]).reshape(len(Z), -1)-mean)
        return np.column_stack(out)


class StructuredLogit:
    """Multinomial additive logit with a declared coefficient penalty.

    Objective: mean cross-entropy + ridge/2 ||B||_F^2
      + smooth/2 sum_j ||D2 B_j||_F^2
      + group sum_j sqrt(q_j)||B_j||_F.
    The intercept is unpenalized. Scores use the zero-sum class gauge.
    """
    def __init__(self, kind="spline", ridge=1e-4, smooth=1e-3, group=0.,
                 max_iter=5000, tolerance=2e-6, feature_map=None, interactions=()):
        self.kind, self.ridge, self.smooth, self.group = kind, ridge, smooth, group
        self.max_iter, self.tolerance = max_iter, tolerance
        self.feature_map = feature_map
        self.interactions = interactions

    def fit(self, X, y):
        t0 = perf_counter()
        y = np.asarray(y, int)
        if self.feature_map is None:
            X = np.asarray(X, float)
        self.classes_ = np.unique(y)
        assert np.array_equal(self.classes_, np.arange(len(self.classes_)))
        self.K_ = len(self.classes_)
        self.map_ = (AdditiveMap(self.kind, interactions=self.interactions) if self.feature_map is None
                     else self.feature_map).fit(X)
        D = np.column_stack([np.ones(len(X)), self.map_.training_design_])
        Y = np.eye(self.K_)[y]
        R = self.map_.penalty_
        shape = (D.shape[1], self.K_)
        initial = np.zeros(shape)
        initial[0] = np.log(np.bincount(y, minlength=self.K_) / len(y))
        initial[0] -= initial[0].mean()

        def fg(th):
            A = th.reshape(shape)
            scores = D @ A
            lp = scores - logsumexp(scores, axis=1, keepdims=True)
            B = A[1:]
            Rb = R @ B
            loss = -np.sum(Y * lp) / len(y)
            loss += .5 * self.ridge * np.sum(B * B) + .5 * self.smooth * np.sum(B * Rb)
            grad = D.T @ (np.exp(lp) - Y) / len(y)
            grad[1:] += self.ridge * B + self.smooth * Rb
            return float(loss), grad

        def prox(A, step):
            Z = A.copy()
            if self.group:
                for sl in self.map_.slices_:
                    s = slice(sl.start + 1, sl.stop + 1)
                    norm = np.linalg.norm(Z[s])
                    threshold = step * self.group * np.sqrt(sl.stop - sl.start)
                    Z[s] *= max(0., 1. - threshold / max(norm, 1e-300))
            Z -= Z.mean(axis=1, keepdims=True)
            return Z

        self._objective_gradient = fg

        if not self.group:
            def scipy_fg(z):
                loss, gradient = fg(z)
                return loss, gradient.ravel()
            opt = minimize(scipy_fg, initial.ravel(), jac=True, method="L-BFGS-B",
                           options={"maxiter": 2000, "ftol": 1e-12, "gtol": self.tolerance,
                                    "maxls": 40, "maxcor": 20})
            A = opt.x.reshape(shape)
            A -= A.mean(axis=1, keepdims=True)
            iterations, status = int(opt.nit), str(opt.message)
            residual = float(np.max(np.abs(fg(A)[1])))
            converged = bool(opt.success and residual < 5e-5)
        else:
            # The multinomial Hessian is bounded by 1/2 times D.T D/n.
            L = .5 * np.linalg.eigvalsh(D.T @ D)[-1] / len(y)
            L += self.ridge + self.smooth * np.linalg.eigvalsh(R)[-1]
            A, V, momentum = initial.copy(), initial.copy(), 1.
            residual = np.inf
            for iterations in range(1, self.max_iter + 1):
                _, g = fg(V)
                new = prox(V - g / L, 1 / L)
                # Adaptive restart prevents acceleration from cycling.
                if np.sum((V - new) * (new - A)) > 0:
                    momentum = 1.
                    V = A.copy()
                    _, g = fg(V)
                    new = prox(V - g / L, 1 / L)
                next_momentum = .5 * (1 + np.sqrt(1 + 4 * momentum * momentum))
                V = new + ((momentum - 1) / next_momentum) * (new - A)
                A, momentum = new, next_momentum
                if iterations % 20 == 0:
                    _, ga = fg(A)
                    residual = float(np.max(np.abs(L * (A - prox(A - ga / L, 1 / L)))))
                    if residual < self.tolerance:
                        break
            _, ga = fg(A)
            residual = float(np.max(np.abs(L * (A - prox(A - ga / L, 1 / L)))))
            converged = residual < 5e-5
            status = "proximal-gradient residual evaluated at final iterate"
        self.intercept_, self.coef_ = A[0], A[1:]
        loss, _ = fg(A)
        if self.group:
            loss += self.group * sum(np.sqrt(sl.stop-sl.start) * np.linalg.norm(self.coef_[sl])
                                     for sl in self.map_.slices_)
        self.fit_info_ = {"iterations": iterations, "stationarity_residual_inf": residual,
                          "converged": converged, "status": status, "objective": loss,
                          "fit_seconds": perf_counter() - t0,
                          "n_training_rows": len(X), "basis_columns": self.map_.p_,
                          "max_training_block_mean": float(np.max(np.abs(self.map_.training_design_.mean(0)))),
                          "max_class_gauge_residual": float(np.max(np.abs(A.sum(axis=1))))}
        return self

    def scores(self, X):
        return self.map_.transform(X) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        s = self.scores(X)
        return np.exp(s - logsumexp(s, axis=1, keepdims=True))

    def components(self, X):
        D = self.map_.transform(X)
        return np.stack([D[:, sl] @ self.coef_[sl] for sl in self.map_.slices_], axis=1)

    def complexity(self, X=None):
        norms = [np.linalg.norm(self.coef_[sl]) for sl in self.map_.slices_]
        if hasattr(self.map_, "terms_"):
            value_count = sum(norm > 1e-8 and term["kind"] == "value"
                              for norm, term in zip(norms, self.map_.terms_))
            missing_count = sum(norm > 1e-8 and term["kind"] == "missingness"
                                for norm, term in zip(norms, self.map_.terms_))
            return {"active_feature_blocks": int(np.sum(np.asarray(norms) > 1e-8)),
                    "active_value_blocks": int(value_count), "active_missingness_blocks": int(missing_count),
                    "basis_columns": self.map_.p_,
                    "stored_coefficients_including_class_gauge": int(self.coef_.size+self.intercept_.size)}
        return {"active_feature_blocks": int(np.sum(np.asarray(norms) > 1e-8)),
                "active_main_blocks": int(np.sum(np.asarray(norms[:self.map_.d_]) > 1e-8)),
                "active_pair_blocks": int(np.sum(np.asarray(norms[self.map_.d_:]) > 1e-8)) if self.feature_map is None else 0,
                "basis_columns": self.map_.p_,
                "stored_coefficients_including_class_gauge": int(self.coef_.size + self.intercept_.size)}


class TreeModel:
    def __init__(self, forest=False, seed=0, **kwargs):
        self.forest, self.seed, self.kwargs = forest, seed, kwargs

    def fit(self, X, y):
        t0 = perf_counter()
        if self.forest:
            self.model_ = RandomForestClassifier(n_estimators=200, random_state=self.seed,
                                                 n_jobs=1, **self.kwargs).fit(X, y)
        else:
            self.model_ = DecisionTreeClassifier(random_state=self.seed, **self.kwargs).fit(X, y)
        self.classes_ = self.model_.classes_
        self.fit_info_ = {"fit_seconds": perf_counter()-t0, "converged": True,
                          "n_training_rows": len(X), "stationarity_residual_inf": None}
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def scores(self, X):
        p = np.clip(self.predict_proba(X), 1e-12, 1.)
        z = np.log(p)
        return z-z.mean(axis=1, keepdims=True)

    def complexity(self, X=None):
        trees = self.model_.estimators_ if self.forest else [self.model_]
        out = {"trees": len(trees), "leaves": sum(t.get_n_leaves() for t in trees),
               "nodes": sum(t.tree_.node_count for t in trees),
               "max_depth": max(t.get_depth() for t in trees)}
        if X is not None:
            out["mean_path_splits_per_tree"] = float(np.mean([
                np.asarray(t.decision_path(X).sum(axis=1)).ravel()-1 for t in trees]))
        return out


class BoostedTreeModel:
    """Histogram gradient boosting with a fixed iteration budget and no hidden validation split."""
    def __init__(self, seed=0, **parameters):
        self.seed, self.parameters = seed, parameters

    def fit(self, X, y):
        begin = perf_counter()
        self.model_ = HistGradientBoostingClassifier(max_iter=200, min_samples_leaf=10,
            l2_regularization=1., early_stopping=False, random_state=self.seed,
            **self.parameters).fit(X, y)
        self.classes_ = self.model_.classes_
        self.fit_info_ = {"fit_seconds": perf_counter()-begin, "n_training_rows": len(X),
                          "converged": True, "stationarity_residual_inf": None,
                          "status": "Completed the fixed boosting budget; no stationarity assertion."}
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def scores(self, X):
        score = self.model_.decision_function(X)
        if score.ndim == 1:
            return np.column_stack([-score/2, score/2])
        return score-score.mean(axis=1, keepdims=True)

    def complexity(self, X=None):
        return {"boosting_iterations": int(self.model_.n_iter_),
                "trees": int(self.model_.n_iter_*self.model_.n_trees_per_iteration_),
                "maximum_leaves_per_tree": int(self.model_.max_leaf_nodes)}


MODEL_GRIDS = {
    "linear": [{"ridge": r} for r in (1e-4, 1e-3, 1e-2)],
    "gam": [{"smooth": s} for s in (0., 1e-3, 1e-2)],
    "sparse_gam": [{"smooth": s, "group": g} for s in (0., 1e-3, 1e-2)
                   for g in (0., .001, .01, .03, .1)],
    "pair_gam": [{"ridge": r, "smooth": s} for r, s in ((1e-3, 1e-3), (1e-3, 1e-2), (1e-2, 1e-2))],
    "tree": [{"max_depth": d, "min_samples_leaf": m} for d in (2, 4) for m in (5, 15)],
    "forest": [{"max_depth": d, "min_samples_leaf": m} for d in (6, None) for m in (3, 10)],
    "boosted": [{"learning_rate": r, "max_leaf_nodes": leaves} for r in (.05, .1) for leaves in (7, 15)],
}
MODEL_LABELS = {"linear": "Linear logit", "gam": "Additive spline logit",
                "sparse_gam": "Group-penalized spline logit", "pair_gam": "Pairwise additive spline",
                "tree": "Shallow tree", "forest": "Random forest", "boosted": "Histogram gradient boosting"}


def make_model(name, parameters, seed=0):
    if name == "linear": return StructuredLogit(kind="linear", smooth=0., **parameters)
    if name == "gam": return StructuredLogit(kind="spline", **parameters)
    if name == "sparse_gam": return StructuredLogit(kind="spline", **({"smooth": 1e-3}|parameters))
    if name == "pair_gam": return StructuredLogit(kind="spline", **parameters)
    if name == "tree": return TreeModel(seed=seed, **parameters)
    if name == "forest": return TreeModel(forest=True, seed=seed, **parameters)
    if name == "boosted": return BoostedTreeModel(seed=seed, **parameters)
    raise ValueError(name)


def probability_metrics(y, probability):
    """Metrics use explicit 1e-12 clipping/renormalization only for log loss."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
    y = np.asarray(y, int)
    p = np.asarray(probability, float)
    prediction = p.argmax(axis=1)
    normalized = np.clip(p, 1e-12, 1.)
    normalized /= normalized.sum(axis=1, keepdims=True)
    out = {"accuracy": float(accuracy_score(y, prediction)),
           "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
           "log_loss": float(-np.log(normalized[np.arange(len(y)), y]).mean()),
           "brier_sum": float(np.mean(np.sum((p - np.eye(p.shape[1])[y])**2, axis=1))),
           "zero_true_class_probabilities": int(np.sum(p[np.arange(len(y)), y] == 0)),
           "clipped_probability_entries": int(np.sum(p < 1e-12))}
    if p.shape[1] == 2:
        out.update(roc_auc=float(roc_auc_score(y, p[:, 1])),
                   sensitivity=float(np.mean(prediction[y == 1] == 1)),
                   specificity=float(np.mean(prediction[y == 0] == 0)))
    return out


class IntegratedSplineLogit:
    """Binary additive integrated B-splines on a known [-1,1] domain.

    signs[j] is +1, -1, or 0. Signed coefficient bounds imply the declared
    monotonicity on the whole domain. Outside-domain evaluation is rejected.
    """
    def __init__(self, signs=None, ridge=1e-3, smooth=1e-3):
        self.signs, self.ridge, self.smooth = signs, ridge, smooth

    def _raw(self, X, derivative=False):
        X = np.asarray(X, float)
        if np.any(X < -1-1e-10) or np.any(X > 1+1e-10):
            raise ValueError("Integrated-spline domain is [-1,1]^d.")
        fun = self.basis_ if derivative else self.integral_
        return [fun(X[:, j]) if derivative else fun(X[:, j])-self.integral_(-1.)
                for j in range(X.shape[1])]

    def fit(self, X, y):
        t0 = perf_counter()
        X, y = np.asarray(X, float), np.asarray(y, int)
        degree = 2
        internal = np.linspace(-1, 1, 6)[1:-1]
        self.knots_ = np.r_[np.repeat(-1., degree+1), internal, np.repeat(1., degree+1)]
        self.q_ = len(self.knots_)-degree-1
        self.basis_ = BSpline(self.knots_, np.eye(self.q_), degree, extrapolate=False)
        self.integral_ = self.basis_.antiderivative()
        self.d_ = X.shape[1]
        raw = self._raw(X)
        self.means_ = [b.mean(0) for b in raw]
        D = np.column_stack([np.ones(len(X))]+[b-m for b,m in zip(raw,self.means_)])
        second = np.diff(np.eye(self.q_), n=2, axis=0)
        R = np.kron(np.eye(self.d_), second.T @ second)
        signs = np.zeros(self.d_, int) if self.signs is None else np.asarray(self.signs)
        bounds = [(None,None)]
        for sign in signs:
            bounds.extend([(0.,None) if sign > 0 else (None,0.) if sign < 0 else (None,None)] * self.q_)

        def fg(v):
            score = D@v
            beta = v[1:]
            loss = np.mean(np.logaddexp(0,score)-y*score)
            loss += .5*self.ridge*np.sum(beta*beta)+.5*self.smooth*beta@(R@beta)
            grad = D.T@(expit(score)-y)/len(y)
            grad[1:] += self.ridge*beta+self.smooth*(R@beta)
            return float(loss), grad
        self._objective_gradient = fg
        initial = np.zeros(D.shape[1])
        initial[0] = np.log((y.sum()+.5)/(len(y)-y.sum()+.5))
        opt = minimize(fg, initial, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 2000,"ftol":1e-13,"gtol":1e-7,"maxls":40})
        v = opt.x
        gradient = fg(v)[1]
        projected = v-gradient
        for k,(lo,hi) in enumerate(bounds):
            if lo is not None: projected[k] = max(lo,projected[k])
            if hi is not None: projected[k] = min(hi,projected[k])
        self.intercept_, self.coef_ = v[0],v[1:].reshape(self.d_,self.q_)
        self.fit_info_ = {"fit_seconds":perf_counter()-t0,"iterations":int(opt.nit),
                          "projected_gradient_residual_inf":float(np.max(np.abs(v-projected))),
                          "converged":bool(opt.success),"status":str(opt.message)}
        return self

    def components(self, X):
        return np.column_stack([(B-m)@c for B,m,c in zip(self._raw(X),self.means_,self.coef_)])

    def scores(self, X):
        return self.intercept_+self.components(X).sum(axis=1)

    def predict_proba(self, X):
        p = expit(self.scores(X))
        return np.column_stack([1-p,p])

    def derivatives(self, X):
        return np.column_stack([B@c for B,c in zip(self._raw(X,derivative=True),self.coef_)])
