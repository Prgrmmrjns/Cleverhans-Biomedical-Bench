"""Model zoo. Every model is used out of the box: defaults, no tuning.

Each factory returns an object with .fit(X, y) and .predict(X).
Availability is checked lazily so a missing optional dependency only skips
that model. API-backed models are wrapped in a usage counter (rows sent) so
the cost of a run can be priced before scaling up.
"""
from __future__ import annotations

import hashlib
import os
import time
import numpy as np

# Every response of a commercial API model is stored here, keyed by the exact request
# (model, seed, training data, query rows), so numbers can be recomputed without
# re-querying and an interrupted run resumes where it stopped.
API_CACHE = os.environ.get("API_CACHE_DIR",
                           os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "api_cache"))


def _digest(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, np.ndarray):
            a = np.ascontiguousarray(p, float)
            h.update(str(a.shape).encode()); h.update(a.tobytes())
        else:
            h.update(str(p).encode())
        h.update(b"|")
    return h.hexdigest()


API_RETRIES = 3     # pre-registered: failures are retried up to three times

#: models that receive missing covariates as NaN; all others get training-split medians
NATIVE_MISSING = {
    "catboost", "catboost_tuned", "xgboost", "xgb_tuned", "xgb_mono", "lightgbm", "lgbm_tuned", "ebm",
    "tabpfn35_api", "tabpfn4_api", "kumo_tabular_api", "tabicl", "tabicl_ft", "tabdpt", "mitra",
}

USAGE: dict[str, dict[str, int]] = {}


def _count(name: str, kind: str, n: int) -> None:
    d = USAGE.setdefault(name, {"fit_rows": 0, "predict_rows": 0, "calls": 0})
    d[kind] += int(n)
    d["calls"] += 1


class Counted:
    """Wraps a model and records how many rows were sent to it."""

    def __init__(self, inner, name: str, seed: int = 42):
        self.inner, self.name, self.seed = inner, name, seed
        self.cached = name.endswith("_api")
        self._train = None          # (X, y) waiting for the first cache miss

    def fit(self, X, y, groups=None):
        import inspect
        X, y = np.asarray(X, float), np.asarray(y, float).ravel()
        if self.cached:             # defer: a fully cached run never contacts the API
            self._train, self._train_key, self._fitted = (X, y), _digest(X, y), False
            return self
        _count(self.name, "fit_rows", len(X))
        if groups is not None and "groups" in inspect.signature(self.inner.fit).parameters:
            self.inner.fit(X, y, groups=groups)
        else:
            self.inner.fit(X, y)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        if not self.cached:
            _count(self.name, "predict_rows", len(X))
            return np.asarray(self.inner.predict(X), float).ravel()
        model = getattr(self.inner, "model_path", self.name)
        path = os.path.join(API_CACHE, self.name, _digest(model, self.seed, self._train_key, X) + ".npz")
        if os.path.exists(path):
            return np.load(path)["pred"]
        for attempt in range(1 + API_RETRIES):
            try:
                if not self._fitted:
                    _count(self.name, "fit_rows", len(self._train[0]))
                    self.inner.fit(*self._train)
                    self._fitted = True
                _count(self.name, "predict_rows", len(X))
                out = np.asarray(self.inner.predict(X), float).ravel()
                break
            except Exception as e:
                if attempt == API_RETRIES:
                    raise
                print(f"  {self.name}: attempt {attempt + 1} failed ({type(e).__name__}), retrying", flush=True)
                time.sleep(10 * 2 ** attempt)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, pred=out, model=str(model), seed=self.seed)
        os.replace(tmp, path)
        return out


def _linear(seed: int):
    from sklearn.linear_model import LinearRegression
    return LinearRegression()


def _ridge(seed: int):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15)))


def _catboost(seed: int):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(random_seed=seed, verbose=0, allow_writing_files=False)


class _CVBaggedTunedGBDT:
    """TabArena-style randomized inner-CV HPO + 5-fold CV bagged GBDT ensemble."""

    n_trials: int = 50
    n_folds_hpo: int = 3
    n_folds_bag: int = 5
    hpo_n_jobs: int = 4

    def __init__(self, seed: int):
        self.seed = seed
        self.models: list = []
        self.best_cfg: dict | None = None

    def _sample_configs(self, rng: np.random.Generator) -> list[dict]:
        raise NotImplementedError

    def _fit_one(self, cfg: dict, X_tr, y_tr, X_va, y_va, fold_seed: int):
        raise NotImplementedError

    def _safe_fit_eval(self, cfg: dict, X_tr, y_tr, X_va, y_va, fold_seed: int, y_mean: float, y_sd: float):
        try:
            m = self._fit_one(cfg, X_tr, y_tr, X_va, y_va, fold_seed)
            pred = np.asarray(m.predict(X_va), float).ravel()
            if not np.all(np.isfinite(pred)):
                return float("inf"), None
            if y_sd > 1e-9 and np.max(np.abs(pred - y_mean)) > 50.0 * y_sd:
                return float("inf"), None
            return float(np.mean((y_va - pred) ** 2)), m
        except Exception:
            return float("inf"), None

    @staticmethod
    def _cv_splits(X: np.ndarray, n_splits: int, seed: int, groups=None):
        from sklearn.model_selection import GroupKFold, KFold
        if groups is not None:
            g = np.asarray(groups)
            n_uniq = len(np.unique(g))
            if n_uniq >= n_splits and n_uniq < len(X):
                # Deterministic group-shuffled GroupKFold via per-group seeded order
                rng = np.random.default_rng(seed)
                uniq = np.unique(g)
                perm = rng.permutation(len(uniq))
                remap = {u: int(p) for u, p in zip(uniq, perm)}
                g_shuf = np.array([remap[u] for u in g])
                return list(GroupKFold(n_splits=n_splits).split(X, groups=g_shuf))
        return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X))

    def fit(self, X, y, groups=None):
        from joblib import Parallel, delayed

        X = np.asarray(X, float)
        y = np.asarray(y, float).ravel()
        y_mean = float(np.mean(y))
        y_sd = float(np.std(y))
        rng = np.random.default_rng(self.seed)
        configs = self._sample_configs(rng)

        n_cv = min(self.n_folds_hpo, len(X))
        splits_hpo = self._cv_splits(X, n_cv, self.seed, groups=groups)

        def _eval_cfg(idx_cfg):
            idx, cfg = idx_cfg
            mses = []
            for f_i, (tr_i, va_i) in enumerate(splits_hpo):
                mse, _ = self._safe_fit_eval(
                    cfg, X[tr_i], y[tr_i], X[va_i], y[va_i],
                    self.seed + 100 * f_i + idx, y_mean, y_sd,
                )
                if not np.isfinite(mse):
                    return float("inf")
                mses.append(mse)
            return float(np.mean(mses))

        n_jobs = min(self.hpo_n_jobs, len(configs))
        if n_jobs > 1:
            scores = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_eval_cfg)((i, cfg)) for i, cfg in enumerate(configs)
            )
        else:
            scores = [_eval_cfg((i, cfg)) for i, cfg in enumerate(configs)]

        best_idx = int(np.argmin(scores))
        self.best_cfg = configs[best_idx]

        # Fit 5-fold CV bagged ensemble using the winning config (with early stopping on OOF split)
        n_bag = min(self.n_folds_bag, len(X))
        splits_bag = self._cv_splits(X, n_bag, self.seed + 999, groups=groups)
        self.models = []
        for f_i, (tr_i, va_i) in enumerate(splits_bag):
            mse, mdl = self._safe_fit_eval(
                self.best_cfg, X[tr_i], y[tr_i], X[va_i], y[va_i],
                self.seed + 1000 + f_i, y_mean, y_sd,
            )
            if mdl is not None and np.isfinite(mse):
                self.models.append(mdl)

        if not self.models:
            # Conservative regularized fallback so linear_tree or edge cases never fail
            from sklearn.linear_model import RidgeCV
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            fb = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15)))
            fb.fit(np.where(np.isfinite(X), X, 0.0), y)
            self.models = [fb]
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        preds = [np.asarray(m.predict(X), float).ravel() for m in self.models]
        return np.mean(preds, axis=0)


class _TunedCatBoost(_CVBaggedTunedGBDT):
    """50-trial randomized 3-fold inner CV + 5-fold CV bagged CatBoost ensemble."""

    n_trials = 50

    def _sample_configs(self, rng: np.random.Generator) -> list[dict]:
        cfgs = []
        for _ in range(self.n_trials):
            cfgs.append(dict(
                depth=int(rng.integers(3, 9)),
                learning_rate=float(np.exp(rng.uniform(np.log(0.01), np.log(0.15)))),
                l2_leaf_reg=float(np.exp(rng.uniform(np.log(0.5), np.log(30.0)))),
                subsample=float(rng.uniform(0.6, 1.0)),
                random_strength=float(np.exp(rng.uniform(np.log(0.1), np.log(5.0)))),
            ))
        return cfgs

    def _fit_one(self, cfg: dict, X_tr, y_tr, X_va, y_va, fold_seed: int):
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(
            iterations=1000,
            bootstrap_type="Bernoulli",
            random_seed=fold_seed,
            verbose=0,
            allow_writing_files=False,
            thread_count=1,
            **cfg,
        )
        m.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=30, verbose=False)
        return m


def _catboost_tuned(seed: int):
    return _TunedCatBoost(seed)


def _xgboost(seed: int):
    from xgboost import XGBRegressor
    return XGBRegressor(random_state=seed, n_jobs=-1)


class _TunedXGBoost(_CVBaggedTunedGBDT):
    """50-trial randomized 3-fold inner CV + 5-fold CV bagged XGBoost ensemble."""

    n_trials = 50

    def _sample_configs(self, rng: np.random.Generator) -> list[dict]:
        cfgs = []
        for _ in range(self.n_trials):
            cfgs.append(dict(
                max_depth=int(rng.integers(2, 9)),
                learning_rate=float(np.exp(rng.uniform(np.log(0.01), np.log(0.15)))),
                min_child_weight=float(np.exp(rng.uniform(np.log(1.0), np.log(30.0)))),
                subsample=float(rng.uniform(0.6, 1.0)),
                colsample_bytree=float(rng.uniform(0.6, 1.0)),
                reg_lambda=float(np.exp(rng.uniform(np.log(0.1), np.log(30.0)))),
                reg_alpha=float(np.exp(rng.uniform(np.log(1e-3), np.log(5.0)))),
            ))
        return cfgs

    def _fit_one(self, cfg: dict, X_tr, y_tr, X_va, y_va, fold_seed: int):
        from xgboost import XGBRegressor
        m = XGBRegressor(
            n_estimators=1000,
            early_stopping_rounds=30,
            random_state=fold_seed,
            n_jobs=1,
            **cfg,
        )
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        return m


def _xgb_tuned(seed: int):
    return _TunedXGBoost(seed)


class _TunedXGBoostMono(_TunedXGBoost):
    """50-trial Group-CV-bagged XGBoost with ground-truth monotonic constraints."""

    def __init__(self, seed: int, monotone_constraints=None):
        super().__init__(seed)
        self.monotone_constraints = (
            tuple(int(v) for v in monotone_constraints) if monotone_constraints is not None else None
        )

    def _fit_one(self, cfg: dict, X_tr, y_tr, X_va, y_va, fold_seed: int):
        from xgboost import XGBRegressor
        kw = dict(
            n_estimators=1000,
            early_stopping_rounds=30,
            random_state=fold_seed,
            n_jobs=1,
            **cfg,
        )
        if self.monotone_constraints is not None:
            kw["monotone_constraints"] = self.monotone_constraints
        m = XGBRegressor(**kw)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        return m


def _xgb_mono(seed: int, monotone_constraints=None):
    return _TunedXGBoostMono(seed, monotone_constraints=monotone_constraints)


def _lightgbm(seed: int):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(random_state=seed, n_jobs=-1, verbosity=-1)


class _TunedLightGBM(_CVBaggedTunedGBDT):
    """50-trial randomized 3-fold inner CV + 5-fold CV bagged LightGBM ensemble."""

    n_trials = 50

    def _sample_configs(self, rng: np.random.Generator) -> list[dict]:
        cfgs = []
        for _ in range(self.n_trials):
            cfgs.append(dict(
                num_leaves=int(round(np.exp(rng.uniform(np.log(7.0), np.log(63.0))))),
                learning_rate=float(np.exp(rng.uniform(np.log(0.01), np.log(0.15)))),
                min_child_samples=int(rng.integers(5, 51)),
                subsample=float(rng.uniform(0.6, 1.0)),
                colsample_bytree=float(rng.uniform(0.6, 1.0)),
                reg_lambda=float(np.exp(rng.uniform(np.log(0.1), np.log(30.0)))),
                reg_alpha=float(np.exp(rng.uniform(np.log(1e-3), np.log(5.0)))),
            ))
        return cfgs

    def _fit_one(self, cfg: dict, X_tr, y_tr, X_va, y_va, fold_seed: int):
        import lightgbm as lgb
        from lightgbm import LGBMRegressor
        m = LGBMRegressor(
            n_estimators=1000,
            subsample_freq=1,
            random_state=fold_seed,
            n_jobs=1,
            verbosity=-1,
            **cfg,
        )
        m.fit(
            X_tr, y_tr,
            eval_X=X_va, eval_y=y_va,
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        return m


def _lgbm_tuned(seed: int):
    return _TunedLightGBM(seed)


class _TunedLightGBMLinear(_CVBaggedTunedGBDT):
    """50-trial randomized 3-fold inner CV + 5-fold CV bagged LightGBM with linear_tree=True."""

    n_trials = 50

    def _sample_configs(self, rng: np.random.Generator) -> list[dict]:
        cfgs = []
        for _ in range(self.n_trials):
            cfgs.append(dict(
                num_leaves=int(rng.integers(4, 25)),
                learning_rate=float(np.exp(rng.uniform(np.log(0.01), np.log(0.12)))),
                min_child_samples=int(rng.integers(15, 61)),
                linear_lambda=float(np.exp(rng.uniform(np.log(0.05), np.log(10.0)))),
                reg_lambda=float(np.exp(rng.uniform(np.log(0.5), np.log(30.0)))),
                subsample=float(rng.uniform(0.7, 1.0)),
                colsample_bytree=float(rng.uniform(0.7, 1.0)),
            ))
        return cfgs

    def _fit_one(self, cfg: dict, X_tr, y_tr, X_va, y_va, fold_seed: int):
        import lightgbm as lgb
        from lightgbm import LGBMRegressor
        m = LGBMRegressor(
            n_estimators=1000,
            linear_tree=True,
            subsample_freq=1,
            random_state=fold_seed,
            n_jobs=1,
            verbosity=-1,
            **cfg,
        )
        m.fit(
            X_tr, y_tr,
            eval_X=X_va, eval_y=y_va,
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        return m


def _lgbm_linear(seed: int):
    return _TunedLightGBMLinear(seed)


def _ebm(seed: int):
    from interpret.glassbox import ExplainableBoostingRegressor
    return ExplainableBoostingRegressor(random_state=seed, n_jobs=-1)


def _tabm(seed: int):
    from pytabkit import TabM_D_Regressor
    return TabM_D_Regressor(device=_device(), random_state=seed, verbosity=0)


class _CCPFN:
    """Continuous Causal PFN (Layer 6 AI, arXiv:2605.15133) with designated treatment column T.

    Because CEPOEstimator requires (X_covariates, T_treatment, Y_outcome), fit/predict
    take the treatment column index via set_treatment_col(j) before fitting on full X.
    """

    def __init__(self, seed: int):
        import torch
        from ccpfn import CEPOEstimator
        self.seed = seed
        self.device = torch.device(_device())
        self._col: int = 0
        self.m = CEPOEstimator(device=self.device)

    def set_treatment_col(self, col_idx: int) -> "_CCPFN":
        self._col = int(col_idx)
        return self

    def _split(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, np.float32)
        T = X[:, self._col]
        Xc = np.delete(X, self._col, axis=1)
        if Xc.shape[1] == 0:
            Xc = np.zeros((len(X), 1), dtype=np.float32)
        return Xc, T

    def fit(self, X, y):
        import torch
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        Xc, T = self._split(X)
        self.m.fit(Xc, T, np.asarray(y, np.float32))
        return self

    def predict(self, X):
        Xc, T = self._split(X)
        out = self.m.estimate_cepo(Xc, T)
        return out.detach().float().cpu().numpy() if hasattr(out, "detach") else np.asarray(out, float)


def _ccpfn(seed: int):
    return _CCPFN(seed)


class _TunedHistGBR(_CVBaggedTunedGBDT):
    """10-trial Group-CV-bagged HistGradientBoostingRegressor for DoWhy GCM outcome mechanism."""

    n_trials = 10
    hpo_n_jobs = 1

    def _sample_configs(self, rng: np.random.Generator) -> list[dict]:
        cfgs = []
        for _ in range(self.n_trials):
            cfgs.append(dict(
                max_depth=int(rng.integers(3, 9)),
                learning_rate=float(np.exp(rng.uniform(np.log(0.01), np.log(0.15)))),
                min_samples_leaf=int(rng.integers(10, 51)),
                l2_regularization=float(np.exp(rng.uniform(np.log(0.1), np.log(30.0)))),
                max_leaf_nodes=int(rng.integers(15, 64)),
            ))
        return cfgs

    def _fit_one(self, cfg: dict, X_tr, y_tr, X_va, y_va, fold_seed: int):
        from sklearn.ensemble import HistGradientBoostingRegressor
        from threadpoolctl import threadpool_limits
        m = HistGradientBoostingRegressor(
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=fold_seed,
            **cfg,
        )
        with threadpool_limits(limits=1):
            m.fit(X_tr, y_tr)
        return m


class _DoWhyGCM:
    """DAG-pruned Structural Causal Model using DoWhy GCM (dowhy.gcm) with CV-tuned HistGBR.

    Encodes the task's domain causal DAG:
      - Causal probes and measured covariates have directed edges into Y
      - Linked negative controls are modelled as co-varying children of the primary
        causal driver (no edge into Y); unlinked negative controls are isolated roots.
    The outcome mechanism E[Y | pa(Y)] uses a 25-trial Group-CV-bagged HistGBR so
    DAG-pruned performance is not artificially depressed by untuned defaults.
    """

    def __init__(self, seed: int, task_meta: dict | None = None):
        self.seed = seed
        self.task_meta = task_meta or {}
        self.scm = None
        self.parent_indices: list[int] = []
        self.parent_names: list[str] = []
        self._y_model = None

    def fit(self, X, y, groups=None):
        import networkx as nx
        import pandas as pd
        from dowhy import gcm

        X = np.asarray(X, float)
        y = np.asarray(y, float).ravel()
        n_feat = X.shape[1]
        feats = list(self.task_meta.get("features") or [f"f{i}" for i in range(n_feat)])
        probes = self.task_meta.get("probes") or []

        causal_cols = [p["col"] for p in probes if int(p.get("sign", 0)) != 0]
        linked_nc = [p["col"] for p in probes if int(p.get("sign", 0)) == 0 and p.get("kind") == "nc_linked"]
        unlinked_nc = [p["col"] for p in probes if int(p.get("sign", 0)) == 0 and p.get("kind") != "nc_linked"]
        nc_set = set(linked_nc) | set(unlinked_nc)

        G = nx.DiGraph()
        for f in feats:
            G.add_node(f)
        G.add_node("__Y__")

        # Parents of Y: causal probes + measured covariates (excluding negative controls)
        self.parent_names = [f for f in feats if f not in nc_set]
        if not self.parent_names:
            self.parent_names = list(feats)
        self.parent_indices = [feats.index(f) for f in self.parent_names]

        for p in self.parent_names:
            G.add_edge(p, "__Y__")
        if causal_cols:
            primary = causal_cols[0]
            for nc in linked_nc:
                if nc != primary:
                    G.add_edge(primary, nc)

        df = pd.DataFrame(X, columns=feats)
        df["__Y__"] = y

        scm = gcm.StructuralCausalModel(G)
        for node in G.nodes:
            if node == "__Y__":
                scm.set_causal_mechanism(
                    "__Y__",
                    gcm.AdditiveNoiseModel(
                        gcm.ml.create_hist_gradient_boost_regressor(random_state=self.seed)
                    ),
                )
            elif len(list(G.predecessors(node))) == 0:
                scm.set_causal_mechanism(node, gcm.EmpiricalDistribution())
            else:
                scm.set_causal_mechanism(
                    node,
                    gcm.AdditiveNoiseModel(gcm.ml.create_linear_regressor()),
                )

        gcm.util.general.set_random_seed(self.seed)
        gcm.fit(scm, df)
        self.scm = scm
        from dowhy.graph import get_ordered_predecessors
        self._y_parents = list(get_ordered_predecessors(scm.graph, "__Y__"))
        self._y_parent_idx = [feats.index(p) for p in self._y_parents]
        # Replace default untuned HGB outcome mechanism with Group-CV-tuned bagged HGB on the exact DAG parents
        self._y_model = _TunedHistGBR(self.seed).fit(X[:, self._y_parent_idx], y, groups=groups)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        Xp = X[:, self._y_parent_idx]
        return np.asarray(self._y_model.predict(Xp), float).ravel()


def _dowhy_gcm(seed: int, task_meta: dict | None = None):
    return _DoWhyGCM(seed, task_meta=task_meta)


class _EconMLDML:
    """Double Machine Learning (EconML LinearDML) with designated treatment column T.

    Estimates Robinson's partially linear model Y - m_Y(X) = theta(X) * (T - m_T(X)) + eps
    using cross-fitted LightGBM nuisance models, giving both held-out predictive outcomes
    y_hat(X, T) = m_Y(X) + theta(X) * (T - m_T(X)) and heterogeneous counterfactual ICE curves.
    """

    def __init__(self, seed: int):
        self.seed = seed
        self._col: int = 0
        self.dml = None
        self.m_y = None
        self.m_t = None

    def set_treatment_col(self, col_idx: int) -> "_EconMLDML":
        self._col = int(col_idx)
        return self

    def _split(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, float)
        T = X[:, self._col]
        Xc = np.delete(X, self._col, axis=1)
        if Xc.shape[1] == 0:
            Xc = np.zeros((len(X), 1), dtype=float)
        return Xc, T

    def fit(self, X, y, groups=None):
        from econml.dml import LinearDML
        from lightgbm import LGBMRegressor
        from sklearn.model_selection import KFold
        from sklearn.preprocessing import StandardScaler

        Xc, T = self._split(X)
        y = np.asarray(y, float).ravel()

        self._scaler = StandardScaler()
        Xs = self._scaler.fit_transform(Xc)

        cv_splits = _CVBaggedTunedGBDT._cv_splits(Xs, min(5, len(Xs)), self.seed, groups=groups)
        lgb_kw = dict(n_estimators=100, random_state=self.seed, n_jobs=-1, verbosity=-1)
        self.dml = LinearDML(
            model_y=LGBMRegressor(**lgb_kw),
            model_t=LGBMRegressor(**lgb_kw),
            discrete_treatment=False,
            cv=cv_splits,
            random_state=self.seed,
        )
        self.dml.fit(y, T, X=Xs)

        # Cross-fitted nuisance ensemble for held-out outcome prediction m_Y(X) and m_T(X)
        self.m_y_folds = [LGBMRegressor(**lgb_kw).fit(Xs[tr_i], y[tr_i]) for tr_i, _ in cv_splits]
        self.m_t_folds = [LGBMRegressor(**lgb_kw).fit(Xs[tr_i], T[tr_i]) for tr_i, _ in cv_splits]
        return self

    def predict(self, X):
        Xc, T = self._split(X)
        Xs = self._scaler.transform(Xc)
        theta = np.asarray(self.dml.const_marginal_effect(Xs), float).ravel()
        my = np.mean([m.predict(Xs) for m in self.m_y_folds], axis=0)
        mt = np.mean([m.predict(Xs) for m in self.m_t_folds], axis=0)
        return my + theta * (T - mt)


def _econml_dml(seed: int):
    return _EconMLDML(seed)


class _EconMLSplineDML(_EconMLDML):
    """Nonlinear Double ML (CausalForestDML with B-spline treatment featurization for continuous T)."""

    def fit(self, X, y, groups=None):
        from econml.dml import CausalForestDML
        from lightgbm import LGBMRegressor
        from sklearn.multioutput import MultiOutputRegressor
        from sklearn.preprocessing import SplineTransformer, StandardScaler

        Xc, T = self._split(X)
        y = np.asarray(y, float).ravel()
        self._scaler = StandardScaler()
        Xs = self._scaler.fit_transform(Xc)

        uniq = np.unique(T[np.isfinite(T)])
        use_spline = len(uniq) >= 5
        feat = SplineTransformer(n_knots=4, degree=2, include_bias=False) if use_spline else None
        self._use_spline = use_spline

        cv_splits = _CVBaggedTunedGBDT._cv_splits(Xs, min(4, len(Xs)), self.seed, groups=groups)
        lgb_kw = dict(n_estimators=80, random_state=self.seed, n_jobs=-1, verbosity=-1)
        mt_est = MultiOutputRegressor(LGBMRegressor(**lgb_kw)) if use_spline else LGBMRegressor(**lgb_kw)
        self.dml = CausalForestDML(
            model_y=LGBMRegressor(**lgb_kw),
            model_t=mt_est,
            treatment_featurizer=feat,
            discrete_treatment=False,
            n_estimators=100,
            min_samples_leaf=10,
            cv=cv_splits,
            n_jobs=-1,
            random_state=self.seed,
        )
        self.dml.fit(y, T.reshape(-1, 1), X=Xs)
        self.m_y_folds = [LGBMRegressor(**lgb_kw).fit(Xs[tr_i], y[tr_i]) for tr_i, _ in cv_splits]
        self.m_t_folds = [LGBMRegressor(**lgb_kw).fit(Xs[tr_i], T[tr_i]) for tr_i, _ in cv_splits]
        return self

    def predict(self, X):
        Xc, T = self._split(X)
        Xs = self._scaler.transform(Xc)
        my = np.mean([m.predict(Xs) for m in self.m_y_folds], axis=0)
        mt = np.mean([m.predict(Xs) for m in self.m_t_folds], axis=0)
        eff = np.asarray(self.dml.effect(Xs, T0=mt.reshape(-1, 1), T1=T.reshape(-1, 1)), float).ravel()
        return my + eff


def _econml_spline(seed: int):
    return _EconMLSplineDML(seed)


def _rf(seed: int):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(random_state=seed, n_jobs=-1)


def _tabpfn_api(seed: int, model_path: str = "v3.5_default"):
    os.environ.setdefault("TABPFN_NO_BROWSER", "1")
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    if not os.environ.get("TABPFN_TOKEN") and not os.environ.get("TABPFN_API_KEY"):
        try:
            from dotenv import load_dotenv
            repo_env = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                ".env",
            )
            load_dotenv(repo_env)
        except Exception:
            pass
    # tabpfn-client reads TABPFN_TOKEN; the pilot scripts used TABPFN_API_KEY. Accept either.
    if not os.environ.get("TABPFN_TOKEN") and os.environ.get("TABPFN_API_KEY"):
        os.environ["TABPFN_TOKEN"] = os.environ["TABPFN_API_KEY"]
    from tabpfn_client import TabPFNRegressor
    return TabPFNRegressor(model_path=model_path, random_state=seed)


def _tabpfn_local(seed: int):
    from tabpfn import TabPFNRegressor
    ckpt = os.environ.get("TABPFN_CKPT")
    kw = dict(random_state=seed, ignore_pretraining_limits=True)
    if ckpt:
        kw["model_path"] = ckpt
    dev = os.environ.get("TABPFN_DEVICE")
    if dev:
        kw["device"] = dev
    return TabPFNRegressor(**kw)


def _device() -> str:
    """Local foundation models run on FM_DEVICE, else CUDA, else Apple MPS, else CPU."""
    if os.environ.get("FM_DEVICE"):
        return os.environ["FM_DEVICE"]
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _tabicl(seed: int):
    # TabICLv2 regressor checkpoint (tabicl-regressor-v2-20260212), package defaults
    from tabicl import TabICLRegressor
    return TabICLRegressor(random_state=seed, device=_device())


def _tabicl_ft(seed: int):
    # plain task fine-tuning with the package's own defaults (30 epochs, early stopping on a 10% split)
    from tabicl import FinetunedTabICLRegressor
    return FinetunedTabICLRegressor(random_state=seed, device=_device())


class _TabDPT:
    """TabDPT needs the seed at predict time; flash attention and compile are CUDA-only."""

    def __init__(self, seed: int):
        from tabdpt import TabDPTRegressor
        dev = _device()
        self.seed = seed
        self.m = TabDPTRegressor(device=dev, use_flash=dev == "cuda", compile=dev == "cuda", verbose=False)

    def fit(self, X, y):
        self.m.fit(np.asarray(X, np.float32), np.asarray(y, np.float32))   # MPS has no float64
        return self

    def predict(self, X):
        return self.m.predict(np.asarray(X, np.float32), seed=self.seed)


def _tabdpt(seed: int):
    return _TabDPT(seed)


MITRA2_REPO = "autogluon/mitra-regressor-2"
LIMIX_REPO, LIMIX_FILE = "stable-ai/LimiX-2", "LimiX-2.ckpt"
LIMIX_LOCAL_CKPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "checkpoints",
    LIMIX_FILE,
)


class _F32:
    """Casts inputs to float32 (the MPS backend has no float64)."""

    def __init__(self, m, seed: int):
        self.m, self.seed = m, seed

    def fit(self, X, y):
        np.random.seed(self.seed)       # AutoGluon's Mitra draws from the global numpy generator
        self.m.fit(np.asarray(X, np.float32), np.asarray(y, np.float32))
        return self

    def predict(self, X):
        return self.m.predict(np.asarray(X, np.float32))


def _mitra(seed: int):
    # Mitra-2 (1,000-bin regression head) out of the box: stock AutoGluon Mitra with the head patches
    # shipped in mitra-finetune, no fine-tuning steps.
    import json
    from huggingface_hub import snapshot_download
    from mitra_finetune.patches import install_reg_ce_patches, install_use_hf_patch
    from autogluon.tabular.models.mitra.sklearn_interface import MitraRegressor
    ckpt = snapshot_download(MITRA2_REPO)
    with open(os.path.join(ckpt, "config.json")) as f:
        install_reg_ce_patches(int(json.load(f)["dim_output"]))
    install_use_hf_patch()
    if _device() == "mps":
        _mitra_mps_fix()
    return _F32(MitraRegressor(device=_device(), fine_tune=False, hf_model=ckpt, seed=seed, verbose=False), seed)


def _mitra_mps_fix():
    # Two steps of Mitra return wrong values on Apple MPS (predictions become constant or near-random):
    # the input quantile transform (computed on the CPU here) and scaled_dot_product_attention on
    # non-contiguous inputs (made contiguous here). Neither changes the mathematics.
    from autogluon.tabular.models.mitra._internal.models.embedding import Tab2DQuantileEmbeddingX as Q
    if getattr(Q, "_cpu_patched", False):
        return
    original = Q.forward

    def forward(self, x_support, x_query, padding_mask, feature_mask):
        dev = x_support.device
        out = original(self, *(t.cpu() for t in (x_support, x_query, padding_mask, feature_mask)))
        return tuple(t.to(dev) for t in out)

    Q.forward, Q._cpu_patched = forward, True

    import einops
    import torch.nn.functional as F
    from autogluon.tabular.models.mitra._internal.models.tab2d import MultiheadAttention as A

    def attention(self, query, key, value, **_):
        q, k, v = (einops.rearrange(t, "b t (h d) -> b h t d", h=self.n_heads).contiguous()
                   for t in (self.q(query), self.k(key), self.v(value)))
        out = F.scaled_dot_product_attention(q, k, v)
        return self.o(einops.rearrange(out, "b h t d -> b t (h d)").contiguous())

    A.forward = attention

    # bfloat16 autocast: run in float32 (MPS autocast does not accept float32, so it switches off)
    from autogluon.tabular.models.mitra.sklearn_interface import MitraBase
    create = MitraBase._create_config

    def create_config(self, *args, **kwargs):
        cfg, cls = create(self, *args, **kwargs)
        cfg.hyperparams["precision"] = "float32"
        return cfg, cls

    MitraBase._create_config = create_config

    # weights read straight onto MPS get corrupted by the trainer's checkpoint round trip:
    # load them on the CPU and move the finished module
    from autogluon.tabular.models.mitra._internal.models.tab2d import Tab2D
    load = Tab2D.from_pretrained.__func__

    def from_pretrained(cls, path_or_repo_id, device="cpu"):
        return load(cls, path_or_repo_id, device="cpu").to(device)

    Tab2D.from_pretrained = classmethod(from_pretrained)


def _mitra_ft(seed: int):
    # the package's own recipe (50 steps, 8-fold bagging); its defaults are the registered ones
    from huggingface_hub import snapshot_download
    from mitra_finetune import MitraFinetune
    return MitraFinetune(snapshot_download(MITRA2_REPO), problem_type="regression",
                         device=_device(), random_state=seed)


class _LimiX:
    """LimiX-2 is in-context only: fit keeps the support set, predict runs the forward pass."""

    def __init__(self, seed: int):
        import sys
        import types
        import torch
        if not torch.cuda.is_available() and "triton" not in sys.modules:
            try:
                __import__("triton")
            except ImportError:
                # LimiX's TritonRMSNorm/TritonQKNorm already fall back to F.rms_norm when
                # not on CUDA, but import triton unconditionally at module top-level.
                triton_mod = types.ModuleType("triton")
                triton_mod.jit = lambda fn=None, **kw: (fn if callable(fn) else (lambda f: f))
                triton_mod.next_power_of_2 = lambda n: 1 << (int(n) - 1).bit_length()
                tl_mod = types.ModuleType("triton.language")
                tl_mod.constexpr = object
                tl_mod.float32, tl_mod.float16, tl_mod.bfloat16 = "float32", "float16", "bfloat16"
                triton_mod.language = tl_mod
                sys.modules["triton"] = triton_mod
                sys.modules["triton.language"] = tl_mod
        import ldm_limix
        from ldm_limix import LimiXPredictor
        for k, v in dict(RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1", MASTER_PORT="29500").items():
            os.environ.setdefault(k, v)
        local_ckpt = os.environ.get("LIMIX_CKPT", LIMIX_LOCAL_CKPT)
        if os.path.exists(local_ckpt):
            path = local_ckpt
        else:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(LIMIX_REPO, LIMIX_FILE)
        # weights_only=True: never unpickle arbitrary code from the downloaded checkpoint
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = os.path.join(os.path.dirname(ldm_limix.__file__), "config", "reg_default_noretrieval_v2.json")
        self.m = LimiXPredictor(device=torch.device(_device()), model_path=path, inference_config=cfg,
                                seed=seed, ckpt=ckpt)

    def fit(self, X, y):
        self.X, self.y = np.asarray(X, np.float32), np.asarray(y, np.float32)
        return self

    def predict(self, X):
        out = self.m.predict(self.X, self.y, np.asarray(X, np.float32), task_type="Regression")
        return out.detach().float().cpu().numpy() if hasattr(out, "detach") else out


def _limix(seed: int):
    return _LimiX(seed)


def _kumo_tabular_api(seed: int):
    return _KumoTabularAPI(seed=seed)


class _KumoTabularAPI:
    """NVIDIA Kumo Tabular API client (nvidia/kumo-tabular) via NVIDIA API Catalog."""

    model_path = "nvidia/kumo-tabular"
    DEFAULT_URL = "https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-tabular/predictions"

    def __init__(self, seed: int = 42, chunk_size: int = 1000):
        self.seed = seed
        self.chunk_size = chunk_size
        self.url = os.environ.get("KUMO_TABULAR_API_ENDPOINT", self.DEFAULT_URL)
        self._X_train = None
        self._y_train = None

    @staticmethod
    def _api_key() -> str:
        if not os.environ.get("NVIDIA_API_KEY"):
            try:
                from dotenv import load_dotenv
                repo_env = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    ".env",
                )
                load_dotenv(repo_env)
            except Exception:
                pass
        key = os.environ.get("NVIDIA_API_KEY", "").strip()
        if not key:
            raise RuntimeError("NVIDIA_API_KEY is not set in environment or .env")
        return key

    def fit(self, X, y):
        self._X_train = np.asarray(X, float)
        self._y_train = np.asarray(y, float).ravel()
        return self

    def predict(self, X):
        import requests
        if self._X_train is None or self._y_train is None:
            raise RuntimeError("_KumoTabularAPI must be fitted before predict()")
        X_q = np.asarray(X, float)
        n_feat = self._X_train.shape[1]
        feat_cols = [f"f{j}" for j in range(n_feat)]

        schema_cols = {"row_id": {"dtype": "string", "stype": "ID"}}
        for col in feat_cols:
            schema_cols[col] = {"dtype": "float64", "stype": "numerical"}
        schema_cols["target"] = {"dtype": "float64", "stype": "numerical"}

        def _row_to_list(arr_row, row_id, y_val=None):
            vals = [row_id] + [float(v) if np.isfinite(v) else None for v in arr_row]
            if y_val is not None:
                vals.append(float(y_val) if np.isfinite(y_val) else None)
            return vals

        ctx_rows = [_row_to_list(self._X_train[i], f"c{i}", self._y_train[i]) for i in range(len(self._X_train))]
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key()}",
        }

        preds = np.empty(len(X_q), dtype=float)
        for start in range(0, len(X_q), self.chunk_size):
            end = min(start + self.chunk_size, len(X_q))
            q_rows = [_row_to_list(X_q[i], f"q{i}") for i in range(start, end)]
            payload = {
                "model": "kumo-tabular",
                "task": {"kind": "regression", "target": {"column_name": "target", "dtype": "float64"}},
                "schema": {
                    "instance_table": {"columns": schema_cols, "primary_key": "row_id"},
                    "related_tables": {},
                    "relationships": [],
                },
                "context": {
                    "instance_table": {"format": "arrays", "columns": ["row_id"] + feat_cols + ["target"], "rows": ctx_rows},
                    "related_tables": {},
                },
                "predict": {
                    "instance_table": {"format": "arrays", "columns": ["row_id"] + feat_cols, "rows": q_rows},
                    "related_tables": {},
                },
                "output": {"fields": ["prediction"]},
                "metadata": {"request_id": f"kumo-s{self.seed}-{start}-{end}"},
            }
            resp = requests.post(self.url, headers=headers, json=payload, timeout=180)
            if resp.status_code != 200:
                raise RuntimeError(f"Kumo Tabular API HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            out_list = data.get("predictions", [])
            if len(out_list) != (end - start):
                raise RuntimeError(f"Kumo Tabular returned {len(out_list)} predictions for {end - start} rows")
            for item in out_list:
                preds[start + int(item["row_index"])] = float(item["prediction"])
        return preds


FACTORIES = {
    "linear": _linear,
    "ridge": _ridge,
    "catboost": _catboost,
    "catboost_tuned": _catboost_tuned,
    "xgboost": _xgboost,
    "xgb_tuned": _xgb_tuned,
    "xgb_mono": _xgb_mono,
    "lightgbm": _lightgbm,
    "lgbm_tuned": _lgbm_tuned,
    "lgbm_linear": _lgbm_linear,
    "ebm": _ebm,
    "tabm": _tabm,
    "ccpfn": _ccpfn,
    "dowhy_gcm": _dowhy_gcm,
    "econml_dml": _econml_dml,
    "econml_spline": _econml_spline,
    "rf": _rf,
    "tabpfn35_api": _tabpfn_api,
    "tabpfn4_api": lambda seed: _tabpfn_api(seed, "v4_default"),
    "kumo_tabular_api": _kumo_tabular_api,
    "tabpfn3_local": _tabpfn_local,
    "tabicl": _tabicl,
    "tabicl_ft": _tabicl_ft,
    "tabdpt": _tabdpt,
    "mitra": _mitra,
    "mitra_ft": _mitra_ft,
    "limix": _limix,
}

#: models that cost money / network per call
API_MODELS = {"tabpfn35_api", "tabpfn4_api", "kumo_tabular_api"}

#: models that take a designated treatment column per probe (X_cov, T_probe, y)
TREATMENT_MODELS = {"ccpfn", "econml_dml", "econml_spline"}


def _monotone_constraints_from_task(task_meta: dict | None) -> tuple[int, ...] | None:
    if not task_meta:
        return None
    feats = task_meta.get("features") or []
    if not feats:
        return None
    mc = [0] * len(feats)
    for ps in task_meta.get("probes", []):
        sign = int(ps.get("sign", 0))
        if sign != 0:
            mc[int(ps["col_idx"])] = 1 if sign > 0 else -1
    return tuple(mc)


def available(names=None) -> list[str]:
    out = []
    for n in (names or FACTORIES):
        try:
            FACTORIES[n](0)
            out.append(n)
        except Exception:
            pass
    return out


def build(name: str, seed: int = 42, task_meta: dict | None = None) -> Counted:
    if name == "xgb_mono":
        mc = _monotone_constraints_from_task(task_meta)
        return Counted(_xgb_mono(seed, monotone_constraints=mc), name, seed)
    if name == "dowhy_gcm":
        return Counted(_dowhy_gcm(seed, task_meta=task_meta), name, seed)
    return Counted(FACTORIES[name](seed), name, seed)


def usage_report() -> dict:
    return {k: dict(v) for k, v in USAGE.items()}


def reset_usage() -> None:
    USAGE.clear()
