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
    "catboost", "catboost_tuned", "xgboost", "xgb_tuned", "xgb_mono", "lightgbm", "ebm",
    "tabpfn35_api", "tabpfn4_api", "tabicl", "tabicl_ft", "tabdpt", "mitra",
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

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float).ravel()
        if self.cached:             # defer: a fully cached run never contacts the API
            self._train, self._train_key, self._fitted = (X, y), _digest(X, y), False
            return self
        _count(self.name, "fit_rows", len(X))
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


class _TunedCatBoost:
    """3-fold inner CV over regularized depth / learning-rate / L2 configs."""

    GRID = [
        dict(depth=4, learning_rate=0.06, iterations=350, l2_leaf_reg=10.0),
        dict(depth=4, learning_rate=0.09, iterations=350, l2_leaf_reg=3.0),
        dict(depth=6, learning_rate=0.05, iterations=350, l2_leaf_reg=12.0),
        dict(depth=6, learning_rate=0.09, iterations=350, l2_leaf_reg=3.0),
        dict(depth=8, learning_rate=0.05, iterations=300, l2_leaf_reg=15.0),
    ]

    def __init__(self, seed: int):
        self.seed = seed
        self.best_model = None

    def fit(self, X, y):
        from catboost import CatBoostRegressor
        from sklearn.model_selection import KFold

        X = np.asarray(X, float)
        y = np.asarray(y, float).ravel()
        kf = KFold(n_splits=3, shuffle=True, random_state=self.seed)
        best_mse = float("inf")
        best_cfg = self.GRID[0]
        for cfg in self.GRID:
            mses = []
            for tr_i, va_i in kf.split(X):
                m = CatBoostRegressor(random_seed=self.seed, verbose=0, allow_writing_files=False, thread_count=-1, **cfg)
                m.fit(X[tr_i], y[tr_i])
                pred = m.predict(X[va_i])
                mses.append(float(np.mean((y[va_i] - pred) ** 2)))
            mean_mse = float(np.mean(mses))
            if mean_mse < best_mse:
                best_mse = mean_mse
                best_cfg = cfg
        self.best_model = CatBoostRegressor(random_seed=self.seed, verbose=0, allow_writing_files=False, thread_count=-1, **best_cfg)
        self.best_model.fit(X, y)
        return self

    def predict(self, X):
        return np.asarray(self.best_model.predict(np.asarray(X, float)), float).ravel()


def _catboost_tuned(seed: int):
    return _TunedCatBoost(seed)


def _xgboost(seed: int):
    from xgboost import XGBRegressor
    return XGBRegressor(random_state=seed, n_jobs=-1)


class _TunedXGBoost:
    """3-fold inner CV over regularized depth, min_child_weight, subsampling, and L2 configs."""

    GRID = [
        dict(max_depth=3, learning_rate=0.05, n_estimators=250, min_child_weight=15, subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0),
        dict(max_depth=3, learning_rate=0.08, n_estimators=250, min_child_weight=5, subsample=0.85, colsample_bytree=0.85, reg_lambda=3.0),
        dict(max_depth=4, learning_rate=0.05, n_estimators=250, min_child_weight=15, subsample=0.8, colsample_bytree=0.8, reg_lambda=12.0),
        dict(max_depth=4, learning_rate=0.08, n_estimators=250, min_child_weight=5, subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0),
        dict(max_depth=6, learning_rate=0.04, n_estimators=300, min_child_weight=20, subsample=0.8, colsample_bytree=0.8, reg_lambda=15.0),
    ]

    def __init__(self, seed: int):
        self.seed = seed
        self.best_model = None

    def fit(self, X, y):
        from sklearn.model_selection import KFold
        from xgboost import XGBRegressor

        X = np.asarray(X, float)
        y = np.asarray(y, float).ravel()
        kf = KFold(n_splits=3, shuffle=True, random_state=self.seed)
        best_mse = float("inf")
        best_cfg = self.GRID[0]
        for cfg in self.GRID:
            mses = []
            for tr_i, va_i in kf.split(X):
                m = XGBRegressor(random_state=self.seed, n_jobs=-1, **cfg)
                m.fit(X[tr_i], y[tr_i])
                pred = m.predict(X[va_i])
                mses.append(float(np.mean((y[va_i] - pred) ** 2)))
            mean_mse = float(np.mean(mses))
            if mean_mse < best_mse:
                best_mse = mean_mse
                best_cfg = cfg
        self.best_model = XGBRegressor(random_state=self.seed, n_jobs=-1, **best_cfg)
        self.best_model.fit(X, y)
        return self

    def predict(self, X):
        return np.asarray(self.best_model.predict(np.asarray(X, float)), float).ravel()


def _xgb_tuned(seed: int):
    return _TunedXGBoost(seed)


def _xgb_mono(seed: int, monotone_constraints=None):
    from xgboost import XGBRegressor
    kw = dict(random_state=seed, n_jobs=-1)
    if monotone_constraints is not None:
        kw["monotone_constraints"] = tuple(int(v) for v in monotone_constraints)
    return XGBRegressor(**kw)


def _lightgbm(seed: int):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(random_state=seed, n_jobs=-1, verbosity=-1)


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


class _DoWhyGCM:
    """Explicit DAG-based Structural Causal Model using DoWhy GCM (dowhy.gcm).

    Encodes the task's domain causal DAG:
      - Causal probes and measured covariates have directed edges into Y
      - Linked negative controls are modelled as co-varying children of the primary
        causal driver (no edge into Y); unlinked negative controls are isolated roots.
    """

    def __init__(self, seed: int, task_meta: dict | None = None):
        self.seed = seed
        self.task_meta = task_meta or {}
        self.scm = None
        self.parent_indices: list[int] = []
        self.parent_names: list[str] = []

    def fit(self, X, y):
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
        # Linked negative controls modelled as co-varying proxies of the primary causal probe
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
        self._y_model = scm.causal_mechanism("__Y__").prediction_model
        # Preserve the exact parent column order expected by DoWhy's fitted prediction_model
        from dowhy.graph import get_ordered_predecessors
        self._y_parents = list(get_ordered_predecessors(scm.graph, "__Y__"))
        self._y_parent_idx = [feats.index(p) for p in self._y_parents]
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

    def fit(self, X, y):
        from econml.dml import LinearDML
        from lightgbm import LGBMRegressor
        from sklearn.linear_model import RidgeCV
        from sklearn.preprocessing import StandardScaler

        Xc, T = self._split(X)
        y = np.asarray(y, float).ravel()

        self._scaler = StandardScaler()
        Xs = self._scaler.fit_transform(Xc)

        lgb_kw = dict(n_estimators=100, random_state=self.seed, n_jobs=-1, verbosity=-1)
        self.dml = LinearDML(
            model_y=LGBMRegressor(**lgb_kw),
            model_t=LGBMRegressor(**lgb_kw),
            discrete_treatment=False,
            cv=3,
            random_state=self.seed,
        )
        self.dml.fit(y, T, X=Xs)

        # Fit full-sample nuisance expectations m_Y(X) and m_T(X) for outcome prediction
        self.m_y = LGBMRegressor(**lgb_kw).fit(Xs, y)
        self.m_t = LGBMRegressor(**lgb_kw).fit(Xs, T)
        return self

    def predict(self, X):
        Xc, T = self._split(X)
        Xs = self._scaler.transform(Xc)
        theta = np.asarray(self.dml.const_marginal_effect(Xs), float).ravel()
        my = np.asarray(self.m_y.predict(Xs), float).ravel()
        mt = np.asarray(self.m_t.predict(Xs), float).ravel()
        return my + theta * (T - mt)


def _econml_dml(seed: int):
    return _EconMLDML(seed)


class _EconMLSplineDML(_EconMLDML):
    """Nonlinear Double ML (CausalForestDML with B-spline treatment featurization for continuous T)."""

    def fit(self, X, y):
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

        lgb_kw = dict(n_estimators=60, random_state=self.seed, n_jobs=-1, verbosity=-1)
        mt_est = MultiOutputRegressor(LGBMRegressor(**lgb_kw)) if use_spline else LGBMRegressor(**lgb_kw)
        self.dml = CausalForestDML(
            model_y=LGBMRegressor(**lgb_kw),
            model_t=mt_est,
            treatment_featurizer=feat,
            discrete_treatment=False,
            n_estimators=80,
            min_samples_leaf=10,
            cv=2,
            n_jobs=-1,
            random_state=self.seed,
        )
        self.dml.fit(y, T.reshape(-1, 1), X=Xs)
        self.m_y = LGBMRegressor(**lgb_kw).fit(Xs, y)
        self.m_t = LGBMRegressor(**lgb_kw).fit(Xs, T)
        return self

    def predict(self, X):
        Xc, T = self._split(X)
        Xs = self._scaler.transform(Xc)
        my = np.asarray(self.m_y.predict(Xs), float).ravel()
        mt = np.asarray(self.m_t.predict(Xs), float).ravel()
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


FACTORIES = {
    "linear": _linear,
    "ridge": _ridge,
    "catboost": _catboost,
    "catboost_tuned": _catboost_tuned,
    "xgboost": _xgboost,
    "xgb_tuned": _xgb_tuned,
    "xgb_mono": _xgb_mono,
    "lightgbm": _lightgbm,
    "ebm": _ebm,
    "tabm": _tabm,
    "ccpfn": _ccpfn,
    "dowhy_gcm": _dowhy_gcm,
    "econml_dml": _econml_dml,
    "econml_spline": _econml_spline,
    "rf": _rf,
    "tabpfn35_api": _tabpfn_api,
    "tabpfn4_api": lambda seed: _tabpfn_api(seed, "v4_default"),
    "tabpfn3_local": _tabpfn_local,
    "tabicl": _tabicl,
    "tabicl_ft": _tabicl_ft,
    "tabdpt": _tabdpt,
    "mitra": _mitra,
    "mitra_ft": _mitra_ft,
    "limix": _limix,
}

#: models that cost money / network per call
API_MODELS = {"tabpfn35_api", "tabpfn4_api"}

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
