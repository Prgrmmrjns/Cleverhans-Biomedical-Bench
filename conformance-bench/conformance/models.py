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
NATIVE_MISSING = {"catboost", "xgboost", "tabpfn35_api"}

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


def _catboost(seed: int):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(random_seed=seed, verbose=0, allow_writing_files=False)


def _xgboost(seed: int):
    from xgboost import XGBRegressor
    return XGBRegressor(random_state=seed, n_jobs=-1)


def _rf(seed: int):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(random_state=seed, n_jobs=-1)


def _tabpfn_api(seed: int, model_path: str = "v3.5_default"):
    os.environ.setdefault("TABPFN_NO_BROWSER", "1")
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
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


def _tabicl(seed: int):
    from tabicl import TabICLRegressor
    return TabICLRegressor(random_state=seed)


def _tabdpt(seed: int):
    from tabdpt import TabDPTRegressor
    return TabDPTRegressor()


def _mitra(seed: int):
    from autogluon.tabular.models.mitra.mitra_model import MitraModel  # noqa
    raise NotImplementedError("Mitra is wired through AutoGluon; see tasks/README")


FACTORIES = {
    "linear": _linear,
    "catboost": _catboost,
    "xgboost": _xgboost,
    "rf": _rf,
    "tabpfn35_api": _tabpfn_api,
    "tabpfn3_local": _tabpfn_local,
    "tabicl": _tabicl,
    "tabdpt": _tabdpt,
    "mitra": _mitra,
}

#: models that cost money / network per call
API_MODELS = {"tabpfn35_api"}


def available(names=None) -> list[str]:
    out = []
    for n in (names or FACTORIES):
        try:
            FACTORIES[n](0)
            out.append(n)
        except Exception:
            pass
    return out


def build(name: str, seed: int = 42) -> Counted:
    return Counted(FACTORIES[name](seed), name, seed)


def usage_report() -> dict:
    return {k: dict(v) for k, v in USAGE.items()}


def reset_usage() -> None:
    USAGE.clear()
