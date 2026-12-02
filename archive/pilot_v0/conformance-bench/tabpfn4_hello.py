"""Minimal TabPFN-4 API call on a public toy dataset (scikit-learn diabetes).

  uv run --no-project --python 3.12 --with tabpfn-client==0.11.2 python tabpfn4_hello.py

Needs TABPFN_TOKEN in the environment. Nothing runs locally except data loading.
"""
import os
import time

os.environ.setdefault("TABPFN_NO_BROWSER", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from tabpfn_client import TabPFNRegressor, estimate_cost, get_api_usage

X, y = load_diabetes(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)

print("estimate:", estimate_cost(Xtr, Xte, model_version="v4"))
t = time.time()
model = TabPFNRegressor(model_path="v4_default", random_state=42).fit(Xtr, ytr)
pred = model.predict(Xte)
print(f"train {len(Xtr)} rows, test {len(Xte)} rows, {time.time() - t:.1f} s")
print(f"RMSE {np.sqrt(np.mean((pred - yte) ** 2)):.2f}")
print("first 5 predictions:", np.round(pred[:5], 1), "true:", yte[:5])
print(get_api_usage())
