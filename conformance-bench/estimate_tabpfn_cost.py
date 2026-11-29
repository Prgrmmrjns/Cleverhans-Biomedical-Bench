"""Price a TabPFN API run before spending quota (uses tabpfn_client.estimate_cost,
which sends only dataset dimensions, no data, and consumes no tokens).

  python estimate_tabpfn_cost.py --train 250000 --test 111000 --cols 8 --runs 6

--test is the number of rows predicted per (task, horizon): held-out rows + ICE rows.
--runs is the number of (task, horizon) cells, each with its own fit.
Requests are chunked at --chunk rows, as conformance/batch.py does.
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, required=True)
    ap.add_argument("--test", type=int, required=True)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=18000)
    ap.add_argument("--model", default="v3.5")
    a = ap.parse_args()
    if not os.environ.get("TABPFN_TOKEN") and os.environ.get("TABPFN_API_KEY"):
        os.environ["TABPFN_TOKEN"] = os.environ["TABPFN_API_KEY"]
    from tabpfn_client import estimate_cost
    n_chunks = math.ceil(a.test / a.chunk)
    last = a.test - (n_chunks - 1) * a.chunk
    full = estimate_cost(np.zeros((a.train, a.cols)), np.zeros((a.chunk, a.cols)), model_version=a.model)
    tail = estimate_cost(np.zeros((a.train, a.cols)), np.zeros((last, a.cols)), model_version=a.model)
    print("per full chunk:", full)
    print("last chunk:    ", tail)
    tok = lambda r: next((getattr(r, k) for k in ("estimated_tokens", "tokens", "cost", "estimated_cost")
                          if hasattr(r, k)), None)
    if tok(full) is not None:
        per_run = (n_chunks - 1) * tok(full) + tok(tail)
        print(f"{n_chunks} predict calls per run, ~{per_run:,.0f} tokens per run, "
              f"~{per_run * a.runs:,.0f} tokens for {a.runs} runs")


if __name__ == "__main__":
    main()
