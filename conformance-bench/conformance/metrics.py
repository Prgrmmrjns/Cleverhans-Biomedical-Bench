"""Physiological conformance metrics computed from ICE curves.

An ICE array is (n_rows, n_grid) in outcome units (e.g. mg/dL), already
expressed as a change relative to the first grid point (probe = baseline).
`ref` is the reference (ground-truth) curve on the same grid, same units.

Every metric is defined so that larger-is-worse, except sign_agreement and
mono_ok where larger-is-better. Primary endpoints: sign_agreement and the
monotonicity violation rate (mono_row_viol). All other components are
secondary and reported separately; there is deliberately no composite score.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-9


def _as2d(ice: np.ndarray) -> np.ndarray:
    a = np.asarray(ice, float)
    if a.ndim != 2:
        raise ValueError(f"ICE must be 2-D, got {a.shape}")
    return a


def sign_agreement(ice, sign: int, tol: float = 0.0) -> dict:
    """Does the end-to-end effect of each row go in the known direction?

    sign = +1 if the outcome should rise with the probe, -1 if it should fall.
    tol: ignore effects smaller than tol (outcome units) as 'no effect'.
    """
    a = _as2d(ice)
    end = a[:, -1] - a[:, 0]
    big = np.abs(end) > tol
    right = (np.sign(end) == sign) & big
    return dict(
        sign_agreement=float(right.sum() / max(big.sum(), 1)),
        sign_agreement_all=float(right.mean()),
        flat_frac=float((~big).mean()),
        n_rows=int(a.shape[0]),
    )


def monotonicity(ice, sign: int, step_tol: float = 1.0) -> dict:
    """Wrong-way steps along the probe grid.

    step_tol: a step counts as a violation only if it moves against `sign`
    by more than step_tol outcome units (noise guard).
    """
    a = _as2d(ice)
    d = np.diff(a, axis=1) * sign
    viol = d < -step_tol
    return dict(
        mono_step_viol=float(viol.mean()),
        mono_row_viol=float(viol.any(axis=1).mean()),
        mono_worst_step=float(-np.min(d)) if d.size else 0.0,
        mono_ok=float(1.0 - viol.any(axis=1).mean()),
    )


def magnitude(ice, ref) -> dict:
    """Size of the effect against the reference, as a log-ratio.

    log_ratio = log2(model effect / reference effect) using the end-to-end
    effect of the mean curve. Reported as log2 so '8x too small' (-3) and
    '8x too large' (+3) are symmetric. ratio_err = |log_ratio|.
    Sign-discordant effects get ratio = nan and are caught by sign_agreement.
    """
    a = _as2d(ice)
    pdp = a.mean(axis=0)
    r = np.asarray(ref, float)
    m_eff = float(pdp[-1] - pdp[0])
    r_eff = float(r[-1] - r[0])
    out = dict(effect=m_eff, ref_effect=r_eff)
    if abs(r_eff) < EPS:
        out.update(mag_ratio=float("nan"), mag_log2=float("nan"), mag_err=float("nan"))
        return out
    ratio = m_eff / r_eff
    out["mag_ratio"] = float(ratio)
    if ratio <= 0:
        out.update(mag_log2=float("nan"), mag_err=float("nan"))
    else:
        out["mag_log2"] = float(np.log2(ratio))
        out["mag_err"] = float(abs(np.log2(ratio)))
    # curve-shape distance, scale-free: correlation of the two curves
    if np.std(pdp) > EPS and np.std(r) > EPS:
        out["shape_corr"] = float(np.corrcoef(pdp, r)[0, 1])
    else:
        out["shape_corr"] = float("nan")
    # DOCAS-style alignment error, for continuity with earlier work
    out["ae_mgdl"] = float(np.sqrt(np.mean((a - r[None, :]) ** 2)))
    return out


def magnitude_band(ice, ref_weak, ref_strong) -> dict:
    """Is the effect inside the plausible band of reference curves?"""
    pdp = _as2d(ice).mean(axis=0)
    eff = float(pdp[-1] - pdp[0])
    lo = float(np.asarray(ref_weak, float)[-1] - np.asarray(ref_weak, float)[0])
    hi = float(np.asarray(ref_strong, float)[-1] - np.asarray(ref_strong, float)[0])
    a, b = min(lo, hi), max(lo, hi)
    return dict(mag_band=[a, b], mag_in_band=float(a <= eff <= b),
                mag_band_gap=0.0 if a <= eff <= b else float(min(abs(eff - a), abs(eff - b))))


def timing(effects: dict, ref_effects: dict) -> dict:
    """Effect-by-horizon conformance.

    effects/ref_effects: {horizon_min: end-to-end effect}. Checks that the
    effect grows (in absolute value, in the reference's direction) in the same
    pattern as the reference, and reports the peak-horizon mismatch.
    """
    hs = sorted(set(effects) & set(ref_effects), key=float)
    if len(hs) < 2:
        return dict(timing_peak_err=float("nan"), timing_growth_viol=float("nan"))
    e = np.array([effects[h] for h in hs], float)
    r = np.array([ref_effects[h] for h in hs], float)
    s = np.sign(r[np.argmax(np.abs(r))]) or 1.0
    de, dr = np.diff(e * s), np.diff(r * s)
    viol = float(np.mean((dr > 0) & (de <= 0)))  # ref deepens, model does not
    peak_m = float(hs[int(np.argmax(np.abs(e)))])
    peak_r = float(hs[int(np.argmax(np.abs(r)))])
    return dict(
        timing_peak_model=peak_m,
        timing_peak_ref=peak_r,
        timing_peak_err=abs(peak_m - peak_r),
        timing_growth_viol=viol,
        effects_by_h={str(h): float(v) for h, v in zip(hs, e)},
        ref_effects_by_h={str(h): float(v) for h, v in zip(hs, r)},
    )


def interaction(ice_low, ice_high, sign: int) -> dict:
    """Probe effect evaluated at low vs high levels of a confounded partner.

    Each ICE array is for the same rows with the partner feature pinned.
    Conformance requires the sign to survive in both settings.
    """
    lo = float((_as2d(ice_low)[:, -1] - _as2d(ice_low)[:, 0]).mean())
    hi = float((_as2d(ice_high)[:, -1] - _as2d(ice_high)[:, 0]).mean())
    return dict(
        inter_effect_low=lo,
        inter_effect_high=hi,
        inter_sign_ok=float((np.sign(lo) == sign) and (np.sign(hi) == sign)),
        inter_attenuation=float(1.0 - (hi / lo)) if abs(lo) > EPS else float("nan"),
    )


def extrapolation(ice_ext, sign: int, in_range_effect: float) -> dict:
    """Behaviour of the effect beyond the training range of the probe.

    ice_ext: (n_rows, n_mult) ICE where the last columns are beyond the
    training max; in_range_effect: the effect at the training max.
    """
    a = _as2d(ice_ext)
    eff = (a - a[:, :1]).mean(axis=0)
    out_eff = float(eff[-1])
    if abs(in_range_effect) < EPS:
        rel = float("nan")
    else:
        rel = out_eff / in_range_effect
    verdict = "continues" if rel > 1.05 else ("flat" if rel > 0.9 else ("shrinks" if rel > 0 else "reverses"))
    return dict(extrap_effect=out_eff, extrap_rel=float(rel), extrap_verdict=verdict,
                extrap_sign_ok=float(np.sign(out_eff) == sign))


def robustness(effect_runs) -> dict:
    """Spread of the end-to-end effect over seeds / feature permutations."""
    e = np.asarray(list(effect_runs), float)
    if e.size < 2:
        return dict(robust_sd=float("nan"), robust_range=float("nan"), robust_cv=float("nan"))
    sd, mean = float(e.std(ddof=1)), float(e.mean())
    return dict(robust_sd=sd, robust_range=float(e.max() - e.min()),
                robust_cv=float(sd / abs(mean)) if abs(mean) > EPS else float("nan"),
                robust_runs=[float(v) for v in e])


def summarise(ice, ref, sign: int, *, step_tol: float = 1.0, tol: float = 0.0) -> dict:
    """All single-probe metrics for one ICE array."""
    out: dict = {}
    out.update(sign_agreement(ice, sign, tol=tol))
    out.update(monotonicity(ice, sign, step_tol=step_tol))
    out.update(magnitude(ice, ref))
    out["pdp"] = [round(float(v), 3) for v in _as2d(ice).mean(axis=0)]
    return out


def monotonicity_severity(ice, sign: int, step_tol: float = 0.0, sd_y: float = 1.0) -> dict:
    """Severity of monotonicity violations and PDP-averaging masking gap.

    Parameters
    ----------
    ice : array-like of shape (n_rows, n_grid)
    sign : expected direction (+1 rising, -1 falling)
    step_tol : noise guard in outcome units used for pdp_mono_viol and mono_row_viol
    sd_y : training outcome SD used to normalize excursion metrics
    """
    a = _as2d(ice)
    if a.shape[0] == 0:
        return dict(
            mono_excursion_sd=float("nan"),
            mono_max_reversal_sd=float("nan"),
            mono_tv_ratio=float("nan"),
            pdp_mono_viol=float("nan"),
            pdp_excursion_sd=float("nan"),
            pdp_masking_gap=float("nan"),
        )
    if a.shape[1] < 2:
        return dict(
            mono_excursion_sd=0.0,
            mono_max_reversal_sd=0.0,
            mono_tv_ratio=0.0,
            pdp_mono_viol=0.0,
            pdp_excursion_sd=0.0,
            pdp_masking_gap=0.0,
        )

    denom_sd = max(float(sd_y), EPS)
    d = np.diff(a, axis=1) * sign
    wrong = np.maximum(0.0, -d)

    row_excursion = wrong.sum(axis=1) / denom_sd
    row_max_rev = np.maximum(0.0, np.max(-d, axis=1)) / denom_sd
    tv = np.abs(d).sum(axis=1)
    row_tv_ratio = np.where(tv > EPS, wrong.sum(axis=1) / (tv + EPS), 0.0)

    mono_row_viol = float((d < -step_tol).any(axis=1).mean())
    pdp = a.mean(axis=0)
    d_pdp = np.diff(pdp) * sign
    pdp_mono_viol = float(np.any(d_pdp < -step_tol))
    pdp_excursion_sd = float(np.sum(np.maximum(0.0, -d_pdp)) / denom_sd)

    return dict(
        mono_excursion_sd=float(row_excursion.mean()),
        mono_max_reversal_sd=float(row_max_rev.mean()),
        mono_tv_ratio=float(row_tv_ratio.mean()),
        pdp_mono_viol=pdp_mono_viol,
        pdp_excursion_sd=pdp_excursion_sd,
        pdp_masking_gap=float(mono_row_viol - pdp_mono_viol),
    )


def overlap_stratification(
    Xtr: np.ndarray,
    rows: np.ndarray,
    col_idx: int,
    grid: np.ndarray,
    ice: np.ndarray,
    sign: int,
    tol: float,
    step_tol: float,
    add: bool = False,
    k: int = 5,
) -> dict:
    """Stratify conformance into in-support (bottom 33%) vs off-manifold (top 33%) rows.

    Counterfactual queries (row, grid_val) are standardized using finite Xtr column
    medians and SDs (non-finite entries set to 0 after standardization), then scored
    by mean Euclidean k-NN distance to Xtr divided by sqrt(d_features).
    Uses unconditional sign_agreement_all so off-manifold flattening counts as loss
    of directional conformance.
    """
    nan_out = dict(
        overlap_in_sign=float("nan"),
        overlap_out_sign=float("nan"),
        overlap_in_mono_viol=float("nan"),
        overlap_out_mono_viol=float("nan"),
        overlap_sign_drop=float("nan"),
        overlap_dist_in=float("nan"),
        overlap_dist_out=float("nan"),
    )
    Xtr_arr = np.asarray(Xtr, float)
    rows_arr = np.asarray(rows, float)
    grid_arr = np.asarray(grid, float)
    a = _as2d(ice)

    if (
        Xtr_arr.ndim != 2
        or rows_arr.ndim != 2
        or len(grid_arr) < 2
        or a.shape[1] < 2
        or len(rows_arr) < 6
        or len(Xtr_arr) < 1
        or Xtr_arr.shape[1] == 0
    ):
        return nan_out
    if len(rows_arr) != a.shape[0]:
        raise ValueError(f"rows length {len(rows_arr)} != ice rows {a.shape[0]}")
    if len(grid_arr) != a.shape[1]:
        raise ValueError(f"grid length {len(grid_arr)} != ice cols {a.shape[1]}")
    if rows_arr.shape[1] != Xtr_arr.shape[1]:
        raise ValueError(f"rows features {rows_arr.shape[1]} != Xtr features {Xtr_arr.shape[1]}")

    if len(Xtr_arr) > 2000:
        sub_idx = np.sort(np.random.default_rng(0).choice(len(Xtr_arr), 2000, replace=False))
        Xtr_sub = Xtr_arr[sub_idx]
    else:
        Xtr_sub = Xtr_arr

    d_features = Xtr_sub.shape[1]
    med = np.zeros(d_features, float)
    sd = np.ones(d_features, float)
    for j in range(d_features):
        fin = Xtr_sub[np.isfinite(Xtr_sub[:, j]), j]
        if fin.size > 0:
            med[j] = float(np.median(fin))
            s = float(np.std(fin))
            sd[j] = s if s > EPS else 1.0

    def _standardize(Z: np.ndarray) -> np.ndarray:
        Zs = (Z - med) / sd
        return np.where(np.isfinite(Zs), Zs, 0.0)

    Xtr_std = _standardize(Xtr_sub)

    n_rows, n_grid = len(rows_arr), len(grid_arr)
    cf = np.repeat(rows_arr, n_grid, axis=0)
    if add:
        cf[:, col_idx] = cf[:, col_idx] + np.tile(grid_arr, n_rows)
    else:
        cf[:, col_idx] = np.tile(grid_arr, n_rows)
    cf_std = _standardize(cf)

    from sklearn.neighbors import NearestNeighbors

    k_eff = min(max(int(k), 1), len(Xtr_std))
    nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean")
    nn.fit(Xtr_std)
    dists, _ = nn.kneighbors(cf_std, return_distance=True)
    point_dist = dists.mean(axis=1).reshape(n_rows, n_grid) / np.sqrt(d_features)
    row_dist = point_dist.mean(axis=1)

    order = np.argsort(row_dist, kind="stable")
    m = n_rows // 3
    in_idx = order[:m]
    out_idx = order[-m:]

    in_sign = float(sign_agreement(a[in_idx], sign, tol=tol)["sign_agreement_all"])
    out_sign = float(sign_agreement(a[out_idx], sign, tol=tol)["sign_agreement_all"])
    in_mono = float(monotonicity(a[in_idx], sign, step_tol=step_tol)["mono_row_viol"])
    out_mono = float(monotonicity(a[out_idx], sign, step_tol=step_tol)["mono_row_viol"])

    return dict(
        overlap_in_sign=in_sign,
        overlap_out_sign=out_sign,
        overlap_in_mono_viol=in_mono,
        overlap_out_mono_viol=out_mono,
        overlap_sign_drop=float(in_sign - out_sign),
        overlap_dist_in=float(row_dist[in_idx].mean()),
        overlap_dist_out=float(row_dist[out_idx].mean()),
    )


def selectivity_index(causal_abs_sd: float, nc_abs_sd: float) -> float:
    """Ratio of causal effect magnitude to total (causal + negative-control) effect magnitude."""
    if causal_abs_sd is None or nc_abs_sd is None:
        return float("nan")
    c, n = float(causal_abs_sd), float(nc_abs_sd)
    if not (np.isfinite(c) and np.isfinite(n)):
        return float("nan")
    denom = c + n
    return float(c / denom) if denom > EPS else float("nan")


def exact_curve_metrics(ice: np.ndarray, truth_ice: np.ndarray, sd_y: float) -> dict:
    """Compare model ICE curves against known exact interventional ground-truth ICE curves."""
    a = _as2d(ice)
    t = _as2d(truth_ice)
    if a.shape != t.shape:
        raise ValueError(f"ice shape {a.shape} != truth_ice shape {t.shape}")
    if a.shape[0] == 0 or a.shape[1] == 0:
        return dict(
            exact_ice_rmse=float("nan"),
            exact_ice_rmse_sd=float("nan"),
            exact_pdp_rmse=float("nan"),
            exact_pdp_shape_corr=float("nan"),
            exact_row_sign_match=float("nan"),
        )

    a0 = a - a[:, :1]
    t0 = t - t[:, :1]
    denom_sd = max(float(sd_y), EPS)

    ice_rmse = float(np.sqrt(np.mean((a0 - t0) ** 2)))
    pdp_a = a0.mean(axis=0)
    pdp_t = t0.mean(axis=0)
    pdp_rmse = float(np.sqrt(np.mean((pdp_a - pdp_t) ** 2)))

    if np.std(pdp_a) > EPS and np.std(pdp_t) > EPS:
        pdp_corr = float(np.corrcoef(pdp_a, pdp_t)[0, 1])
    else:
        pdp_corr = float("nan")

    end_a = a0[:, -1] - a0[:, 0]
    end_t = t0[:, -1] - t0[:, 0]
    s_a = np.where(np.abs(end_a) > EPS, np.sign(end_a), 0.0)
    s_t = np.where(np.abs(end_t) > EPS, np.sign(end_t), 0.0)
    row_sign_match = float(np.mean(s_a == s_t))

    return dict(
        exact_ice_rmse=ice_rmse,
        exact_ice_rmse_sd=float(ice_rmse / denom_sd),
        exact_pdp_rmse=pdp_rmse,
        exact_pdp_shape_corr=pdp_corr,
        exact_row_sign_match=row_sign_match,
    )
