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
