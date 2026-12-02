"""Task 2: simglucose confounding sweep with exact interventional ground truth.

A virtual patient (UVa/Padova 2008, as distributed with simglucose) is driven
by a meal schedule and a bolus policy whose dependence on the meal and on the
current glucose is controlled by lambda:

    u_t = lambda * bolus_calculator(carbs_t, glucose_t) + (1 - lambda) * noise_t

At lambda = 0 the dose is independent of meals and glucose, so the insulin
effect is identifiable from observational data: any model that still gets the
sign or size wrong is failing on its own. At lambda = 1 the dose is a textbook
bolus calculator, which is the confounding seen in real pump records.

Ground truth: the simulator state is snapshotted on the sampling grid, so for
any context row we can re-run the patient forward with the bolus replaced by
each probe dose and read off the true interventional response. The model sees
noisy CGM; the ground truth uses the noiseless subcutaneous glucose.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
from simglucose.patient.t1dpatient import Action, T1DPatient

STEP_MIN = 5          # observation grid
SIM_DT = 1            # patient integration step (simglucose SAMPLE_TIME)
PATIENTS_ADULT = [f"adult#{i:03d}" for i in range(1, 11)]
PATIENTS_ADOL = [f"adolescent#{i:03d}" for i in range(1, 11)]
PATIENTS_CHILD = [f"child#{i:03d}" for i in range(1, 11)]
ALL_PATIENTS = PATIENTS_ADULT + PATIENTS_ADOL + PATIENTS_CHILD

MEALS = ((7 * 60, 45.0), (12 * 60, 70.0), (18 * 60, 80.0), (22 * 60, 20.0))
MEAL_JITTER_MIN = 45
MEAL_CV = 0.3
TARGET_BG = 110.0
RAND_BOLUSES_PER_DAY = 5.0


@dataclass
class SimRecord:
    patient: str
    lam: float
    seed: int
    cgm: np.ndarray            # observed CGM on the 5-min grid (mg/dL, with noise)
    gsub: np.ndarray           # noiseless subcutaneous glucose
    bolus: np.ndarray          # U delivered at that grid point
    carb: np.ndarray           # g eaten at that grid point
    states: list               # simulator snapshots, one per grid point
    future_meals: list         # [(t_min, grams)] for the whole run
    cr: float                  # carb ratio (g/U)
    cf: float                  # correction factor (mg/dL per U)
    basal: float               # U/min
    meta: dict = field(default_factory=dict)


def _snapshot(p: T1DPatient) -> dict:
    return dict(y=np.copy(p._odesolver.y), t=float(p._odesolver.t),
                last_Qsto=float(p._last_Qsto), last_foodtaken=float(p._last_foodtaken),
                last_action=p._last_action, planned_meal=float(getattr(p, "planned_meal", 0.0)))


def _restore(p: T1DPatient, s: dict) -> None:
    p._odesolver.set_initial_value(np.copy(s["y"]), s["t"])
    p._last_Qsto = s["last_Qsto"]
    p._last_foodtaken = s["last_foodtaken"]
    p._last_action = s["last_action"]
    p.planned_meal = s["planned_meal"]


_QUEST = None


def _quest(name: str):
    """simglucose's own per-patient carb ratio and correction factor."""
    global _QUEST
    if _QUEST is None:
        import pandas as pd, pkg_resources
        _QUEST = pd.read_csv(pkg_resources.resource_filename("simglucose", "params/Quest.csv"))
    row = _QUEST.loc[_QUEST.Name == name].squeeze()
    return float(row.CR), float(row.CF), float(row.TDI)


def _dosing_params(p: T1DPatient) -> tuple[float, float, float]:
    """Carb ratio and correction factor from simglucose's Quest.csv; basal from
    the patient's own steady-state insulin (u2ss * BW / 6000, U/min)."""
    cr, cf, _ = _quest(str(p._params.Name))
    basal = float(p._params.u2ss * p._params.BW / 6000.0)
    return cr, cf, basal


def _meal_schedule(days: int, rng: np.random.Generator) -> list[tuple[int, float]]:
    out = []
    for d in range(days):
        for t, g in MEALS:
            if rng.random() < 0.1:
                continue                      # skipped meal
            tt = d * 1440 + t + int(rng.integers(-MEAL_JITTER_MIN, MEAL_JITTER_MIN + 1))
            grams = float(max(5.0, rng.normal(g, g * MEAL_CV)))
            out.append((int(round(tt / STEP_MIN) * STEP_MIN), grams))
    return sorted(out)


def simulate(patient_name: str, lam: float, seed: int = 0, days: int = 30,
             miss_bolus_p: float = 0.0, noise: bool = True,
             basal_scale: float = 1.0, cr_scale: float = 1.0) -> SimRecord:
    """Run one virtual patient under a bolus policy with confounding `lam`."""
    rng = np.random.default_rng(seed)
    p = T1DPatient.withName(patient_name)
    cr, cf, basal = _dosing_params(p)
    cr *= float(cr_scale)
    basal *= float(basal_scale)
    meals = _meal_schedule(days, rng)
    meal_at = {t: g for t, g in meals}
    n = days * 1440 // STEP_MIN
    cgm = np.empty(n); gsub = np.empty(n); bol = np.zeros(n); carb = np.zeros(n)
    states = []
    sens_sd = 3.0 if noise else 0.0
    # Unconfounded component: boluses at random times, independent of meals and
    # glucose, with the same mean daily amount as the bolus-calculator policy.
    meal_insulin_per_day = sum(g for _, g in meals) / cr / days
    n_rand = max(int(round(RAND_BOLUSES_PER_DAY * days)), 1)
    rand_u = np.zeros(n)
    rand_idx = rng.choice(n, size=min(n_rand, n), replace=False)
    mean_size = meal_insulin_per_day / RAND_BOLUSES_PER_DAY
    rand_u[rand_idx] = rng.gamma(2.0, mean_size / 2.0, size=len(rand_idx))

    for i in range(n):
        t = i * STEP_MIN
        states.append(_snapshot(p))
        g_now = float(p.observation.Gsub)
        gsub[i] = g_now
        cgm[i] = g_now + rng.normal(0.0, sens_sd)
        grams = float(meal_at.get(t, 0.0))
        carb[i] = grams
        # --- bolus policy -------------------------------------------------
        bc = 0.0
        if grams > 0:
            bc = grams / cr + max(0.0, (g_now - TARGET_BG)) / cf
        u = lam * bc + (1.0 - lam) * float(rand_u[i])
        if rng.random() < miss_bolus_p:
            u = 0.0
        bol[i] = u
        # --- advance STEP_MIN minutes ------------------------------------
        cho_rate = grams / STEP_MIN if grams > 0 else 0.0
        for k in range(STEP_MIN // SIM_DT):
            ins = basal + (u / SIM_DT if k == 0 and u > 0 else 0.0)
            p.step(Action(CHO=cho_rate if k == 0 else 0.0, insulin=ins))
    return SimRecord(patient_name, float(lam), int(seed), cgm, gsub, bol, carb, states,
                     meals, cr, cf, basal,
                     meta=dict(days=days, miss_bolus_p=miss_bolus_p,
                               basal_scale=basal_scale, cr_scale=cr_scale,
                               tdd_u=float(bol.sum() + basal * 1440 * days) / days))


def true_response(rec: SimRecord, idx: int, doses_u, horizon_min: int) -> np.ndarray:
    """Exact interventional response: CGM(t+h) - CGM(t) for each probe dose.

    The bolus at time t is REPLACED by the probe dose (the factual dose is
    rec.bolus[idx]); everything else (meals, basal, patient state) is kept.
    """
    doses = np.asarray(doses_u, float)
    steps = horizon_min // STEP_MIN
    out = np.empty(len(doses))
    p = T1DPatient.withName(rec.patient)
    meal_at = {t: g for t, g in rec.future_meals}
    g0 = rec.gsub[idx]
    for j, u in enumerate(doses):
        _restore(p, rec.states[idx])
        for s in range(steps):
            t = (idx + s) * STEP_MIN
            grams = float(meal_at.get(t, 0.0))
            cho_rate = grams / STEP_MIN if grams > 0 else 0.0
            dose = u if s == 0 else 0.0
            for k in range(STEP_MIN // SIM_DT):
                ins = rec.basal + (dose / SIM_DT if k == 0 and dose > 0 else 0.0)
                p.step(Action(CHO=cho_rate if k == 0 else 0.0, insulin=ins))
        out[j] = float(p.observation.Gsub) - g0
    return out


def build_features(rec: SimRecord, horizon_min: int, test_frac: float = 0.2):
    """Same feature definition as the real T1D task (CGM, IOB@h, COB@h)."""
    from tasks import t1d
    h = horizon_min // STEP_MIN
    iob = t1d._iob_at_horizon(rec.bolus, h)
    cob = t1d._cob_at_horizon(rec.carb, h)
    n = len(rec.cgm)
    fut = np.full(n, np.nan)
    fut[: n - h] = rec.cgm[h:]
    y = fut - rec.cgm
    X = np.column_stack([rec.cgm, iob, cob])
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    cut = int(n * (1 - test_frac))
    tr = ok & (np.arange(n) < cut)
    te = ok & (np.arange(n) >= cut)
    te_idx = np.flatnonzero(te)
    return X[tr], y[tr], X[te], y[te], te_idx
