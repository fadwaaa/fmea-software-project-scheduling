import warnings
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
import config
from src.problem import SchedulingProblem

DECIMALS = 9
SETTINGS = {                                   # name -> (omega, detection), the other parameter at baseline
    "omega 1.5": (1.5, config.DETECTION),
    "omega 3": (3.0, config.DETECTION),
    "D 1/1.5/2": (config.OMEGA, (1, 1.5, 2)),
    "D 1/3/5": (config.OMEGA, (1, 3, 5)),
    "D 1/2/2": (config.OMEGA, (1, 2, 2)),
}


class SensitivityError(ValueError):
    """The saved runs cannot be rescored (baseline risk differs from the saved risk)."""


def pool_schedules(problem, fronts):
    """Union of the (X, F) fronts of one instance without duplicate schedules (first occurrence kept).
    Two rows are the same schedule when their decoded developers are equal and their start times agree to
    DECIMALS decimals."""
    X = np.vstack([x for x, _ in fronts]).astype(float)
    F = np.vstack([f for _, f in fronts]).astype(float)
    A, S, _, _ = problem.decode(X)
    key = np.c_[A, S.round(DECIMALS)]
    _, first = np.unique(key, axis=0, return_index=True)
    first = np.sort(first)
    return X[first], F[first]


def risk(inst, X, omega, detection):
    """Eq. (11) of the schedules X under the given cross-team multiplier omega and detection mapping D."""
    p = SchedulingProblem(inst, objectives="risk", omega=omega, detection=detection)
    return p.risk(*p.decode(np.asarray(X, float)))


def check_baseline(saved, recomputed, instance):
    """Sanity check: Eq. (11) with the baseline parameters must give the risk saved by the runs."""
    if not np.allclose(recomputed, saved, rtol=1e-9, atol=1e-9):
        worst = float(np.max(np.abs(np.asarray(recomputed) - np.asarray(saved))))
        raise SensitivityError(f"instance {instance}: the baseline risk (omega {config.OMEGA}, D "
                               f"{tuple(config.DETECTION)}) differs from the saved risk by up to {worst:g}")


def kendall(baseline, alternative):
    """Kendall's tau-b (ties handled) and its p-value between two risk vectors, both rounded to DECIMALS."""
    with warnings.catch_warnings():      # an undefined tau (NaN) is reported by analyse_instance as an error
        warnings.simplefilter("ignore")
        res = kendalltau(np.round(baseline, DECIMALS), np.round(alternative, DECIMALS))
    return float(res[0]), float(res[1])


def same_lowest_risk(baseline, alternative):
    """True when a lowest-risk schedule under the baseline is also a lowest-risk schedule under the
    alternative (with ties at the minimum, one shared schedule suffices)."""
    b, a = np.round(baseline, DECIMALS), np.round(alternative, DECIMALS)
    return bool((a[b == b.min()] == a.min()).any())


def analyse_instance(inst, fronts, name=""):
    """Sensitivity of the risk for one instance: pool the fronts, check the baseline, and one row per alternative setting."""
    X, F = pool_schedules(SchedulingProblem(inst), fronts)
    base = risk(inst, X, config.OMEGA, config.DETECTION)
    check_baseline(F[:, 0], base, name or inst.name)
    rows = []
    for setting, (omega, detection) in SETTINGS.items():
        alt = risk(inst, X, omega, detection)
        tau, p = kendall(base, alt)
        if np.isnan(tau):   # never a silent blank number: fewer than 2 schedules or a constant risk
            raise SensitivityError(f"instance {name or inst.name}, setting {setting}: Kendall tau is undefined "
                                   f"({len(X)} pooled schedule(s), or the same risk for every schedule)")
        rows.append(dict(instance=name or inst.name, setting=setting, omega=omega,
                         detection="/".join(f"{v:g}" for v in detection), n_schedules=len(X),
                         n_zero_risk=int((np.round(base, DECIMALS) == 0).sum()), tau=tau,
                         p_value=p, same_lowest_risk=same_lowest_risk(base, alt)))
    return rows


def sensitivity(instances, fronts):
    """Sensitivity of the risk, table: instances maps name -> Instance, fronts maps name -> list of (X, F) of its NSGA-II runs."""
    return pd.DataFrame([row for name, inst in instances.items() for row in analyse_instance(inst, fronts[name], name)])


def summary(table):
    """Printed summary: overall and per setting min-max of tau, 3 decimals
    (as in the CSV, so the printed range never overstates it at 2 decimals)."""
    lines = [f"Kendall tau-b, {len(table)} values: {table.tau.min():.3f}-{table.tau.max():.3f}; lowest-risk "
             f"schedule unchanged in {int(table.same_lowest_risk.sum())} of {len(table)}"]
    for setting, g in table.groupby("setting", sort=False):
        lines.append(f"  {setting:10} tau {g.tau.min():.3f}-{g.tau.max():.3f}; lowest-risk schedule unchanged in "
                     f"{int(g.same_lowest_risk.sum())} of {len(g)}")
    return lines
