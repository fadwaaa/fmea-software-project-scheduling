"""Sensitivity to the overlap threshold theta.

theta does not appear in the risk (Eq. 7-10); it decides which schedules are feasible (Eq. 6). The risk
ranking is compared among the schedules feasible under 1.0 and theta, and the ablation comparison is redone with the
schedules feasible at theta. The schedules are the saved ones; at THETA_RUN they come from new runs, and the saved
schedules feasible there are ranked as well."""
from functools import lru_cache
import numpy as np
import config
from src.ablation import analyse
from src.instance import load_instance
from src.problem import SchedulingProblem
from src.repair import InfeasibleInstanceError, ScheduleRepair
from src.sensitivity import DECIMALS, kendall, same_lowest_risk

THETAS = (0.75, 1.25)    # 25% below and above THETA_OVERLAP = 1.0; below 1.33, above which four instances are infeasible
THETA_RUN = 1.25         # the threshold with new runs (the saved schedules overlap by exactly 1.0, see run_theta.py)


class ThetaError(ValueError):
    """An instance cannot be verified feasible at a threshold, or a ranking cannot be compared."""


def feasible_at(inst, X, theta):
    """Mask of the schedules X that satisfy every constraint (all G <= 0) with the overlap threshold theta."""
    X = np.atleast_2d(np.asarray(X, float))
    if not len(X):
        return np.zeros(0, bool)
    G = SchedulingProblem(inst, theta=theta).evaluate(X, return_values_of=["G"])
    return (G <= 0).all(1)


def instance_check(inst, X, theta):
    """(cycle check passed, number of schedules in X feasible at theta). The cycle check is the repair's: every group
    of cyclic tasks can receive distinct skill-compatible developers with durations of at least theta. A feasible
    schedule proves the instance feasible at theta."""
    try:
        ScheduleRepair(SchedulingProblem(inst, theta=theta))
        cycles = True
    except InfeasibleInstanceError:
        cycles = False
    return cycles, int(feasible_at(inst, X, theta).sum())


def risk_at(inst, X, theta):
    p = SchedulingProblem(inst, theta=theta)
    return p.risk(*p.decode(np.atleast_2d(np.asarray(X, float))))


def ranking(inst, X, theta):
    """Risk ranking of the schedules X feasible under both THETA_OVERLAP and theta, under each threshold."""
    both = feasible_at(inst, X, config.THETA_OVERLAP) & feasible_at(inst, X, theta)
    Xb = np.atleast_2d(np.asarray(X, float))[both]
    if len(Xb) < 2:
        raise ThetaError(f"{inst.name}, theta {theta:g}: {len(Xb)} schedule(s) feasible under both thresholds, "
                         f"a ranking needs at least 2")
    base, alt = risk_at(inst, Xb, config.THETA_OVERLAP), risk_at(inst, Xb, theta)
    tau, _ = kendall(base, alt)
    if np.isnan(tau):
        raise ThetaError(f"{inst.name}, theta {theta:g}: Kendall tau is undefined (the same risk for every schedule)")
    return dict(n_compared=len(Xb), tau=tau, same_lowest_risk=same_lowest_risk(base, alt),
                max_risk_difference=float(np.max(np.abs(np.round(alt - base, DECIMALS)))))


def ranking_if_defined(inst, X, theta):
    """ranking(), or the number of schedules feasible under both thresholds with empty results when they have no
    ranking (fewer than 2 schedules, or the same risk for every schedule)."""
    try:
        return ranking(inst, X, theta)
    except ThetaError:
        n = int((feasible_at(inst, X, config.THETA_OVERLAP) & feasible_at(inst, X, theta)).sum())
        return dict(n_compared=n, tau=np.nan, same_lowest_risk=None, max_risk_difference=np.nan)


@lru_cache(maxsize=None)
def _instance(name):
    return load_instance(config.DATA / "main" / f"{name}.xlsx")


def ablation_at(schedules, theta, instances=config.MAIN_INSTANCES, seeds=config.SEEDS):
    """Ablation comparison (src.ablation.analyse) using only each run's schedules feasible at theta.
    schedules[(instance, seed, model)] = dict(file, rows, X, F) as loaded by run_ablation.load_schedules."""
    kept = {}
    for key, s in schedules.items():
        ok = feasible_at(_instance(key[0]), s["X"], theta) if len(s["X"]) else np.zeros(0, bool)
        kept[key] = dict(s, rows=np.asarray(s["rows"])[ok], X=s["X"][ok], F=s["F"][ok])
    comparisons, table, _ = analyse(kept, instances, seeds)
    return comparisons, table
