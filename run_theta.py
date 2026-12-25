import argparse
import sys
from pathlib import Path
import pandas as pd
import config
import numpy as np
from compute_metrics import MissingRuns, _check_labels
from run_ablation import load_schedules, _check_own_objectives
from run_sensitivity import MissingRuns as MissingSensitivityRuns, load_fronts
from src.ablation import MODELS, RUNS, analyse as analyse_ablation, run_schedules
from src.instance import load_instance
from src.metrics import MetricsError, run_front
from src.problem import SchedulingProblem
from src.runner import run_name
from src.sensitivity import pool_schedules
from src.theta import (THETAS, THETA_RUN, ThetaError, ablation_at, instance_check, feasible_at, ranking,
                       ranking_if_defined)

OUT = "theta"


def load_theta_runs(results, instances, theta=THETA_RUN):
    """The NSGA-II runs of the three models at theta (results/theta/runs): ablation schedules as in
    run_ablation.load_schedules (rescored with the proposed objectives at theta), the proposed model's fronts for the
    ranking, and per instance the number of runs and of runs whose final population is entirely feasible."""
    folder = Path(results) / OUT / "runs"
    problems = {(k, o): SchedulingProblem(inst, o, theta=theta) for k, inst in instances.items()
                for o in ("risk", "none", "count")}
    jobs = {(k, s, m): dict(instance=config.DATA / "main" / f"{k}.xlsx", algorithm="NSGA2", seed=s,
                            objectives=RUNS[m][1], theta=theta)
            for k in instances for m in MODELS for s in config.SEEDS}
    missing = [run_name(j) for j in jobs.values() if not (folder / f"{run_name(j)}.npz").exists()]
    if missing:
        raise MissingRuns(f"{len(missing)} of {len(jobs)} runs at theta {theta:g} missing in {folder}: "
                          + ", ".join(missing))
    schedules, fronts = {}, {k: [] for k in instances}
    runs = {k: dict(n_runs=0, n_runs_all_feasible=0) for k in instances}
    for (k, seed, m), job in jobs.items():
        file = folder / f"{run_name(job)}.npz"
        with np.load(file) as d:
            _check_labels(d, job, file)
            X, F, G = d["X"], d["F"], d["G"]
        s = run_schedules(problems[k, "risk"], X, F, G)
        _check_own_objectives(problems[k, job["objectives"]], s, F, file)
        schedules[k, seed, m] = dict(file=file.name, **s)
        if m == "proposed":
            fronts[k].append(run_front(X, F, G))
        runs[k]["n_runs"] += 1
        runs[k]["n_runs_all_feasible"] += int((np.asarray(G) <= 0).all())
    return schedules, fronts, runs


def analyse(results, thetas):
    """Tables of the overlap-threshold sensitivity: instances, feasibility, ranking, ablation (one row per theta and
    instance, or per theta, instance and model for the ablation). At THETA_RUN the instances, the ranking and the
    ablation use the new runs (results/theta/runs); at the other thresholds the saved schedules. The share of the
    saved schedules feasible at theta and their ranking are reported at every threshold.
    Raises ThetaError if an instance is not verified feasible at a threshold."""
    instances = {k: load_instance(config.DATA / "main" / f"{k}.xlsx") for k in config.MAIN_INSTANCES}
    fronts = load_fronts(results)
    pooled = {k: pool_schedules(SchedulingProblem(inst), fronts[k])[0] for k, inst in instances.items()}
    problems = {(k, o): SchedulingProblem(inst, o) for k, inst in instances.items() for o in ("risk", "none", "count")}
    schedules = load_schedules(results, problems)
    checks, feas, ranks, abl = [], [], [], []
    for theta in thetas:
        with_runs = theta == THETA_RUN       # the saved schedules overlap by exactly 1.0: new runs above it
        if with_runs:
            run_sched, run_fronts, runs = load_theta_runs(results, instances, theta)
        for k, inst in instances.items():
            source = (pool_schedules(SchedulingProblem(inst, theta=theta), run_fronts[k])[0] if with_runs
                      else pooled[k])
            cycles, n_ok = instance_check(inst, source, theta)
            checks.append(dict(theta=theta, instance=k, source="runs" if with_runs else "saved", cycle_check=cycles,
                               n_feasible_schedules=n_ok, verified=cycles and n_ok > 0))
            if not checks[-1]["verified"]:
                raise ThetaError(f"{k} is not verified feasible at theta {theta:g} (cycle check "
                                 f"{'passed' if cycles else 'failed'}, {n_ok} schedule(s) feasible)")
            n, n_saved = len(pooled[k]), int(feasible_at(inst, pooled[k], theta).sum())
            feas.append(dict(theta=theta, instance=k, n_saved_schedules=n, n_saved_feasible=n_saved,
                             share_saved_feasible=n_saved / n,
                             **(runs[k] if with_runs else dict(n_runs=0, n_runs_all_feasible=0))))
            ranks.append(dict(theta=theta, instance=k, source=checks[-1]["source"], **ranking(inst, source, theta)))
            if with_runs:       # also the saved schedules that remain feasible at theta
                ranks.append(dict(theta=theta, instance=k, source="saved", **ranking_if_defined(inst, pooled[k], theta)))
        if with_runs:
            _, table, _ = analyse_ablation(run_sched, config.MAIN_INSTANCES, config.SEEDS)
        else:
            _, table = ablation_at(schedules, theta)
        abl.append(table.assign(theta=theta)[["theta", *table.columns]])
    return dict(instances=pd.DataFrame(checks), feasibility=pd.DataFrame(feas), ranking=pd.DataFrame(ranks),
                ablation=pd.concat(abl, ignore_index=True))


def main(results, thetas=THETAS):
    results = Path(results)
    try:
        tables = analyse(results, thetas)
    except (MissingRuns, MissingSensitivityRuns, MetricsError, ThetaError) as err:
        print(f"ERROR {err}; nothing written", file=sys.stderr)
        return 1
    out = results / OUT
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    f, r = tables["feasibility"], tables["ranking"]
    for theta in thetas:
        fs, rs = f[f.theta == theta], r[(r.theta == theta) & r.tau.notna()]
        print(f"theta {theta:g}: saved schedules feasible {fs.share_saved_feasible.min():.1%}-"
              f"{fs.share_saved_feasible.max():.1%}; runs entirely feasible {int(fs.n_runs_all_feasible.sum())} of "
              f"{int(fs.n_runs.sum())}; "
              f"tau {rs.tau.min():.3f}-{rs.tau.max():.3f}; lowest-risk schedule unchanged in "
              f"{int(rs.same_lowest_risk.astype(bool).sum())} of {len(rs)} rankings")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Sensitivity to the overlap threshold theta: feasibility, risk ranking "
                                             "and ablation comparison, on the saved schedules and, at 1.25, on the "
                                             "runs of results/theta/runs.")
    ap.add_argument("--results", default=str(config.RESULTS))
    ap.add_argument("--thetas", type=float, nargs="+", default=list(THETAS))
    a = ap.parse_args()
    sys.exit(main(a.results, tuple(a.thetas)))
