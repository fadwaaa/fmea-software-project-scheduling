import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import config
from compute_metrics import MissingRuns, _check_labels
from src.ablation import MODELS, RUNS, VARIANTS, analyse, run_schedules, figure3, median_comparison
from src.instance import load_instance
from src.metrics import MetricsError
from src.problem import SchedulingProblem
from src.runner import run_name

OUT = "ablation"
DEFAULT_GANTT_INSTANCE = "small_low"


def job(instance, model, seed):
    experiment, objectives = RUNS[model]
    return experiment, dict(instance=config.DATA / "main" / f"{instance}.xlsx", algorithm="NSGA2", seed=seed,
                            objectives=objectives)


def check_complete(results):
    """Every run of the three models must exist (nothing is skipped)."""
    missing = []
    for inst in config.MAIN_INSTANCES:
        for m in MODELS:
            for seed in config.SEEDS:
                experiment, j = job(inst, m, seed)
                if not (results / experiment / "runs" / f"{run_name(j)}.npz").exists():
                    missing.append(f"{experiment}/runs/{run_name(j)}")
    if missing:
        n = len(config.MAIN_INSTANCES) * len(MODELS) * len(config.SEEDS)
        raise MissingRuns(f"{len(missing)} of {n} runs missing in {results}: {', '.join(missing)}")


def load_schedules(results, problems):
    """schedules[(instance, seed, model)]: the run's front rescored with the proposed objectives."""
    check_complete(results)
    schedules = {}
    for inst in config.MAIN_INSTANCES:
        for m in MODELS:
            for seed in config.SEEDS:
                experiment, j = job(inst, m, seed)
                file = results / experiment / "runs" / f"{run_name(j)}.npz"
                d = np.load(file)
                _check_labels(d, j, file)
                s = run_schedules(problems[inst, "risk"], d["X"], d["F"], d["G"])
                _check_own_objectives(problems[inst, RUNS[m][1]], s, d["F"], file)
                schedules[inst, seed, m] = dict(file=file.name, **s)
    return schedules


def _check_own_objectives(problem, s, F_saved, file):
    """Every saved objective of the run's front (its own objectives: makespan, imbalance for 'none'; count,
    makespan, imbalance for 'count'; risk, makespan, imbalance for 'risk') must equal the value recomputed from X
    with SchedulingProblem(inst, <objectives>), and every front schedule must still be feasible (all G <= 0):
    otherwise the instance file is not the one that was run."""
    if not len(s["rows"]):
        return
    saved = np.asarray(F_saved, float)[s["rows"]]
    new, G = problem.evaluate(s["X"], return_values_of=["F", "G"])
    if (G > 0).any():
        raise MetricsError(f"{file.name}: {int((G > 0).any(1).sum())} front schedule(s) infeasible when recomputed "
                           "from X")
    if saved.shape != new.shape or not np.allclose(saved, new, rtol=1e-9, atol=1e-9):
        raise MetricsError(f"{file.name}: saved objectives differ from those recomputed from X "
                           "(different instance data?)")


def gantt_choice(comparisons, gantt):
    """(instance, seed, comparison) requested with --gantt (None without it); raises MetricsError if it does not
    exist."""
    if gantt is None:
        return None
    try:
        inst, seed, k = gantt[0], int(gantt[1]), int(gantt[2])
    except ValueError:
        raise MetricsError(f"--gantt {' '.join(gantt)}: SEED and COMPARISON must be whole numbers") from None
    if not ((comparisons.instance == inst) & (comparisons.seed == seed) & (comparisons.comparison == k)).any():
        raise MetricsError(f"--gantt {inst} {seed} {k}: no such common makespan (see comparisons.csv)")
    return inst, seed, k


def main(results, gantt=None):
    results = Path(results)
    try:
        instances = {k: load_instance(config.DATA / "main" / f"{k}.xlsx") for k in config.MAIN_INSTANCES}
        problems = {(k, o): SchedulingProblem(inst, o)
                    for k, inst in instances.items() for o in ("risk", "none", "count")}
        schedules = load_schedules(results, problems)
        comparisons, table, chosen = analyse(schedules, config.MAIN_INSTANCES, config.SEEDS)
        pick = gantt_choice(comparisons, gantt)
    except (MissingRuns, MetricsError) as err:
        print(f"ERROR {err}; nothing written", file=sys.stderr)
        return 1
    out = results / OUT
    out.mkdir(parents=True, exist_ok=True)
    for name in ("fig3_gantt.png", "fig3_comparison.csv"):      # never leave an old figure next to new tables
        (out / name).unlink(missing_ok=True)
    comparisons.to_csv(out / "comparisons.csv", index=False)
    table.to_csv(out / "table7.csv", index=False)
    np.savez_compressed(out / "schedules.npz", **chosen)
    empty = [s["file"] for s in schedules.values() if len(s["rows"]) == 0]
    if empty:
        print(f"runs without a feasible schedule ({len(empty)}): {', '.join(empty)}")
    for inst, t in table.groupby("instance", sort=False):
        print(f"{inst}: {int(t.n_comparisons.iloc[0])} common makespans, "
              f"{int(t.n_seeds_without_comparison.iloc[0])} of {len(config.SEEDS)} seeds without any")
    median = None
    if pick is None:
        median = median_comparison(comparisons, DEFAULT_GANTT_INSTANCE)
        pick = None if median is None else (DEFAULT_GANTT_INSTANCE, *median[:2])
    if pick is None:
        print(f"fig3_gantt.png not drawn: {DEFAULT_GANTT_INSTANCE} has no common makespan (use --gantt)")
    else:
        inst, seed, k = pick
        figure3(problems[inst, "risk"], {m: chosen[f"{inst}_{seed}_{k}_{m}"] for m in MODELS}, out / "fig3_gantt")
        n = int((comparisons.instance == inst).sum())
        row = comparisons[(comparisons.instance == inst) & (comparisons.seed == seed)
                          & (comparisons.comparison == k)].iloc[0]
        choice = dict(instance=inst, seed=seed, comparison=k, rule="--gantt" if median is None else "median rule")
        for v in VARIANTS:
            choice[f"d_{v}"] = float(row[f"{v}_risk"] - row.proposed_risk)
            choice[f"median_{v}"] = None if median is None else median[3][v]
        pd.DataFrame([choice]).to_csv(out / "fig3_comparison.csv", index=False)
        why = "" if median is None else (f" (median rule over the {n} {inst} comparisons: " + "; ".join(
            f"risk {v} - proposed = {choice[f'd_{v}']:.4g}, median {median[3][v]:.4g}" for v in VARIANTS) + ")")
        print(f"fig3_gantt.png: {inst} seed {seed} comparison {k}{why}")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Ablation study: comparison table, schedules compared at the same makespan, "
                                             "Gantt chart.")
    ap.add_argument("--results", default=str(config.RESULTS))
    ap.add_argument("--gantt", nargs=3, metavar=("INSTANCE", "SEED", "COMPARISON"))
    a = ap.parse_args()
    sys.exit(main(a.results, a.gantt))
