import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import config
from src.metrics import (MetricsError, run_front, score, reference_sensitivity, baseline_analysis, exact_analysis,
                         additional_analysis)
from src.runner import jobs, run_name

EXPERIMENTS = ("main", "baseline", "exact", "additional")
OUTPUTS = {"main": ("main/metrics.csv", "main/hv_reference.csv", "main/fronts", "main/reference_fronts"),
           "reference-front sensitivity": ("main/sensitivity_reference.csv",),
           "constructive baseline": ("baseline/metrics.csv", "baseline/summary.csv", "baseline/hv_reference.csv"),
           "exact Pareto front": ("exact/metrics.csv", "exact/summary.csv", "exact/hv_reference.csv"),
           "additional instances": ("additional/metrics.csv", "additional/summary.csv", "additional/hv_reference.csv")}


class MissingRuns(Exception):
    pass


def load_runs(results, experiment):
    """Fronts (distinct feasible non-dominated points) of all runs of an experiment; raises MissingRuns naming every missing run file."""
    folder = Path(results) / experiment / "runs"
    names = [run_name(j) for j in jobs(experiment)]
    missing = [n for n in names if not (folder / f"{n}.npz").exists()]
    if missing:
        raise MissingRuns(f"{experiment}: {len(missing)} of {len(names)} runs missing in {folder}:\n  "
                          + "\n  ".join(missing))
    runs = []
    for job, n in zip(jobs(experiment), names):
        d = np.load(folder / f"{n}.npz")
        _check_labels(d, job, folder / f"{n}.npz")
        X, F = run_front(d["X"], d["F"], d["G"])
        runs.append(dict(instance=str(d["instance"]), algorithm=str(d["algorithm"]), seed=int(d["seed"]), X=X, F=F))
    return runs


def _check_labels(d, job, file):
    """The run saved in `file` must be the job its name stands for (instance stem, algorithm, seed, objectives and,
    for the theta runs, theta)."""
    want = dict(instance=Path(job["instance"]).stem, algorithm=job["algorithm"], seed=str(job["seed"]),
                objectives=job["objectives"])
    bad = [f"{k} {d[k].item()!r} (expected {v!r})" for k, v in want.items() if str(d[k].item()) != v]
    theta = float(d["theta"]) if "theta" in d else config.THETA_OVERLAP     # stored only for the theta runs
    if theta != job.get("theta", config.THETA_OVERLAP):
        bad.append(f"theta {theta:g} (expected {job.get('theta', config.THETA_OVERLAP):g})")
    if bad:
        raise MetricsError(f"{file.name} holds a different run: " + ", ".join(bad))


def analyse(results, runs, present):
    """Every analysis whose inputs exist, computed in memory. Returns (tables: file name -> DataFrame,
    arrays: relative path -> dict of arrays, messages, skipped). Every output goes into the folder of its
    experiment; each folder gets an hv_reference.csv with the r of its analyses."""
    tables, arrays, messages, skipped = {}, {}, [], []

    def hv_reference(folder, rows):
        tables[f"{folder}/hv_reference.csv"] = pd.DataFrame(rows, columns=["analysis", "r"])

    if present["main"]:
        rows, r, refs = score(runs["main"])
        tables["main/metrics.csv"] = rows[["instance", "algorithm", "seed", "n_front", "hv", "igd"]]
        for run in runs["main"]:
            arrays[f"main/fronts/{run['instance']}_{run['algorithm']}_{run['seed']}.npz"] = dict(X=run["X"], F=run["F"])
        for inst, ref in refs.items():
            arrays[f"main/reference_fronts/{inst}.npz"] = dict(X=ref["X"], F=ref["F"])
        table = reference_sensitivity(runs["main"], main_rows=rows)
        tables["main/sensitivity_reference.csv"] = table
        hv_reference("main", [("main", r)] + [(f"without_{a}", v) for a, v in table.attrs["r"].items()])
        messages.append(f"main: {len(rows)} runs, r = {r}; reference-front sensitivity: "
                        f"{int(table.same.sum())} of {len(table)} rankings unchanged")
    else:
        skipped += [("main", "no main/runs"), ("reference-front sensitivity", "needs main")]

    if present["baseline"] and present["main"]:
        rows, summary, r = baseline_analysis(runs["main"], runs["baseline"], config.BASELINE_SEEDS)
        tables["baseline/metrics.csv"], tables["baseline/summary.csv"] = rows, summary
        hv_reference("baseline", [("baseline", r)])
        messages.append(f"constructive baseline: {len(rows)} runs, r = {r}")
    else:
        skipped.append(("constructive baseline", "needs main" if present["baseline"] else "no baseline/runs"))

    front_file = results / "exact" / "exact_front.npz"
    if present["exact"] and front_file.exists():
        d = np.load(front_file)
        rows, summary, r = exact_analysis(runs["exact"], (d["X"], d["F"]))
        tables["exact/metrics.csv"], tables["exact/summary.csv"] = rows, summary
        hv_reference("exact", [("exact", r)])
        lo, hi = summary.set_index("algorithm").loc["all", ["hv_percent_min", "hv_percent_max"]]
        messages.append(f"exact Pareto front: {len(rows)} runs, r = {r}; the algorithms reach {lo:.1f}-{hi:.1f}% of "
                        "the HV of the exact front")
    else:
        skipped.append(("exact Pareto front", "no exact/exact_front.npz" if present["exact"] else "no exact/runs"))

    if present["additional"] and present["main"]:
        rows, summary, r = additional_analysis(runs["additional"], runs["main"], config.ADDITIONAL_SEEDS)
        tables["additional/metrics.csv"], tables["additional/summary.csv"] = rows, summary
        hv_reference("additional", [("additional", r)])
        flat = sorted(rows.instance[~rows.tradeoff].unique())
        note = f" ({len(flat)} without trade-off: {', '.join(flat)})" if flat else ""
        messages.append(f"additional instances: {rows.instance.nunique()} instances{note}, r = {r}")
    else:
        skipped.append(("additional instances", "needs main" if present["additional"] else "no additional/runs"))

    return tables, arrays, messages, skipped


def write(results, tables, arrays):
    for rel, data in arrays.items():
        (results / rel).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(results / rel, **data)
    for name, table in tables.items():
        (results / name).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(results / name, index=False)


def main(results):
    """Load and check every present experiment, compute every analysis, and only then write (an error, such as
    a constant objective in a reference front, leaves no partial outputs)."""
    results = Path(results)
    present = {e: (results / e / "runs").is_dir() for e in EXPERIMENTS}
    try:
        runs = {e: load_runs(results, e) for e in EXPERIMENTS if present[e]}
        tables, arrays, messages, skipped = analyse(results, runs, present)
    except (MissingRuns, MetricsError) as err:
        print(f"ERROR {err}; nothing written", file=sys.stderr)
        return 1
    write(results, tables, arrays)
    for m in messages:
        print(m)
    for name, reason in skipped:
        print(f"skipped: {name} ({reason})")
        old = [f for f in OUTPUTS[name] if (results / f).exists()]
        if old:
            print(f"  old output of {name} remains (not updated, not deleted): {', '.join(old)}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(config.RESULTS))
    sys.exit(main(ap.parse_args().results))
