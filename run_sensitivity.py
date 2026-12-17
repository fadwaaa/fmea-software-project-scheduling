import argparse
import sys
from pathlib import Path
import numpy as np
import config
from compute_metrics import _check_labels
from src.instance import load_instance
from src.metrics import MetricsError, run_front
from src.runner import jobs, run_name
from src.sensitivity import SensitivityError, sensitivity, summary


class MissingRuns(Exception):
    pass


def load_fronts(results):
    """Fronts (distinct feasible non-dominated points) of the 30 NSGA-II runs of each main instance: instance -> list of (X, F)."""
    folder = Path(results) / "main" / "runs"
    selected = [j for j in jobs("main") if j["algorithm"] == "NSGA2"]
    missing = [run_name(j) for j in selected if not (folder / f"{run_name(j)}.npz").exists()]
    if missing:
        raise MissingRuns(f"{len(missing)} of {len(selected)} NSGA-II main runs missing in {folder}: "
                          + ", ".join(missing))
    fronts = {}
    for job in selected:
        file = folder / f"{run_name(job)}.npz"
        with np.load(file) as d:
            _check_labels(d, job, file)
            fronts.setdefault(Path(job["instance"]).stem, []).append(run_front(d["X"], d["F"], d["G"]))
    return fronts


def main(results):
    results = Path(results)
    try:
        fronts = load_fronts(results)
        instances = {k: load_instance(config.DATA / "main" / f"{k}.xlsx") for k in config.MAIN_INSTANCES}
        table = sensitivity(instances, fronts)
    except (MissingRuns, MetricsError, SensitivityError) as err:
        old = "; old sensitivity_risk.csv left unchanged" if (results / "main" / "sensitivity_risk.csv").exists() else ""
        print(f"ERROR {err}; nothing written{old}", file=sys.stderr)
        return 1
    (results / "main").mkdir(parents=True, exist_ok=True)
    table.to_csv(results / "main" / "sensitivity_risk.csv", index=False)
    print("\n".join(summary(table)))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(config.RESULTS))
    sys.exit(main(ap.parse_args().results))
