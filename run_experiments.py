import argparse
from pathlib import Path
import config
import numpy as np
from src.runner import jobs, run_jobs, collect_runs

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["main", "ablation", "baseline", "additional", "exact", "theta"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--results", default=str(config.RESULTS))
    a = ap.parse_args()
    out = Path(a.results) / a.experiment
    if a.experiment == "exact" and not (out / "exact_front.npz").exists():   # exact Pareto front: exhaustive search, once
        from src.exact import exact_front
        from src.instance import load_instance
        from src.problem import SchedulingProblem
        X, F = exact_front(SchedulingProblem(load_instance(config.DATA / "exact" / "exact.xlsx")))
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "exact_front.npz", X=X, F=F)
        print(f"exact Pareto front: {len(F)} schedules")
    n = run_jobs(jobs(a.experiment), out, a.workers)
    table = collect_runs(out)
    table.to_csv(out / "runs.csv", index=False)
    print(f"{n} runs done now; {len(table)} finished in total; table: {out / 'runs.csv'}")
