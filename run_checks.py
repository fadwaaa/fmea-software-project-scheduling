import argparse
import sys

import config
from src.check_solutions import RTOL, check_experiment


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--results", default=str(config.RESULTS), help="results folder (default: config.RESULTS)")
    a = ap.parse_args(argv)
    folder = config.Path(a.results) / a.experiment
    table, ok = check_experiment(folder)
    if table.empty:
        print(f"no run files in {folder / 'runs'}")
        return 1
    print(f"{len(table)} run files, {table.n_solutions.sum()} solutions, "
          f"{table.n_infeasible.sum()} infeasible, max objective mismatch {table.max_mismatch.max():.3g}")
    for _, r in table[(table.n_infeasible > 0) | ~(table.max_mismatch <= RTOL)].iterrows():
        print(f"  FAIL {r.run}: {r.n_infeasible} infeasible, mismatch {r.max_mismatch:.3g}")
    for run in table.run[table.n_solutions == 0]:      # allowed (e.g. a baseline finds nothing), but shown
        print(f"  WARNING: no solutions in {run}")
    print(("all solutions pass" if ok else "CHECK FAILED") + f"; table: {folder / 'checks.csv'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
