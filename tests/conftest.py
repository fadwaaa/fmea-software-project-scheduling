import os
import shutil
import sys
import pathlib
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

_SMALL = {}


def small_results():
    """Every experiment run once with a small population (20) and 5 generations, in a temporary folder made the
    first time a test asks for it and deleted at the end of the session; then compute_metrics.py on it. Input for
    the tests of the analysis scripts; the repository's results/ is never read or written."""
    if "path" not in _SMALL:
        import numpy as np
        import config
        import compute_metrics
        from src.exact import exact_front
        from src.instance import load_instance
        from src.problem import SchedulingProblem
        from src.runner import jobs, run_jobs, collect_runs
        root = pathlib.Path(tempfile.mkdtemp(prefix="small_results_"))
        _SMALL["path"] = root
        for e in ("main", "ablation", "baseline", "exact", "additional"):
            out = root / e
            if e == "exact":
                out.mkdir(parents=True, exist_ok=True)
                X, F = exact_front(SchedulingProblem(load_instance(config.DATA / "exact" / "exact.xlsx")))
                np.savez(out / "exact_front.npz", X=X, F=F)
            run_jobs(jobs(e), out, workers=os.cpu_count() or 2, pop_size=20, n_gen=5)
            collect_runs(out).to_csv(out / "runs.csv", index=False)
        assert compute_metrics.main(root) == 0
    return _SMALL["path"]


def pytest_sessionfinish(session, exitstatus):
    if "path" in _SMALL:
        shutil.rmtree(_SMALL["path"], ignore_errors=True)
