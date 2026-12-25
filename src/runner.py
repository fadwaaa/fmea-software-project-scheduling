import hashlib
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
import pymoo
from pymoo.optimize import minimize
import config
from src.algorithms import build_algorithm
from src.baseline import SerialScheduleGenerator
from src.fronts import nondominated
from src.instance import load_instance
from src.problem import SchedulingProblem


def initial_fingerprint(X):
    """SHA-256 of the initial population, rows sorted so that the order of the individuals does not matter."""
    X = np.asarray(X, float)
    return hashlib.sha256(X[np.lexsort(X.T[::-1])].tobytes()).hexdigest()[:16]


def run_baseline(problem, seed, pop_size, n_gen):
    """Constructive baseline: same budget as the algorithms (pop_size x n_gen schedules); keeps the running front."""
    rng = np.random.default_rng(seed)
    gen = SerialScheduleGenerator(problem)
    feasible, keep, fingerprint = [], None, None
    for _ in range(n_gen):
        X = gen.sample(pop_size, rng)
        out = problem.evaluate(X, return_as_dictionary=True)
        ok = (np.maximum(out["G"], 0).sum(1) <= 0)
        feasible.append(int(ok.sum()))
        fingerprint = fingerprint or initial_fingerprint(X)
        cand = (X[ok], out["F"][ok], out["G"][ok])
        if keep is not None:
            cand = tuple(np.vstack([a, b]) for a, b in zip(keep, cand))
        i = nondominated(cand[1])
        keep = tuple(c[i] for c in cand)
    return fingerprint, np.array(feasible), pop_size * n_gen, keep


def run_one(instance, algorithm, seed, objectives="risk", pop_size=config.POP_SIZE, n_gen=config.N_GEN,
            theta=config.THETA_OVERLAP):
    problem = SchedulingProblem(load_instance(Path(instance)), objectives=objectives, theta=theta)
    extra = {} if theta == config.THETA_OVERLAP else dict(theta=theta)   # stored only for the theta runs
    if algorithm == "BASELINE":
        start = time.perf_counter()
        fp, feas, n_eval, (X, F, G) = run_baseline(problem, seed, pop_size, n_gen)
        return dict(instance=Path(instance).stem, algorithm=algorithm, objectives=objectives, seed=seed,
                    init_fingerprint=fp, feasible_per_generation=feas,
                    first_feasible_generation=next((g + 1 for g, k in enumerate(feas) if k > 0), -1),
                    n_eval=n_eval, elapsed_s=time.perf_counter() - start, pymoo_version=pymoo.__version__,
                    pop_size=pop_size, n_gen=n_gen, X=X, F=F, G=G, **extra)
    feasible, first = [], {}

    def record_generation(alg):
        if alg.n_gen == 1:
            first["X"] = alg.pop.get("X")
        feasible.append(int((alg.pop.get("CV")[:, 0] <= 0).sum()))

    start = time.perf_counter()
    res = minimize(problem, build_algorithm(algorithm, problem, pop_size=pop_size), ("n_gen", n_gen),
                   seed=seed, callback=record_generation)
    elapsed = time.perf_counter() - start
    pop = res.algorithm.pop
    return dict(instance=Path(instance).stem, algorithm=algorithm, objectives=objectives, seed=seed,
                init_fingerprint=initial_fingerprint(first["X"]), feasible_per_generation=np.array(feasible),
                first_feasible_generation=next((g + 1 for g, k in enumerate(feasible) if k > 0), -1),
                n_eval=res.algorithm.evaluator.n_eval, elapsed_s=elapsed, pymoo_version=pymoo.__version__,
                pop_size=pop_size, n_gen=n_gen, X=pop.get("X"), F=pop.get("F"), G=pop.get("G"), **extra)


def jobs(experiment):
    main = [config.DATA / "main" / f"{k}.xlsx" for k in config.MAIN_INSTANCES]
    if experiment == "main":
        return [dict(instance=i, algorithm=a, seed=s, objectives="risk")
                for i in main for a in config.ALGORITHMS for s in config.SEEDS]
    if experiment == "ablation":    # the proposed model's runs are those of the main experiment
        return [dict(instance=i, algorithm="NSGA2", seed=s, objectives=o)
                for i in main for o in ("none", "count") for s in config.SEEDS]
    if experiment == "baseline":    # constructive baseline, same budget, seeds 2000-2009
        return [dict(instance=i, algorithm="BASELINE", seed=s, objectives="risk")
                for i in main for s in config.BASELINE_SEEDS]
    if experiment == "additional":  # additional instances, three seeds each
        return [dict(instance=i, algorithm=a, seed=s, objectives="risk")
                for i in sorted((config.DATA / "additional").glob("*.xlsx")) for a in config.ALGORITHMS
                for s in config.ADDITIONAL_SEEDS]
    if experiment == "exact":       # exact Pareto front: tiny instance with a known Pareto front
        return [dict(instance=config.DATA / "exact" / "exact.xlsx", algorithm=a, seed=s, objectives="risk")
                for a in config.ALGORITHMS for s in config.EXACT_SEEDS]
    if experiment == "theta":       # overlap-threshold sensitivity: the three ablation models of NSGA-II at THETA_RUN
        from src.theta import THETA_RUN
        return [dict(instance=i, algorithm="NSGA2", seed=s, objectives=o, theta=THETA_RUN)
                for i in main for o in ("risk", "none", "count") for s in config.SEEDS]
    raise ValueError(f"unknown experiment {experiment!r}")


def run_name(job):
    theta = job.get("theta", config.THETA_OVERLAP)
    suffix = "" if theta == config.THETA_OVERLAP else f"_theta{theta:g}"     # existing names unchanged
    return f"{Path(job['instance']).stem}_{job['algorithm']}_{job['objectives']}_{job['seed']}{suffix}"


def _worker_setup():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    if sys.platform == "win32":   # let Windows use all cores for this worker (speed only, same results)
        import ctypes
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        state = (ctypes.c_uint * 3)(1, 1, 0)        # version 1, control execution speed, throttling off
        k.SetProcessInformation(ctypes.c_void_p(k.GetCurrentProcess()), 4, state, 12)


def _execute(args):
    job, out, pop_size, n_gen = args
    rec = run_one(job["instance"], job["algorithm"], job["seed"], job["objectives"], pop_size, n_gen,
                  job.get("theta", config.THETA_OVERLAP))
    tmp = out / (run_name(job) + ".tmp.npz")
    np.savez_compressed(tmp, **rec)
    tmp.replace(out / (run_name(job) + ".npz"))      # a run file exists only when the run is complete
    print(f"{run_name(job)}: {rec['elapsed_s']:.0f}s, n_eval {rec['n_eval']}, "
          f"min feasible {rec['feasible_per_generation'].min()}", flush=True)
    return run_name(job)


def run_jobs(job_list, out_dir, workers, pop_size=config.POP_SIZE, n_gen=config.N_GEN):
    """Run the jobs without a finished result file; returns how many were run."""
    out = Path(out_dir) / "runs"
    out.mkdir(parents=True, exist_ok=True)
    todo = [j for j in job_list if not (out / (run_name(j) + ".npz")).exists()]
    if sys.platform == "win32":   # no automatic sleep while running (it would inflate elapsed times)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    args = [(j, out, pop_size, n_gen) for j in todo]
    if workers == 1:
        _worker_setup()
        for a in args:
            _execute(a)
    else:
        with Pool(workers, initializer=_worker_setup) as pool:
            for _ in pool.imap_unordered(_execute, args, chunksize=1):
                pass
    return len(todo)


def collect_runs(out_dir):
    """One row per finished run (runs.csv of the README)."""
    rows = []
    for f in sorted((Path(out_dir) / "runs").glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        d = np.load(f)
        feas = d["feasible_per_generation"]
        rows.append(dict(instance=str(d["instance"]), algorithm=str(d["algorithm"]), objectives=str(d["objectives"]),
                         seed=int(d["seed"]), init_fingerprint=str(d["init_fingerprint"]),
                         first_feasible_generation=int(d["first_feasible_generation"]),
                         feasible_first_generation=int(feas[0]), feasible_last_generation=int(feas[-1]),
                         min_feasible=int(feas.min()), n_eval=int(d["n_eval"]), elapsed_s=float(d["elapsed_s"]),
                         pymoo_version=str(d["pymoo_version"]), file=f.name))
    return pd.DataFrame(rows)
