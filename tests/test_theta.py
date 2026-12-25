import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
import config
from config import ROOT
from src.ablation import analyse
from src.instance import Instance, load_instance
from src.problem import SchedulingProblem
from src.sensitivity import pool_schedules
from src.theta import THETAS, ThetaError, feasible_at, instance_check, ranking, ranking_if_defined, ablation_at

from conftest import small_results
from test_ablation import copy_small


def pair(edges=((0, 1, .5),)):
    """Two tasks of 2 story points on two developers of the same team who hold both skills."""
    return Instance.from_lists(sp=[2, 2], types=["X", "X"], profiles=[["X"], ["X"]], experience=["I", "I"],
                               teams=[0, 0], edges=list(edges))


def schedule_with_overlap(inst, ov):
    """t0 on developer 0 from 0, t1 on developer 1 starting so that both tasks overlap by `ov`."""
    d0 = inst.duration[0][0]
    return np.array([[0, 1, 0.0, d0 - ov]])


# ---------- unit level ----------
def test_thresholds_are_a_quarter_below_and_above_the_default():
    assert THETAS == (0.75, 1.25) and config.THETA_OVERLAP == 1.0


def test_overlap_between_one_and_the_higher_threshold_is_feasible_only_up_to_one():
    inst = pair()
    assert min(inst.duration[0][0], inst.duration[1][1]) > 1.25
    X = schedule_with_overlap(inst, 1.1)
    assert feasible_at(inst, X, 0.75).tolist() == [True]
    assert feasible_at(inst, X, 1.0).tolist() == [True]
    assert feasible_at(inst, X, 1.25).tolist() == [False]


def test_cycle_check_fails_when_theta_exceeds_the_cyclic_durations():
    inst = pair(edges=((0, 1, .5), (1, 0, .5)))
    shortest = min(inst.duration[0][0], inst.duration[1][1])
    assert instance_check(inst, schedule_with_overlap(inst, shortest), 1.0) == (True, 1)
    ok, n = instance_check(inst, schedule_with_overlap(inst, shortest), shortest + 0.5)
    assert ok is False and n == 0


def test_risk_ranking_of_schedules_feasible_under_both_thresholds_is_unchanged():
    inst = load_instance(config.DATA / "main" / "small_low.xlsx")
    fronts = []
    for f in sorted((small_results() / "main" / "runs").glob("small_low_NSGA2_risk_*.npz")):
        d = np.load(f)
        ok = (d["G"] <= 0).all(1)
        fronts.append((d["X"][ok], d["F"][ok]))
    X, _ = pool_schedules(SchedulingProblem(inst), fronts)
    r = ranking(inst, X, 0.75)
    assert r["n_compared"] == len(X) and r["tau"] == pytest.approx(1.0) and r["same_lowest_risk"]
    assert r["max_risk_difference"] == pytest.approx(0.0, abs=1e-9)


def test_ranking_with_fewer_than_two_schedules_is_an_error():
    inst = pair()
    with pytest.raises(ThetaError):
        ranking(inst, schedule_with_overlap(inst, 1.1), 1.25)


def test_ranking_if_defined_is_empty_without_two_schedules_and_equals_ranking_otherwise():
    inst = pair()
    r = ranking_if_defined(inst, schedule_with_overlap(inst, 1.1), 1.25)       # feasible at 1.0 only
    assert r["n_compared"] == 0 and np.isnan(r["tau"]) and np.isnan(r["max_risk_difference"])
    assert r["same_lowest_risk"] is None
    X = np.vstack([schedule_with_overlap(inst, 1.5), [[0, 1, 0.0, inst.duration[0][0]]]])     # parallel, sequential
    assert ranking_if_defined(inst, X, 1.25) == ranking(inst, X, 1.25)
    assert ranking(inst, X, 1.25)["n_compared"] == 2


# ---------- ablation and command line on small runs ----------
@pytest.fixture(scope="module")
def small_abl(tmp_path_factory):
    return copy_small(tmp_path_factory.mktemp("theta"))


def _schedules(results):
    from run_ablation import load_schedules
    problems = {(k, o): SchedulingProblem(load_instance(config.DATA / "main" / f"{k}.xlsx"), o)
                for k in config.MAIN_INSTANCES for o in ("risk", "none", "count")}
    return load_schedules(results, problems)


def test_ablation_at_default_and_lower_threshold_equals_the_unfiltered_comparison(small_abl):
    schedules = _schedules(small_abl)
    _, table, _ = analyse(schedules, config.MAIN_INSTANCES, config.SEEDS)
    for theta in (1.0, 0.75):
        _, t = ablation_at(schedules, theta)
        pd.testing.assert_frame_equal(t, table)


def cli(results, *args):
    return subprocess.run([sys.executable, str(ROOT / "run_theta.py"), "--results", str(results), *args],
                          capture_output=True, text=True, cwd=ROOT)


def _files(root):
    return {str(f.relative_to(root)): f.stat().st_mtime_ns for f in root.rglob("*") if f.is_file()}


def test_cli_writes_the_four_tables_and_nothing_else(small_abl):
    before = _files(small_abl)
    out = cli(small_abl, "--thetas", "0.75")
    assert out.returncode == 0, out.stderr
    after = _files(small_abl)
    new = sorted(set(after) - set(before))
    assert new == sorted(f"theta\\{n}" if sys.platform == "win32" else f"theta/{n}"
                         for n in ("instances.csv", "feasibility.csv", "ranking.csv", "ablation.csv"))
    assert all(after[f] == before[f] for f in before)
    t = small_abl / "theta"
    inst = pd.read_csv(t / "instances.csv")
    assert len(inst) == len(config.MAIN_INSTANCES) and inst.verified.all()
    feas = pd.read_csv(t / "feasibility.csv")
    assert (feas.n_saved_feasible == feas.n_saved_schedules).all()     # a lower threshold keeps every schedule
    assert (feas.n_runs == 0).all()                                      # no runs below the default
    rank = pd.read_csv(t / "ranking.csv")
    assert np.allclose(rank.tau, 1.0) and rank.same_lowest_risk.all()
    abl = pd.read_csv(t / "ablation.csv")
    assert set(abl.theta) == {0.75} and len(abl) == len(config.MAIN_INSTANCES) * 3


def test_cli_writes_nothing_when_an_instance_cannot_be_verified(tmp_path):
    dst = copy_small(tmp_path)
    out = cli(dst, "--thetas", "100")
    assert out.returncode == 1 and "not verified feasible" in out.stderr
    assert not (dst / "theta").exists()


# ---------- threshold with new runs (THETA_RUN = 1.25) ----------
@pytest.fixture(scope="module")
def small_theta(tmp_path_factory):
    """Small results with the 540 runs at 1.25 (population 20, 5 generations) in theta/runs."""
    import os
    from src.runner import jobs, run_jobs
    dst = copy_small(tmp_path_factory.mktemp("theta_runs"))
    run_jobs(jobs("theta"), dst / "theta", workers=os.cpu_count() or 2, pop_size=20, n_gen=5)
    return dst


def test_cli_uses_the_new_runs_at_the_higher_threshold(small_theta):
    out = cli(small_theta, "--thetas", "0.75", "1.25")
    assert out.returncode == 0, out.stderr
    t = small_theta / "theta"
    inst = pd.read_csv(t / "instances.csv")
    assert inst.verified.all() and set(inst[inst.theta == 1.25].source) == {"runs"}
    feas = pd.read_csv(t / "feasibility.csv").set_index(["theta", "instance"])
    hi, lo = feas.loc[1.25], feas.loc[0.75]
    assert (hi.n_runs == 90).all() and (hi.n_runs_all_feasible == 90).all()     # 3 models x 30 seeds per instance
    assert (hi.share_saved_feasible <= 1).all() and (lo.share_saved_feasible == 1).all()
    rank = pd.read_csv(t / "ranking.csv")
    n = len(config.MAIN_INSTANCES)
    assert rank.groupby(["theta", "source"]).size().to_dict() == {(0.75, "saved"): n, (1.25, "runs"): n,
                                                                  (1.25, "saved"): n}
    saved = rank[(rank.theta == 1.25) & (rank.source == "saved")].set_index("instance")
    assert (saved.n_compared == hi.n_saved_feasible.loc[saved.index]).all()     # every saved schedule feasible at 1.25
    assert rank.drop(rank[(rank.theta == 1.25) & (rank.source == "saved")].index).tau.notna().all()
    r = rank[rank.tau.notna()]
    assert np.allclose(r.tau, 1.0) and r.same_lowest_risk.astype(bool).all() and np.allclose(r.max_risk_difference, 0)
    abl = pd.read_csv(t / "ablation.csv")
    assert sorted(set(abl.theta)) == [0.75, 1.25] and len(abl) == 2 * len(config.MAIN_INSTANCES) * 3


def test_runs_at_the_higher_threshold_are_scored_at_that_threshold(small_theta):
    from run_theta import load_theta_runs
    from src.theta import feasible_at
    instances = {k: load_instance(config.DATA / "main" / f"{k}.xlsx") for k in config.MAIN_INSTANCES}
    schedules, fronts, runs = load_theta_runs(small_theta, instances)
    for (k, seed, m), s in schedules.items():
        if len(s["X"]):
            assert feasible_at(instances[k], s["X"], 1.25).all()
    assert all(len(f) == len(config.SEEDS) for f in fronts.values())


def test_cli_stops_when_runs_at_the_higher_threshold_are_missing(tmp_path):
    dst = copy_small(tmp_path)
    out = cli(dst, "--thetas", "1.25")
    assert out.returncode == 1 and "missing" in out.stderr and not (dst / "theta").exists()
