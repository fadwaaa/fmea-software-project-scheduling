import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from src import check_solutions as cs
from src.instance import Instance, load_instance, parse_profile
from src.problem import SchedulingProblem
from src.repair import ScheduleRepair

ROOT = Path(__file__).resolve().parents[1]
MAIN = sorted((config.DATA / "main").glob("*.xlsx"))
AGREE = MAIN + [config.DATA / "exact" / "exact.xlsx", config.DATA / "additional" / "large_high_2.xlsx"]


# ---------------------------------------------------------------- worked example of the model

def worked_example():
    """4 tasks of 2 SP on intermediate developers (duration 2), one team, every type in every profile."""
    edges = [(0, 1, True, 0.5), (1, 0, True, 0.5), (1, 2, True, 0.5), (2, 0, True, 0.5), (2, 3, False, 0.5)]
    inst = cs.CheckInstance.from_lists(sp=[2, 2, 2, 2], types=["API"] * 4, profiles=[["API"]] * 4,
                                       experience=["I"] * 4, teams=[0, 0, 0, 0], edges=edges)
    x = [0, 1, 2, 3, 0, 0, 0, 2]
    return inst, x


def test_worked_example_risk_is_16():
    inst, x = worked_example()
    risk, makespan, imbalance = cs.objectives(inst, x)
    assert risk == pytest.approx(16)
    assert makespan == pytest.approx(4)
    assert imbalance == pytest.approx(0)


def test_worked_example_is_feasible_with_four_parallel_dependencies():
    inst, x = worked_example()
    assert cs.check_schedule(inst, x)["feasible"]
    assert cs.parallel_count(inst, x) == 4


def test_occurrence_and_detection_raise_the_risk():
    """Different teams double O (Eq. 9); no covered skill gives D = 3 (Eq. 10)."""
    edges = [(0, 1, True, 1.0)]
    inst = cs.CheckInstance.from_lists(sp=[1, 1], types=["API", "UI"], profiles=[["API"], ["UI"]],
                                       experience=["I", "I"], teams=[0, 1], edges=edges)
    risk, _, _ = cs.objectives(inst, [0, 1, 0, 0])
    assert risk == pytest.approx(1.0 * 1 * 2 * 3)


def test_imbalance_counts_idle_developers():
    inst = cs.CheckInstance.from_lists(sp=[2], types=["API"], profiles=[["API"], ["API"]],
                                       experience=["I", "I"], teams=[0, 0], edges=[])
    assert cs.objectives(inst, [0, 0])[2] == pytest.approx(1.0)   # loads (2, 0): pstdev 1


def test_reads_instance_file():
    inst = cs.CheckInstance.from_file(config.DATA / "main" / "small_low.xlsx")
    ref = load_instance(config.DATA / "main" / "small_low.xlsx")
    assert inst.n_tasks == ref.n_tasks and inst.n_devs == ref.n_devs
    assert len(inst.edges) == len(ref.src)
    devs = pd.read_excel(config.DATA / "main" / "small_low.xlsx", sheet_name="developers")
    assert inst.profiles == [parse_profile(v) for v in devs["profile"]]


# ---------------------------------------------------------------- constraints on corrupted schedules

@pytest.fixture(scope="module")
def repaired():
    """A feasible repaired schedule of small_high, its problem and checker instance."""
    path = config.DATA / "main" / "small_high.xlsx"
    p = SchedulingProblem(load_instance(path))
    rng = np.random.default_rng(1)
    X = ScheduleRepair(p)._do(p, rng.uniform(p.xl, p.xu, (20, p.n_var)), random_state=np.random.default_rng(0))
    inst = cs.CheckInstance.from_file(path)
    x = next(x for x in X if cs.check_schedule(inst, x)["feasible"])
    return inst, np.array(x, float)


def times(inst, x):
    devs = [int(round(v)) for v in x[:inst.n_tasks]]
    s = list(x[inst.n_tasks:])
    f = [s[t] + inst.duration(t, devs[t]) for t in range(inst.n_tasks)]
    return devs, s, f


def test_unskilled_developer_is_caught(repaired):
    inst, x = repaired
    x = x.copy()
    t, d = next((t, d) for t in range(inst.n_tasks) for d in range(inst.n_devs)
                if inst.types[t] not in inst.profiles[d])
    x[t] = d
    assert t in cs.check_schedule(inst, x)["skill"]


def test_partial_acyclic_overlap_is_caught(repaired):
    inst, x = repaired
    x = x.copy()
    devs, s, f = times(inst, x)
    k, (i, j, _, _) = next((k, e) for k, e in enumerate(inst.edges) if not e[2])
    x[inst.n_tasks + j] = f[i] - 0.5 * config.THETA_OVERLAP    # 0 < overlap = 0.5 < theta (durations >= 2/3)
    assert 0 < cs.overlap(s[i], f[i], f[i] - 0.5, f[i] - 0.5 + inst.duration(j, devs[j])) < config.THETA_OVERLAP
    assert k in cs.check_schedule(inst, x)["acyclic"]


def test_separated_cyclic_tasks_are_caught(repaired):
    inst, x = repaired
    x = x.copy()
    _, _, f = times(inst, x)
    k, (i, j, _, _) = next((k, e) for k, e in enumerate(inst.edges) if e[2])
    x[inst.n_tasks + j] = f[i] + 1.0
    assert k in cs.check_schedule(inst, x)["cyclic"]


def test_identical_intervals_on_one_developer_are_caught(repaired):
    inst, x = repaired
    x = x.copy()
    a, b = next((a, b) for a in range(inst.n_tasks) for b in range(a + 1, inst.n_tasks)
                if inst.types[b] in inst.profiles[int(round(x[a]))])
    x[b], x[inst.n_tasks + b] = x[a], x[inst.n_tasks + a]
    r = cs.check_schedule(inst, x)
    assert (a, b) in r["exclusivity"] and not r["skill"]


def test_negative_start_is_caught(repaired):
    inst, x = repaired
    x = x.copy()
    x[inst.n_tasks + 3] = -1.0
    assert 3 in cs.check_schedule(inst, x)["bounds"]


def test_developer_out_of_range_is_caught(repaired):
    inst, x = repaired
    x = x.copy()
    x[0] = inst.n_devs - 0.5 + 1e-6      # rounds to n_devs
    assert 0 in cs.check_schedule(inst, x)["bounds"]


def test_start_above_upper_bound_is_caught(repaired):
    inst, x = repaired
    x = x.copy()
    x[inst.n_tasks] = inst.start_upper(0) + 1e-3
    assert 0 in cs.check_schedule(inst, x)["bounds"]


def two_tasks_one_dev():
    return cs.CheckInstance.from_lists(sp=[1, 1], types=["API", "API"], profiles=[["API"]],
                                       experience=["I"], teams=[0], edges=[])


def test_touching_intervals_are_allowed():
    r = cs.check_schedule(two_tasks_one_dev(), [0, 0, 0.0, 1.0])
    assert r["feasible"] and r["exclusivity"] == []


def test_identical_intervals_violate_exclusivity():
    r = cs.check_schedule(two_tasks_one_dev(), [0, 0, 0.0, 0.0])
    assert not r["feasible"] and r["exclusivity"] == [(0, 1)]


def test_acyclic_sequential_and_parallel_are_both_allowed():
    inst = cs.CheckInstance.from_lists(sp=[2, 2], types=["A", "A"], profiles=[["A"], ["A"]],
                                       experience=["I", "I"], teams=[0, 0], edges=[(0, 1, False, 0.5)])
    assert cs.check_schedule(inst, [0, 1, 0, 2])["feasible"]      # sequential (touching)
    assert cs.check_schedule(inst, [0, 1, 0, 1])["feasible"]      # overlap 1 = theta
    assert not cs.check_schedule(inst, [0, 1, 0, 1.5])["feasible"]   # overlap 0.5


def test_violation_counts_are_reported():
    r = cs.check_schedule(two_tasks_one_dev(), [0, 0, 0.0, 0.0])
    assert r["counts"] == {"skill": 0, "acyclic": 0, "cyclic": 0, "exclusivity": 1, "bounds": 0}


# ---------------------------------------------------------------- severity coupling (Eq. 8)

def severity_weights(edges, k):
    """Task -> coupling weight in the severity of dependency k, from the main implementation and the checker.
    edges: (source, target, is_cyclic, coupling) in file order."""
    n = 1 + max(max(i, j) for i, j, _, _ in edges)
    lists = dict(sp=[1] * n, types=["API"] * n, profiles=[["API"]], experience=["I"], teams=[0])
    p = SchedulingProblem(Instance.from_lists(edges=[(i, j, w) for i, j, _, w in edges], **lists))
    main = {h: w for h, w in enumerate(p.affected[k]) if w}
    checker = dict(cs.CheckInstance.from_lists(edges=edges, **lists).severity_terms(k))
    return main, checker


def test_task_reached_twice_takes_the_highest_coupling():
    # diamond s -> tj -> {b, a} -> c; tj -> b listed first, so breadth-first would end on a -> c (0.2)
    edges = [(0, 1, False, 0.5), (1, 3, False, 0.4), (1, 2, False, 0.3), (2, 4, False, 0.2), (3, 4, False, 0.8)]
    for weights in severity_weights(edges, 0):
        assert weights == pytest.approx({1: 0.5, 2: 0.3, 3: 0.4, 4: 0.8})


def test_cyclic_target_takes_a_higher_coupling_from_an_affected_task():
    # severity of t0 -> t1: t2 is affected and t2 -> t1 (0.9) beats t0 -> t1 (0.3)
    edges = [(0, 1, False, 0.3), (1, 2, True, 0.4), (2, 1, True, 0.9)]
    for weights in severity_weights(edges, 0):
        assert weights == pytest.approx({1: 0.9, 2: 0.4})


def test_direct_link_from_the_source_counts_for_a_dependent_task():
    # severity of t0 -> t1: t2 depends on t1 (0.2) and directly on t0 (0.7)
    edges = [(0, 1, False, 0.3), (1, 2, False, 0.2), (0, 2, False, 0.7)]
    for weights in severity_weights(edges, 0):
        assert weights == pytest.approx({1: 0.3, 2: 0.7})


@pytest.mark.parametrize("path", sorted(config.DATA.glob("[mae]*/*.xlsx")), ids=lambda p: p.stem)
def test_severity_weights_agree_with_main_implementation(path):
    inst = cs.CheckInstance.from_file(path)
    p = SchedulingProblem(load_instance(path))
    for k in range(len(inst.edges)):
        main = {h: w for h, w in enumerate(p.affected[k]) if w}
        terms = inst.severity_terms(k)
        assert len(terms) == len({h for h, _ in terms}), "each affected task once"
        assert dict(terms) == pytest.approx(main)


# ---------------------------------------------------------------- agreement with the main implementation

def schedules(p, n=50, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(p.xl, p.xu, (n, p.n_var))
    R = ScheduleRepair(p)._do(p, X.copy(), random_state=np.random.default_rng(0))
    return np.vstack([R, X])


@pytest.mark.parametrize("path", AGREE, ids=lambda p: p.stem)
def test_agrees_with_main_implementation(path):
    inst = cs.CheckInstance.from_file(path)
    p = SchedulingProblem(load_instance(path))
    X = schedules(p)
    F, G = p.evaluate(X, return_values_of=["F", "G"])
    mine = np.array([cs.objectives(inst, x) for x in X])
    reports = [cs.check_schedule(inst, x) for x in X]
    # the main implementation keeps skills by construction (Eq. 17), so its G has no skill column
    feasible_without_skill = [sum(r["counts"][c] for c in ("acyclic", "cyclic", "exclusivity", "bounds")) == 0
                              for r in reports]
    assert feasible_without_skill == list((G <= 0).all(1))
    assert all(r["feasible"] for r in reports[:50]), "repaired schedules must be feasible, skills included"
    assert np.allclose(mine, F, rtol=1e-9)


@pytest.mark.parametrize("path", MAIN[:2], ids=lambda p: p.stem)
def test_count_variant_agrees_with_main_implementation(path):
    inst = cs.CheckInstance.from_file(path)
    p = SchedulingProblem(load_instance(path), objectives="count")
    X = schedules(p, n=20, seed=3)
    F = p.evaluate(X, return_values_of=["F"])
    mine = np.array([[cs.parallel_count(inst, x), *cs.objectives(inst, x)[1:]] for x in X])
    assert np.allclose(mine, F, rtol=1e-9)


# ---------------------------------------------------------------- command-line script

def write_run(folder, name, X, F, objectives="risk", instance="small_low"):
    runs = folder / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(runs / f"{name}.npz", instance=instance, X=X, F=F, objectives=objectives,
                        algorithm="NSGA2", seed=2000)


def run_script(*args):
    return subprocess.run([sys.executable, str(ROOT / "run_checks.py"), *args],
                          cwd=ROOT, capture_output=True, text=True)


@pytest.fixture(scope="module")
def good_run():
    path = config.DATA / "main" / "small_low.xlsx"
    p = SchedulingProblem(load_instance(path))
    X = ScheduleRepair(p)._do(p, np.random.default_rng(5).uniform(p.xl, p.xu, (4, p.n_var)),
                              random_state=np.random.default_rng(0))
    return X, p.evaluate(X, return_values_of=["F"]), p


def test_script_passes_on_correct_run(tmp_path, good_run):
    X, F, _ = good_run
    write_run(tmp_path / "exp", "small_low_NSGA2_risk_2000", X, F)
    r = run_script("exp", "--results", str(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    rows = (tmp_path / "exp" / "checks.csv").read_text().splitlines()
    assert len(rows) == 2
    import pandas as pd
    t = pd.read_csv(tmp_path / "exp" / "checks.csv")
    assert t.loc[0, "n_solutions"] == 4 and t.loc[0, "n_infeasible"] == 0
    assert t.loc[0, "max_mismatch"] <= 1e-9


def test_script_fails_on_wrong_objective(tmp_path, good_run):
    X, F, _ = good_run
    F = F.copy()
    F[1, 1] *= 1.01
    write_run(tmp_path / "exp", "small_low_NSGA2_risk_2000", X, F)
    r = run_script("exp", "--results", str(tmp_path))
    assert r.returncode == 1
    import pandas as pd
    assert pd.read_csv(tmp_path / "exp" / "checks.csv").loc[0, "max_mismatch"] > 1e-9


def test_script_fails_on_infeasible_solution(tmp_path, good_run):
    X, F, p = good_run
    X = X.copy()
    X[0, p.n_tasks] = -5.0
    write_run(tmp_path / "exp", "small_low_NSGA2_risk_2000", X, F)
    r = run_script("exp", "--results", str(tmp_path))
    assert r.returncode == 1
    import pandas as pd
    assert pd.read_csv(tmp_path / "exp" / "checks.csv").loc[0, "n_infeasible"] == 1


def test_script_handles_none_and_count_variants(tmp_path, good_run):
    X, F, _ = good_run
    inst = cs.CheckInstance.from_file(config.DATA / "main" / "small_low.xlsx")
    counts = np.array([[cs.parallel_count(inst, x)] for x in X])
    write_run(tmp_path / "exp", "small_low_NSGA2_none_2000", X, F[:, 1:], objectives="none")
    write_run(tmp_path / "exp", "small_low_NSGA2_count_2000", X, np.c_[counts, F[:, 1:]], objectives="count")
    r = run_script("exp", "--results", str(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr


# ---------------------------------------------------------------- script, limits and rounding

def test_script_on_empty_runs_folder_exits_1(tmp_path):
    (tmp_path / "exp" / "runs").mkdir(parents=True)
    r = run_script("exp", "--results", str(tmp_path))
    assert r.returncode == 1 and "no run files" in r.stdout


def test_script_on_missing_experiment_exits_1_without_creating_it(tmp_path):
    r = run_script("nosuchexp", "--results", str(tmp_path))
    assert r.returncode == 1 and "no run files" in r.stdout
    assert "Traceback" not in r.stderr
    assert not (tmp_path / "nosuchexp").exists()


@pytest.mark.parametrize("path", MAIN, ids=lambda p: p.stem)
def test_agrees_near_the_limits(path):
    """Repaired schedules with small start shifts (1e-10 .. 0.5): a mix of feasible and infeasible ones."""
    inst = cs.CheckInstance.from_file(path)
    p = SchedulingProblem(load_instance(path))
    rng = np.random.default_rng(11)
    R = ScheduleRepair(p)._do(p, rng.uniform(p.xl, p.xu, (40, p.n_var)), random_state=np.random.default_rng(0))
    X = R.copy()
    n = p.n_tasks
    scale = 10.0 ** rng.uniform(-10, np.log10(0.5), (len(X), 1))           # one shift size per schedule
    mask = rng.random((len(X), n)) < 0.05                                   # shift about 5% of the starts
    X[:, n:] = np.clip(X[:, n:] + mask * rng.choice([-1.0, 1.0], (len(X), n)) * scale, p.xl[n:], p.xu[n:])
    F, G = p.evaluate(X, return_values_of=["F", "G"])
    mine = [cs.check_schedule(inst, x)["counts"] for x in X]
    feasible = np.array([sum(c[r] for r in ("acyclic", "cyclic", "exclusivity", "bounds")) == 0 for c in mine])
    assert list(feasible) == list((G <= 0).all(1))
    assert feasible.any() and not feasible.all()
    ok = np.array([cs.objectives(inst, x) for x in X[feasible]])
    assert np.allclose(ok, F[feasible], rtol=1e-9)


@pytest.mark.parametrize("gene, dev", [(0.5, 0), (1.5, 2), (2.5, 2), (0.49, 0), (1.51, 2)])
def test_developer_genes_round_half_to_even(gene, dev):
    inst = cs.CheckInstance.from_lists(sp=[1], types=["A"], profiles=[["A"]] * 3,
                                       experience=["I"] * 3, teams=[0] * 3, edges=[])
    devs, _, _ = cs.decode(inst, [gene, 0.0])
    assert devs == [dev] == [int(np.rint(gene))]


def test_row_count_difference_is_a_mismatch(tmp_path, good_run):
    X, F, _ = good_run
    write_run(tmp_path / "exp", "small_low_NSGA2_risk_2000", X, F[:-1])
    r = run_script("exp", "--results", str(tmp_path))
    assert r.returncode == 1
    import pandas as pd
    assert pd.read_csv(tmp_path / "exp" / "checks.csv").loc[0, "max_mismatch"] == np.inf


# ---------------------------------------------------------------- saved files that cannot be compared

def read_checks(folder):
    import pandas as pd
    return pd.read_csv(folder / "checks.csv")


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_saved_objective_fails(tmp_path, good_run, bad):
    X, F, _ = good_run
    F = F.copy()
    F[0, 0] = bad
    write_run(tmp_path / "exp", "small_low_NSGA2_risk_2000", X, F)
    r = run_script("exp", "--results", str(tmp_path))
    assert r.returncode == 1
    assert read_checks(tmp_path / "exp").loc[0, "max_mismatch"] == np.inf


@pytest.mark.parametrize("a, b", [(1.0, np.nan), (np.nan, 1.0), (1.0, np.inf), (np.inf, np.inf), (np.nan, np.nan)])
def test_mismatch_is_infinite_unless_both_values_are_finite(a, b):
    assert cs.mismatch(a, b) == np.inf


def test_wrong_number_of_objective_columns_fails(tmp_path, good_run):
    X, F, _ = good_run
    write_run(tmp_path / "exp", "small_low_NSGA2_risk_2000", X, F[:, 1:])     # 'risk' needs 3 columns
    r = run_script("exp", "--results", str(tmp_path))
    assert r.returncode == 1
    assert read_checks(tmp_path / "exp").loc[0, "max_mismatch"] == np.inf


def test_one_dimensional_objectives_are_a_mismatch_not_a_crash(tmp_path, good_run):
    X, F, _ = good_run
    write_run(tmp_path / "exp", "small_low_NSGA2_risk_2000", X, F[:, 0])
    r = run_script("exp", "--results", str(tmp_path))
    assert r.returncode == 1 and "Traceback" not in r.stderr
    assert read_checks(tmp_path / "exp").loc[0, "max_mismatch"] == np.inf


def test_run_without_solutions_passes_with_a_warning(tmp_path, good_run):
    X, F, p = good_run
    write_run(tmp_path / "exp", "small_low_NSGA2_risk_2000", X, F)
    write_run(tmp_path / "exp", "small_low_NSGA2_risk_2001", np.empty((0, p.n_var)), np.empty((0, 3)))
    r = run_script("exp", "--results", str(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "WARNING: no solutions in small_low_NSGA2_risk_2001" in r.stdout
    assert "WARNING: no solutions in small_low_NSGA2_risk_2000" not in r.stdout


def test_stale_checks_file_is_removed_without_run_files(tmp_path):
    (tmp_path / "exp" / "runs").mkdir(parents=True)
    (tmp_path / "exp" / "checks.csv").write_text("stale")
    r = run_script("exp", "--results", str(tmp_path))
    assert r.returncode == 1
    assert not (tmp_path / "exp" / "checks.csv").exists()


def test_single_relative_tolerance_constant():
    import importlib.util
    spec = importlib.util.spec_from_file_location("cli", ROOT / "run_checks.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    assert cs.RTOL == 1e-9 and cli.RTOL is cs.RTOL


@pytest.mark.parametrize("stem, folder", [("exact", "exact"), ("large_high_2", "additional"), ("small_low", "main")])
def test_find_instance(stem, folder):
    assert cs.find_instance(stem) == config.DATA / folder / f"{stem}.xlsx"


def test_find_instance_unknown_stem():
    with pytest.raises(FileNotFoundError):
        cs.find_instance("no_such_instance")


# ---------- overlap threshold stored in the run file ----------
def test_check_run_uses_the_theta_stored_in_the_run_file(tmp_path):
    from conftest import small_results
    from src.theta import feasible_at
    src_file = small_results() / "main" / "runs" / "small_low_NSGA2_risk_2000.npz"
    rec = dict(np.load(src_file))
    inst = load_instance(config.DATA / "main" / "small_low.xlsx")
    expected = int((~feasible_at(inst, rec["X"], 1.25)).sum())
    f = tmp_path / "small_low_NSGA2_risk_2000_theta1.25.npz"
    np.savez(f, **rec, theta=np.array(1.25))
    assert cs.check_run(src_file)["n_infeasible"] == 0
    assert cs.check_run(f)["n_infeasible"] == expected
