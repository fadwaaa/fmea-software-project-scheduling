import pandas as pd
import numpy as np
import pytest
from config import DATA, MAIN_INSTANCES, SEEDS
from src.runner import run_one, jobs, run_jobs, collect_runs, initial_fingerprint


@pytest.fixture(scope="module")
def record():
    return run_one(DATA / "main" / "small_low.xlsx", "NSGA2", 2000, pop_size=20, n_gen=5)


def test_run_records_the_agreed_fields(record):
    for key in ("instance", "algorithm", "objectives", "seed", "init_fingerprint", "feasible_per_generation",
                "first_feasible_generation", "n_eval", "elapsed_s", "pymoo_version", "X", "F", "G"):
        assert key in record


def test_feasible_count_is_recorded_for_every_generation(record):
    assert len(record["feasible_per_generation"]) == 5
    assert record["first_feasible_generation"] == 1


def test_evaluations_are_pop_size_times_generations(record):
    assert record["n_eval"] == 100


def test_final_population_is_saved_whole(record):
    assert record["X"].shape == (20, 100) and record["F"].shape == (20, 3)


def test_same_seed_gives_the_same_initial_population_fingerprint(record):
    again = run_one(DATA / "main" / "small_low.xlsx", "NSGA2", 2000, pop_size=20, n_gen=1)
    other = run_one(DATA / "main" / "small_low.xlsx", "NSGA2", 2001, pop_size=20, n_gen=1)
    assert again["init_fingerprint"] == record["init_fingerprint"] != other["init_fingerprint"]


def test_all_algorithms_share_the_initial_population_of_a_seed():
    fps = {a: run_one(DATA / "main" / "small_low.xlsx", a, 2000, pop_size=20, n_gen=1)["init_fingerprint"]
           for a in ("NSGA2", "NSGA3", "SMSEMOA")}
    assert len(set(fps.values())) == 1


def test_fingerprint_ignores_row_order():
    X = np.arange(12.0).reshape(4, 3)
    assert initial_fingerprint(X) == initial_fingerprint(X[::-1])


def test_ablation_variant_has_two_objectives():
    r = run_one(DATA / "main" / "small_low.xlsx", "NSGA2", 2000, objectives="none", pop_size=20, n_gen=2)
    assert r["F"].shape[1] == 2 and r["objectives"] == "none"


@pytest.mark.parametrize("experiment, count", [("main", 540), ("ablation", 360), ("additional", 216)])
def test_job_lists_have_the_agreed_sizes(experiment, count):
    assert len(jobs(experiment)) == count


def test_main_jobs_cover_every_instance_algorithm_and_seed():
    js = jobs("main")
    assert {j["instance"].stem for j in js} == set(MAIN_INSTANCES)
    assert {j["seed"] for j in js} == set(SEEDS)


def test_finished_runs_are_skipped_and_collected(tmp_path):
    js = [dict(instance=DATA / "main" / "small_low.xlsx", algorithm="NSGA2", seed=2000, objectives="risk")]
    assert run_jobs(js, tmp_path, workers=1, pop_size=10, n_gen=2) == 1
    assert run_jobs(js, tmp_path, workers=1, pop_size=10, n_gen=2) == 0
    table = collect_runs(tmp_path)
    assert len(table) == 1 and table.loc[0, "n_eval"] == 20 and table.loc[0, "min_feasible"] == 10


def test_parallel_workers_give_the_same_records_as_one_worker(tmp_path):
    js = [dict(instance=DATA / "main" / "small_low.xlsx", algorithm=a, seed=2000, objectives="risk")
          for a in ("NSGA2", "SMSEMOA")]
    run_jobs(js, tmp_path / "one", workers=1, pop_size=10, n_gen=2)
    run_jobs(js, tmp_path / "two", workers=2, pop_size=10, n_gen=2)
    a, b = collect_runs(tmp_path / "one"), collect_runs(tmp_path / "two")
    assert a.drop(columns="elapsed_s").equals(b.drop(columns="elapsed_s"))


def test_unfinished_temporary_files_are_ignored(tmp_path):
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "x.tmp.npz").write_bytes(b"")
    assert len(collect_runs(tmp_path)) == 0


def test_unknown_experiment_is_rejected():
    with pytest.raises(ValueError):
        jobs("everything")


def test_ablation_uses_nsga2_two_variants_and_the_30_seeds():
    js = jobs("ablation")
    assert {j["algorithm"] for j in js} == {"NSGA2"} and {j["objectives"] for j in js} == {"none", "count"}
    assert {j["seed"] for j in js} == set(SEEDS)


def test_additional_and_exact_use_the_seeds_fixed_in_advance():
    from config import ADDITIONAL_SEEDS, EXACT_SEEDS
    assert {j["seed"] for j in jobs("additional")} == set(ADDITIONAL_SEEDS)
    assert len({j["instance"].stem for j in jobs("additional")}) == 24
    assert {j["seed"] for j in jobs("exact")} == set(EXACT_SEEDS)


def test_command_line_skips_finished_runs_and_writes_runs_csv(tmp_path):
    """Runs the command line in a temporary copy of the code and data whose results/exact already holds every run
    (small runs made for the tests): nothing is run again, runs.csv lists the 30 runs, and the repository's
    results/ is never written."""
    import shutil, subprocess, sys
    from config import ROOT
    from conftest import small_results
    for f in ("run_experiments.py", "config.py"):
        shutil.copy2(ROOT / f, tmp_path / f)
    shutil.copytree(ROOT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "data", tmp_path / "data")
    shutil.copytree(small_results() / "exact" / "runs", tmp_path / "results" / "exact" / "runs")
    shutil.copy(small_results() / "exact" / "exact_front.npz", tmp_path / "results" / "exact" / "exact_front.npz")
    r = subprocess.run([sys.executable, "run_experiments.py", "exact", "--workers", "2"],
                       cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "0 runs done now; 30 finished in total" in r.stdout, r.stdout + r.stderr
    assert len(pd.read_csv(tmp_path / "results" / "exact" / "runs.csv")) == 30


def test_command_line_has_no_trial_option():
    import subprocess, sys
    from config import ROOT
    r = subprocess.run([sys.executable, str(ROOT / "run_experiments.py"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--trial" not in r.stdout


def test_command_line_results_option_writes_to_the_given_folder_only(tmp_path):
    """--results sends the runs, exact_front.npz and runs.csv to another folder; results/ is never created.
    The folder already holds every run (small runs made for the tests), so nothing is run again."""
    import shutil, subprocess, sys
    from config import ROOT
    from conftest import small_results
    for f in ("run_experiments.py", "config.py"):
        shutil.copy2(ROOT / f, tmp_path / f)
    shutil.copytree(ROOT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "data", tmp_path / "data")
    rerun = tmp_path / "rerun"
    shutil.copytree(small_results() / "exact" / "runs", rerun / "exact" / "runs")
    shutil.copy(small_results() / "exact" / "exact_front.npz", rerun / "exact" / "exact_front.npz")
    r = subprocess.run([sys.executable, "run_experiments.py", "exact", "--results", "rerun", "--workers", "2"],
                       cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "0 runs done now; 30 finished in total" in r.stdout, r.stdout + r.stderr
    assert len(pd.read_csv(rerun / "exact" / "runs.csv")) == 30
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("script", ["run_experiments.py", "run_checks.py", "compute_metrics.py", "run_statistics.py",
                                    "run_sensitivity.py", "run_ablation.py", "generate_instances.py"])
def test_help_text_names_no_paper_section_table_or_figure(script):
    import re, subprocess, sys
    from config import ROOT
    r = subprocess.run([sys.executable, str(ROOT / script), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and not re.search(r"Section|Table \d|Fig\.|Figures", r.stdout)


# ---------- overlap threshold: runs at theta = 1.25 ----------
from pathlib import Path
from src.runner import run_name
from src.instance import load_instance
from src.theta import THETA_RUN, feasible_at


def test_theta_jobs_are_the_three_models_of_nsga2_at_the_higher_threshold():
    js = jobs("theta")
    assert len(js) == 540 and THETA_RUN == 1.25
    assert {j["theta"] for j in js} == {1.25} and {j["algorithm"] for j in js} == {"NSGA2"}
    assert {j["objectives"] for j in js} == {"risk", "none", "count"} and {j["seed"] for j in js} == set(SEEDS)


def test_run_names_change_only_when_theta_differs_from_the_default():
    base = dict(instance=Path("data/main/small_low.xlsx"), algorithm="NSGA2", objectives="risk", seed=2000)
    assert run_name(base) == run_name({**base, "theta": 1.0}) == "small_low_NSGA2_risk_2000"
    assert run_name({**base, "theta": 1.25}) == "small_low_NSGA2_risk_2000_theta1.25"
    assert all("theta" not in j for e in ("main", "ablation", "baseline", "exact", "additional") for j in jobs(e))


def test_theta_reaches_the_problem_and_the_repair():
    r = run_one(DATA / "main" / "small_low.xlsx", "NSGA2", 2000, pop_size=20, n_gen=2, theta=1.25)
    inst = load_instance(DATA / "main" / "small_low.xlsx")
    assert r["theta"] == 1.25 and feasible_at(inst, r["X"], 1.25).all()


def test_default_runs_store_no_theta(record):
    assert "theta" not in record
