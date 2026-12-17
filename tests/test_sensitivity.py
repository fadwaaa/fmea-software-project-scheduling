import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from scipy.stats import kendalltau
import config
from config import ROOT
from src.instance import Instance, load_instance
from src.metrics import run_front
from src.problem import SchedulingProblem
from src.sensitivity import (SETTINGS, SensitivityError, pool_schedules, risk, check_baseline, kendall,
                             same_lowest_risk, analyse_instance, summary)

from conftest import small_results


def pair(teams, profiles, types="XY"):
    """Two tasks of 2 story points, dependency t0 -> t1 (coupling 0.5), developers given by teams/profiles."""
    return Instance.from_lists(sp=[2, 2], types=list(types), profiles=profiles, experience=["I"] * len(profiles),
                               teams=teams, edges=[(0, 1, .5)])


# ---------- settings ----------
def test_five_alternative_settings_each_change_one_parameter():
    assert len(SETTINGS) == 5
    changed = [(o != config.OMEGA) + (tuple(d) != tuple(config.DETECTION)) for o, d in SETTINGS.values()]
    assert changed == [1] * 5
    assert {o for o, _ in SETTINGS.values()} == {1.5, 3, config.OMEGA}
    assert {tuple(d) for _, d in SETTINGS.values()} == {(1, 1.5, 2), (1, 3, 5), (1, 2, 2), tuple(config.DETECTION)}


# ---------- risk under other parameters (Eq. 11) ----------
def test_omega_scales_only_cross_team_parallel_dependencies():
    inst = pair(teams=[0, 1, 0], profiles=[["X", "Y"]] * 3)
    X = np.array([[0, 1, 0, 0],      # parallel, different teams
                  [0, 2, 0, 0],      # parallel, same team
                  [0, 1, 0, 2]])     # sequential, different teams
    base = risk(inst, X, config.OMEGA, config.DETECTION)
    alt = risk(inst, X, 3.0, config.DETECTION)
    assert base[0] > 0 and alt[0] == pytest.approx(base[0] * 3.0 / config.OMEGA)
    assert alt[1] == base[1] > 0
    assert alt[2] == base[2] == 0


def test_detection_changes_parallel_dependencies_by_coverage_class():
    # developers 0 and 1 know X and Y, developer 2 only Y, developer 3 only X; task 0 is X, task 1 is Y; one team
    inst = pair(teams=[0, 0, 0, 0], profiles=[["X", "Y"], ["X", "Y"], ["Y"], ["X"]])
    X = np.array([[0, 1, 0, 0],      # both developers know both types: 2 skills covered -> D[0]
                  [0, 2, 0, 0],      # dev 2 (of t1) lacks X, dev 0 (of t0) knows Y: 1 covered -> D[1]
                  [3, 2, 0, 0],      # dev 3 lacks Y, dev 2 lacks X: 0 covered -> D[2]
                  [3, 2, 0, 2]])     # sequential: no risk
    base = risk(inst, X, config.OMEGA, (1, 2, 3))
    severity = base[0]                                   # D[0] = 1
    assert base[:3] == pytest.approx([severity, 2 * severity, 3 * severity]) and base[3] == 0
    alt = risk(inst, X, config.OMEGA, (1, 3, 5))
    assert alt == pytest.approx([severity, 3 * severity, 5 * severity, 0])


# ---------- pooling (fronts of 30 seeds, duplicates removed) ----------
def test_duplicate_schedules_across_seeds_are_removed():
    inst = pair(teams=[0, 1], profiles=[["X", "Y"]] * 2)
    p = SchedulingProblem(inst)
    a = np.array([[0, 1, 0, 0.0]])
    b = np.array([[0.4, 0.6, 1e-12, 0.0]])          # same developers after rounding, start equal to 9 decimals
    c = np.array([[0, 1, 0, 2.0]])
    F = lambda X: p.evaluate(X, return_as_dictionary=True)["F"]
    X, Fp = pool_schedules(p, [(a, F(a)), (np.vstack([b, c]), F(np.vstack([b, c])))])
    assert len(X) == 2 and np.array_equal(X[0], a[0]) and np.array_equal(X[1], c[0])
    assert np.array_equal(Fp, F(X))


def test_baseline_must_reproduce_the_saved_risk():
    check_baseline(np.array([1.0, 2.0]), np.array([1.0, 2.0 + 1e-13]), "i")
    with pytest.raises(SensitivityError, match="i"):
        check_baseline(np.array([1.0, 2.0]), np.array([1.0, 2.1]), "i")


# ---------- Kendall tau-b ----------
def test_tau_is_one_when_the_setting_equals_the_baseline():
    b = np.array([3.0, 1.0, 2.0, 2.0, 5.0])
    assert kendall(b, b.copy())[0] == pytest.approx(1.0)


def test_tau_b_with_ties_matches_hand_value_and_scipy():
    x, y = np.array([1, 2, 2, 3.0]), np.array([1, 2, 3, 3.0])
    # 4 concordant, 0 discordant, one tie in x, one tie in y: 4 / sqrt(5 * 5)
    assert kendall(x, y)[0] == pytest.approx(0.8)
    assert kendall(x, y) == pytest.approx(tuple(kendalltau(x, y)))


def test_round_off_does_not_break_ties():
    x = np.array([1.0, 2.0, 2.0 + 1e-12, 3.0])
    assert kendall(x, np.array([1.0, 2.0, 2.0, 3.0]))[0] == pytest.approx(1.0)


@pytest.mark.parametrize("X", [[[0, 1, 0, 0.0]],                       # one pooled schedule
                               [[0, 1, 0, 2.0], [1, 0, 0, 2.0]]])     # constant risk (both sequential: 0)
def test_undefined_tau_raises_naming_instance_and_setting(X):
    inst = pair(teams=[0, 1], profiles=[["X", "Y"]] * 2)
    X = np.array(X)
    F = SchedulingProblem(inst).evaluate(X, return_as_dictionary=True)["F"]
    with pytest.raises(SensitivityError, match=r"tiny.*omega 1\.5"):
        analyse_instance(inst, [(X, F)], "tiny")


def test_zero_risk_schedules_are_counted():
    inst = pair(teams=[0, 1], profiles=[["X", "Y"]] * 2)
    X = np.array([[0, 1, 0, 0.0], [0, 1, 0, 2.0], [1, 0, 0, 2.0]])   # parallel; two sequential (risk 0)
    F = SchedulingProblem(inst).evaluate(X, return_as_dictionary=True)["F"]
    rows = analyse_instance(inst, [(X, F)], "tiny")
    assert all(r["n_zero_risk"] == 2 and r["n_schedules"] == 3 for r in rows)


def test_printed_ranges_never_overstate():
    t = pd.DataFrame(dict(setting=["a", "a", "b", "b"], tau=[0.8449, 0.9951, 0.9004, 0.9996],
                          same_lowest_risk=[True, False, True, True]))
    lines = summary(t)
    assert "0.845-1.000" in lines[0]
    assert "tau 0.845-0.995" in lines[1] and "tau 0.900-1.000" in lines[2]


def test_same_lowest_risk():
    assert same_lowest_risk(np.array([1.0, 2, 3]), np.array([5.0, 6, 7]))
    assert not same_lowest_risk(np.array([1.0, 2, 3]), np.array([5.0, 4, 7]))
    assert same_lowest_risk(np.array([1.0, 1, 3]), np.array([5.0, 4, 7]))   # tied lowest: one of them suffices


# ---------- on small runs made for the tests ----------
def test_baseline_reproduces_saved_risk_of_a_small_run():
    inst = load_instance(config.DATA / "main" / "small_low.xlsx")
    d = np.load(small_results() / "main" / "runs" / "small_low_NSGA2_risk_2000.npz")
    X, F = run_front(d["X"], d["F"], d["G"])
    assert np.allclose(risk(inst, X, config.OMEGA, config.DETECTION), F[:, 0], rtol=1e-9, atol=1e-9)
    rows = analyse_instance(inst, [(X, F)])
    assert len(rows) == 5 and all(r["n_schedules"] == len(X) for r in rows)


def cli(results):
    return subprocess.run([sys.executable, str(ROOT / "run_sensitivity.py"), "--results", str(results)],
                          capture_output=True, text=True, cwd=ROOT)


def nsga2_copy(dst):
    (dst / "main" / "runs").mkdir(parents=True)
    for f in (small_results() / "main" / "runs").glob("*_NSGA2_risk_*.npz"):
        shutil.copy(f, dst / "main" / "runs" / f.name)
    return dst / "main" / "runs"


def test_cli_writes_30_rows(tmp_path):
    nsga2_copy(tmp_path)
    out = cli(tmp_path)
    assert out.returncode == 0, out.stderr
    t = pd.read_csv(tmp_path / "main" / "sensitivity_risk.csv")
    assert list(t.columns) == ["instance", "setting", "omega", "detection", "n_schedules", "n_zero_risk", "tau",
                               "p_value", "same_lowest_risk"]
    assert len(t) == 30 and set(t.instance) == set(config.MAIN_INSTANCES) and t.setting.nunique() == 5
    assert t.tau.between(-1, 1).all() and (t.n_schedules > 1).all()
    assert "tau" in out.stdout and "omega 1.5" in out.stdout
    assert f"{t.tau.min():.3f}-{t.tau.max():.3f}" in out.stdout.splitlines()[0]
    for setting, g in t.groupby("setting"):
        line = next(l for l in out.stdout.splitlines() if l.strip().startswith(setting + " "))
        assert f"tau {g.tau.min():.3f}-{g.tau.max():.3f}" in line
    assert (t.n_zero_risk >= 0).all() and (t.n_zero_risk < t.n_schedules).all()


def test_cli_fails_clearly_when_a_seed_is_missing(tmp_path):
    runs = nsga2_copy(tmp_path)
    (runs / "medium_high_NSGA2_risk_2017.npz").unlink()
    out = cli(tmp_path)
    assert out.returncode == 1 and "Traceback" not in out.stderr
    assert out.stderr.startswith("ERROR") and "medium_high_NSGA2_risk_2017" in out.stderr
    assert not (tmp_path / "main" / "sensitivity_risk.csv").exists()


def test_cli_stops_when_a_run_does_not_match_its_file_name(tmp_path):
    runs = nsga2_copy(tmp_path)
    f = runs / "small_low_NSGA2_risk_2000.npz"
    d = dict(np.load(f))
    d["seed"] = np.array(2001)
    np.savez_compressed(f, **d)
    out = cli(tmp_path)
    lines = out.stderr.strip().splitlines()
    assert out.returncode == 1 and len(lines) == 1 and lines[0].startswith("ERROR")
    assert "small_low_NSGA2_risk_2000.npz" in lines[0] and "seed" in lines[0]
    assert not (tmp_path / "main" / "sensitivity_risk.csv").exists()


def test_cli_stops_when_the_baseline_risk_disagrees_with_the_saved_one(tmp_path):
    runs = nsga2_copy(tmp_path)
    f = runs / "small_high_NSGA2_risk_2005.npz"
    d = dict(np.load(f))
    d["F"][:, 0] += 1.0
    np.savez_compressed(f, **d)
    out = cli(tmp_path)
    lines = out.stderr.strip().splitlines()
    assert out.returncode == 1 and len(lines) == 1 and "small_high" in lines[0]
    assert not (tmp_path / "main" / "sensitivity_risk.csv").exists()


def test_cli_stops_when_tau_is_undefined(tmp_path):
    runs = nsga2_copy(tmp_path)
    d0 = dict(np.load(runs / "small_low_NSGA2_risk_2000.npz"))
    k = int(np.flatnonzero((d0["G"] <= 0).all(1))[0])
    for f in runs.glob("small_low_NSGA2_risk_*.npz"):     # every seed keeps one and the same schedule
        d = dict(np.load(f))
        d.update(X=d0["X"][k:k + 1], F=d0["F"][k:k + 1], G=d0["G"][k:k + 1])
        np.savez_compressed(f, **d)
    out = cli(tmp_path)
    lines = out.stderr.strip().splitlines()
    assert out.returncode == 1 and len(lines) == 1 and lines[0].startswith("ERROR")
    assert "small_low" in lines[0] and "omega 1.5" in lines[0]
    assert not (tmp_path / "main" / "sensitivity_risk.csv").exists()


def test_cli_error_mentions_an_old_csv_and_leaves_it(tmp_path):
    runs = nsga2_copy(tmp_path)
    (runs / "large_low_NSGA2_risk_2029.npz").unlink()
    (tmp_path / "main").mkdir(exist_ok=True)
    (tmp_path / "main" / "sensitivity_risk.csv").write_text("old")
    out = cli(tmp_path)
    lines = out.stderr.strip().splitlines()
    assert out.returncode == 1 and len(lines) == 1 and "old sensitivity_risk.csv left unchanged" in lines[0]
    assert (tmp_path / "main" / "sensitivity_risk.csv").read_text() == "old"
