import numpy as np
import pytest
from config import BASELINE_SEEDS, DATA, MAIN_INSTANCES
from src.instance import load_instance
from src.problem import SchedulingProblem
from src.baseline import SerialScheduleGenerator
from src.fronts import nondominated
from src.runner import jobs, run_one


def problem(name):
    return SchedulingProblem(load_instance(DATA / "main" / f"{name}.xlsx"))


@pytest.mark.parametrize("name", MAIN_INSTANCES)
def test_baseline_schedules_are_feasible(name):
    p = problem(name)
    X = SerialScheduleGenerator(p).sample(50, np.random.default_rng(0))
    out = {}
    p._evaluate(X, out)
    assert (out["G"] <= 0).all()


def test_acyclic_dependencies_are_sequential_in_the_baseline():
    p = problem("medium_high")
    X = SerialScheduleGenerator(p).sample(20, np.random.default_rng(1))
    _, S, _, F = p.decode(X)
    a = p.acyc
    assert (F[:, p.inst.src[a]] <= S[:, p.inst.tgt[a]] + 1e-9).all()


def test_baseline_is_reproducible_from_its_seed():
    p = problem("small_high")
    g = SerialScheduleGenerator(p)
    assert np.array_equal(g.sample(10, np.random.default_rng(5)), g.sample(10, np.random.default_rng(5)))


def test_baseline_run_uses_the_evaluation_budget_and_keeps_its_front():
    r = run_one(DATA / "main" / "small_low.xlsx", "BASELINE", 2000, pop_size=50, n_gen=4)
    assert r["n_eval"] == 200 and len(r["feasible_per_generation"]) == 4
    assert (r["feasible_per_generation"] == 50).all()
    assert len(nondominated(r["F"])) == len(r["F"])


def test_nondominated_keeps_distinct_nondominated_points_only():
    F = np.array([[1, 2, 3], [1, 2, 3], [2, 2, 3], [0, 5, 1]], float)
    assert sorted(nondominated(F).tolist()) == [0, 3]


def test_baseline_jobs_cover_six_instances_and_ten_seeds():
    js = jobs("baseline")
    assert len(js) == 60 and {j["seed"] for j in js} == set(BASELINE_SEEDS)


def test_nondominated_ignores_advantages_that_are_only_round_off():
    # the first point is better in the last objective by round-off only, and worse in the first: it is dominated
    F = np.array([[241.96, 32.0, 4.6405], [236.69, 32.0, 4.6405 + 7e-15]])
    assert nondominated(F).tolist() == [1]
