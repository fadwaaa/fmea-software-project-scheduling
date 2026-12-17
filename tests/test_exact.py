import numpy as np
import pytest
from config import DATA
from src.instance import load_instance
from src.problem import SchedulingProblem
from src.repair import ScheduleRepair
from src.exact import exact_front
from src.runner import jobs

PATH = DATA / "exact" / "exact.xlsx"


@pytest.fixture(scope="module")
def front():
    p = SchedulingProblem(load_instance(PATH))
    return p, *exact_front(p)


def test_tiny_instance_has_8_tasks_and_3_developers():
    inst = load_instance(PATH)
    assert (inst.n_tasks, inst.n_devs) == (8, 3)


def test_exact_front_points_are_feasible_schedules_with_their_evaluated_objectives(front):
    p, X, F = front
    out = p.evaluate(X, return_as_dictionary=True)
    assert (out["G"] <= 0).all() and np.allclose(out["F"], F)


def test_exact_front_is_nondominated_and_has_trade_offs(front):
    _, _, F = front
    worse = [(np.all(F <= f, 1) & np.any(F < f, 1)).any() for f in F]
    assert not any(worse) and len(F) >= 3


def test_no_repaired_random_schedule_beats_the_exact_front(front):
    p, _, F = front
    rng = np.random.default_rng(0)
    X = ScheduleRepair(p)._do(p, rng.uniform(p.xl, p.xu, (5000, p.n_var)), random_state=rng)
    G = p.evaluate(X, return_as_dictionary=True)
    S = G["F"][(G["G"] <= 0).all(1)]
    tol = 1e-9
    beats = [(np.all(s <= F + tol, 1) & np.any(s < F - tol, 1)).any() for s in S]
    assert not any(beats)


def test_exact_jobs_are_three_algorithms_times_ten_seeds():
    assert len(jobs("exact")) == 30
