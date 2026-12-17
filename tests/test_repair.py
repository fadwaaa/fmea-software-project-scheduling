import numpy as np
import pytest
from config import DATA, MAIN_INSTANCES
from src.instance import Instance, load_instance
from src.problem import SchedulingProblem
from src.repair import ScheduleRepair, InfeasibleInstanceError


def two_tasks(edges, profiles=(["X"], ["X"]), experience=("I", "I"), sp=(3, 3)):
    inst = Instance.from_lists(sp=list(sp), types=["X", "X"], profiles=list(profiles), experience=list(experience),
                               teams=[0] * len(profiles), edges=edges)
    return SchedulingProblem(inst)


def repair(problem, X, seed=0):
    return ScheduleRepair(problem)._do(problem, np.atleast_2d(np.asarray(X, float)), random_state=np.random.default_rng(seed))


def random_population(problem, n, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(problem.xl, problem.xu, (n, problem.n_var))


@pytest.mark.parametrize("name", MAIN_INSTANCES)
def test_repaired_random_schedules_are_feasible(name):
    p = SchedulingProblem(load_instance(DATA / "main" / f"{name}.xlsx"))
    X = repair(p, random_population(p, 30, 1))
    out = {}
    p._evaluate(X, out)
    assert (out["G"] <= 0).all()


def test_repaired_start_times_stay_within_bounds():
    p = SchedulingProblem(load_instance(DATA / "main" / "large_high.xlsx"))
    X = repair(p, random_population(p, 30, 2))
    assert (X >= p.xl - 1e-9).all() and (X <= p.xu + 1e-9).all()


def test_proposed_overlap_of_at_least_theta_stays_parallel():
    p = two_tasks([(0, 1, .5)])
    X = repair(p, [0, 1, 0.0, 1.0])            # task 0 on [0, 3], task 1 on [1, 4]: overlap 2
    assert list(X[0, 2:]) == [0.0, 0.0]         # earliest time that keeps the overlap >= theta (here 3)


def test_proposed_small_overlap_becomes_sequential():
    p = two_tasks([(0, 1, .5)])
    X = repair(p, [0, 1, 0.0, 2.5])            # overlap 0.5 < theta: task 1 waits for task 0
    assert list(X[0, 2:]) == [0.0, 3.0]


def test_tasks_move_to_earliest_time_on_their_developer():
    p = two_tasks([])                          # independent tasks on the same developer
    X = repair(p, [0, 0, 5.0, 6.0])
    assert list(X[0, 2:]) == [0.0, 3.0]


def test_developer_without_the_skill_is_replaced_by_a_skilled_one():
    p = two_tasks([], profiles=(["X"], ["Y"]))
    X = repair(p, [1, 1, 0.0, 0.0])
    assert list(X[0, :2]) == [0, 0]


def test_developer_genes_are_rounded_to_nearest():
    p = two_tasks([], profiles=(["X"], ["X"], ["X"]), experience=("I", "I", "I"))
    X = repair(p, [1.6, 0.4, 0.0, 0.0])
    assert list(X[0, :2]) == [2, 0]


def test_cyclic_tasks_get_distinct_developers_and_overlap():
    p = two_tasks([(0, 1, .5), (1, 0, .5)])
    X = repair(p, [0, 0, 0.0, 10.0])
    out = {}
    p._evaluate(X, out)
    assert X[0, 0] != X[0, 1] and (out["G"] <= 0).all()


def test_qualifying_cycle_developers_are_kept():
    p = two_tasks([(0, 1, .5), (1, 0, .5)], profiles=(["X"], ["X"], ["X"]), experience=("I", "I", "I"))
    X = repair(p, [2, 0, 0.0, 0.0])
    assert list(X[0, :2]) == [2, 0]


def test_cycle_reassignment_keeps_as_many_current_developers_as_possible():
    # both tasks on developer 1: options sharing one developer are preferred over (0, 2) / (2, 0)
    p = two_tasks([(0, 1, .5), (1, 0, .5)], profiles=(["X"], ["X"], ["X"]), experience=("I", "I", "I"))
    for seed in range(10):
        X = repair(p, [1, 1, 0.0, 0.0], seed=seed)
        assert 1 in X[0, :2] and X[0, 0] != X[0, 1]


def test_cycle_without_suitable_developers_raises_a_clear_error():
    p = two_tasks([(0, 1, .5), (1, 0, .5)], profiles=(["X"], ["Y"]))
    with pytest.raises(InfeasibleInstanceError):
        ScheduleRepair(p)


def test_cycle_with_tasks_shorter_than_theta_raises_a_clear_error():
    p = two_tasks([(0, 1, .5), (1, 0, .5)], experience=("A", "A"), sp=(1, 1))   # 2/3 < theta
    with pytest.raises(InfeasibleInstanceError):
        ScheduleRepair(p)


@pytest.mark.parametrize("name", MAIN_INSTANCES)
def test_common_start_fallback_for_cyclic_groups_gives_feasible_schedules(name, monkeypatch):
    """The fallback (common start for a cyclic group) is never reached on the data; force it."""
    monkeypatch.setattr(ScheduleRepair, "ALIGN_ITERATIONS", 0)
    p = SchedulingProblem(load_instance(DATA / "main" / f"{name}.xlsx"))
    X = repair(p, random_population(p, 30, 4))
    out = {}
    p._evaluate(X, out)
    assert (out["G"] <= 0).all()


def test_repair_without_random_state_raises_a_clear_error():
    p = two_tasks([])
    with pytest.raises(ValueError):
        ScheduleRepair(p)._do(p, np.array([[0, 0, 0.0, 0.0]]))


def test_start_times_never_exceed_the_upper_bound_despite_round_off():
    rng = np.random.default_rng(0)
    for _ in range(200):     # one beginner, everything sequential: the tightest case
        n = int(rng.integers(2, 40))
        inst = Instance.from_lists(sp=list(rng.choice([0.5, 1, 2, 3, 5, 8, 13], n)), types=["X"] * n,
                                   profiles=[["X"]], experience=["B"], teams=[0], edges=[(0, 1, .5)])
        p = SchedulingProblem(inst)
        X = repair(p, random_population(p, 5, 1))
        assert (X[:, n:] <= p.xu[n:]).all()


def test_same_random_state_seed_gives_same_repair():
    p = SchedulingProblem(load_instance(DATA / "main" / "small_low.xlsx"))
    X = random_population(p, 20, 3)
    assert np.array_equal(repair(p, X, seed=5), repair(p, X, seed=5))


def test_repair_does_not_use_the_global_numpy_generator():
    p = SchedulingProblem(load_instance(DATA / "main" / "small_low.xlsx"))
    X = random_population(p, 20, 3)
    np.random.seed(1); a = repair(p, X, seed=5)
    np.random.seed(2); b = repair(p, X, seed=5)
    assert np.array_equal(a, b)
