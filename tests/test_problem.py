import numpy as np
import pytest
from src.instance import Instance
from src.problem import SchedulingProblem


def worked_example():
    # worked example of the model: cycles t1<->t2 and t1->t2->t3->t1, t4 depends on t3; coupling 0.5, 2 time units, same team
    return Instance.from_lists(sp=[2, 2, 2, 2], types=list("XXXX"), profiles=[["X"]] * 4, experience=["I"] * 4,
                               teams=[0] * 4, edges=[(0, 1, .5), (1, 0, .5), (1, 2, .5), (2, 0, .5), (2, 3, .5)])


def evaluate(problem, X):
    out = {}
    problem._evaluate(np.atleast_2d(np.asarray(X, float)), out)
    return out["F"], out["G"]


def test_worked_example_gives_cr_16():
    p = SchedulingProblem(worked_example())
    F, G = evaluate(p, [0, 1, 2, 3, 0, 0, 0, 2])   # t1-t3 in parallel on distinct developers, t4 after t3
    assert F[0, 0] == pytest.approx(16.0) and G.sum() == 0


def test_identical_intervals_on_one_developer_violate_exclusivity():
    p = SchedulingProblem(worked_example())
    _, G = evaluate(p, [0, 1, 2, 0, 0, 0, 0, 0])   # t4 on developer 0 with the same interval as t1
    assert G[0, p.exclusivity].sum() > 0


def test_touching_intervals_on_one_developer_are_allowed():
    p = SchedulingProblem(worked_example())
    _, G = evaluate(p, [0, 1, 2, 2, 0, 0, 0, 2])
    assert G.sum() == 0


def test_without_risk_objective_has_two_objectives():
    p = SchedulingProblem(worked_example(), objectives="none")
    F, _ = evaluate(p, [0, 1, 2, 3, 0, 0, 0, 2])
    assert p.n_obj == 2 and F.shape == (1, 2)


def test_overlap_count_objective_counts_parallel_dependencies():
    p = SchedulingProblem(worked_example(), objectives="count")
    F, _ = evaluate(p, [0, 1, 2, 3, 0, 0, 0, 2])
    assert F[0, 0] == 4


def test_developer_genes_are_rounded_to_nearest():
    p = SchedulingProblem(worked_example())
    A, *_ = p.decode(np.array([[0.6, 1.4, 1.5, 2.49, 0, 0, 0, 2]]))
    assert list(A[0]) == [1, 1, 2, 2]


def test_overlap_of_exactly_theta_despite_round_off_is_parallel():
    """A task inside another overlaps it by exactly its duration; with duration = theta the computer may store
    slightly less (the round-off tolerance 1e-9 makes it parallel)."""
    theta = 4 / 3
    s_a = 95.04636963259352
    f_a = s_a + theta
    o = min(f_a, 200.0) - max(s_a, 0.0)
    assert o < theta                       # 1.3333333333333286: round-off
    from src.scheduling_rules import is_parallel
    assert is_parallel(o, theta)


def test_task_during_an_unavailable_period_violates_the_calendar():
    # Eq. (18): developer 0 unavailable on [0, 2]; t4 on developer 0 at [1, 3] overlaps it by 1
    p = SchedulingProblem(worked_example(), calendar=[[(0.0, 2.0)], [], [], []])
    _, G = evaluate(p, [1, 2, 3, 0, 0, 0, 0, 1])
    assert G[0, -p.n_tasks:].tolist() == [0, 0, 0, 1.0]


def test_task_touching_an_unavailable_period_respects_the_calendar():
    p = SchedulingProblem(worked_example(), calendar=[[(0.0, 2.0)], [], [], []])
    _, G = evaluate(p, [1, 2, 3, 0, 0, 0, 0, 2])
    assert G[0, -p.n_tasks:].sum() == 0


def test_identical_intervals_on_different_developers_are_allowed():
    # same-developer exclusivity: t1-t3 share the interval [0, 2] on developers 0, 1, 2
    p = SchedulingProblem(worked_example())
    _, G = evaluate(p, [0, 1, 2, 3, 0, 0, 0, 2])
    assert G[0, p.exclusivity].sum() == 0
