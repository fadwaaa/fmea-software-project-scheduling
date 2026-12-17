import numpy as np
import pytest
from pymoo.optimize import minimize
from config import DATA, POP_SIZE
from src.instance import load_instance
from src.problem import SchedulingProblem
from src.repair import ScheduleRepair
from src.algorithms import SkillCompatibleSampling, build_algorithm


@pytest.fixture(scope="module")
def small():
    return SchedulingProblem(load_instance(DATA / "main" / "small_low.xlsx"))


def test_sampling_draws_skilled_developers_and_starts_within_bounds(small):
    X = SkillCompatibleSampling()._do(small, 200, random_state=np.random.default_rng(0))
    A = X[:, :small.n_tasks].astype(int)
    assert (X[:, :small.n_tasks] == A).all()
    assert small.inst.skill[np.arange(small.n_tasks), A].all()
    assert (X[:, small.n_tasks:] >= 0).all() and (X[:, small.n_tasks:] <= small.xu[small.n_tasks:]).all()


def test_sampling_uses_only_pymoo_random_state(small):
    np.random.seed(1); a = SkillCompatibleSampling()._do(small, 20, random_state=np.random.default_rng(3))
    np.random.seed(2); b = SkillCompatibleSampling()._do(small, 20, random_state=np.random.default_rng(3))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("name", ["NSGA2", "NSGA3", "SMSEMOA"])
def test_algorithms_use_the_settings_of_the_paper(small, name):
    alg = build_algorithm(name, small)
    assert alg.pop_size == POP_SIZE
    assert alg.mating.crossover.prob.value == 0.9 and alg.mating.crossover.eta.value == 20
    assert alg.mating.mutation.prob.value == 0.9 and alg.mating.mutation.eta.value == 20
    assert isinstance(alg.repair, ScheduleRepair) and isinstance(alg.initialization.repair, ScheduleRepair)
    assert alg.eliminate_duplicates is not None and type(alg.eliminate_duplicates).__name__ == "DefaultDuplicateElimination"


def test_nsga3_uses_496_das_dennis_directions(small):
    assert build_algorithm("NSGA3", small).ref_dirs.shape == (496, 3)


def run(problem, name, seed, pop=20, gen=5):
    return minimize(problem, build_algorithm(name, problem, pop_size=pop), ("n_gen", gen), seed=seed)


@pytest.mark.parametrize("name", ["NSGA2", "NSGA3", "SMSEMOA"])
def test_same_seed_gives_the_same_run(small, name):
    np.random.seed(1); a = run(small, name, 2000)
    np.random.seed(2); b = run(small, name, 2000)
    assert np.array_equal(a.pop.get("X"), b.pop.get("X"))


@pytest.mark.parametrize("name", ["NSGA2", "NSGA3", "SMSEMOA"])
def test_every_generation_evaluates_a_full_population(small, name):
    # same evaluation budget: pop_size offspring per generation despite duplicate elimination -> pop * n_gen evaluations
    assert run(small, name, 2001).algorithm.evaluator.n_eval == 20 * 5


def test_constraint_violation_is_the_unweighted_sum_of_positive_violations(small):
    # CV = sum of max(0, G), no scaling, eps 0
    X = np.random.default_rng(0).uniform(small.xl, small.xu, (30, small.n_var))
    out = small.evaluate(X, return_as_dictionary=True)
    from pymoo.core.population import Population
    from pymoo.core.evaluator import Evaluator
    pop = Evaluator().eval(small, Population.new(X=X))
    assert np.allclose(pop.get("CV")[:, 0], np.maximum(out["G"], 0).sum(1))


def test_repaired_runs_are_feasible_in_every_generation(small):
    seen = []
    minimize(small, build_algorithm("NSGA2", small, pop_size=20), ("n_gen", 5), seed=2002,
             callback=lambda alg: seen.append((alg.pop.get("CV")[:, 0] <= 0).all()))
    assert all(seen)


def test_unknown_algorithm_name_is_rejected(small):
    with pytest.raises(ValueError, match="unknown algorithm"):
        build_algorithm("MOEAD", small)
