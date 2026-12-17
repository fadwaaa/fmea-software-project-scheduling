import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.core.sampling import Sampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.util.ref_dirs import get_reference_directions
import config
from src.repair import ScheduleRepair


class SkillCompatibleSampling(Sampling):
    """Random first population: a random skill-compatible developer per task and a start time uniform on
    [0, xu], drawn from pymoo's random_state (reproducible from the seed)."""

    def _do(self, problem, n_samples, random_state=None, **kwargs):
        n = problem.n_tasks
        X = np.empty((n_samples, problem.n_var))
        for t in range(n):
            X[:, t] = random_state.choice(np.flatnonzero(problem.inst.skill[t]), n_samples)
        X[:, n:] = random_state.uniform(0.0, problem.xu[n:], (n_samples, n))
        return X


def build_algorithm(name, problem, pop_size=config.POP_SIZE):
    common = dict(pop_size=pop_size, sampling=SkillCompatibleSampling(),
                  crossover=SBX(prob=config.SBX_PROB, eta=config.SBX_ETA),
                  mutation=PM(prob=config.PM_PROB, eta=config.PM_ETA),
                  repair=ScheduleRepair(problem), eliminate_duplicates=True)
    if name == "NSGA2":
        return NSGA2(**common)
    if name == "NSGA3":
        ref_dirs = get_reference_directions("das-dennis", problem.n_obj, n_partitions=config.NSGA3_PARTITIONS)
        return NSGA3(ref_dirs=ref_dirs, **common)
    if name == "SMSEMOA":
        return SMSEMOA(**common)
    raise ValueError(f"unknown algorithm {name!r}; expected one of {config.ALGORITHMS}")
