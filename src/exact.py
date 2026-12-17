import itertools
import numpy as np
from config import EPS
from src.fronts import nondominated


def _earliest_starts(M, n_iter):
    """Longest-path relaxation for many arc matrices at once: M[q, a, b] = minimum gap s_b - s_a (-inf: none).
    Returns the earliest starts and whether each system settled (False: contradictory constraints)."""
    S = np.zeros(M.shape[:2])
    for _ in range(n_iter):
        new = np.maximum(S, (S[:, :, None] + M).max(1))
        settled = (new <= S + EPS).all(1)
        if settled.all():
            break
        S = new
    return S, settled


def exact_front(problem):
    inst, th = problem.inst, problem.theta
    n, src, tgt, cyc = inst.n_tasks, inst.src, inst.tgt, inst.is_cyclic
    candidates = []
    for A in itertools.product(*[np.flatnonzero(inst.skill[t]) for t in range(n)]):
        A = np.array(A)
        d = inst.duration[np.arange(n), A]
        if any(A[i] == A[j] or min(d[i], d[j]) < th - EPS for i, j in zip(src[cyc], tgt[cyc])):
            continue                                       # cyclic tasks must be able to overlap
        per_dev = [np.flatnonzero(A == x) for x in range(inst.n_devs)]
        orders = [sum((list(zip(o, o[1:])) for o in os_), [])
                  for os_ in itertools.product(*[list(itertools.permutations(ts)) for ts in per_dev])]
        O = np.full((len(orders), n, n), -np.inf)          # same-developer order arcs
        for q, o in enumerate(orders):
            for a, b in o:
                O[q, a, b] = d[a]
        can = [k for k in np.flatnonzero(~cyc)
               if A[src[k]] != A[tgt[k]] and min(d[src[k]], d[tgt[k]]) >= th - EPS]
        for size in range(len(can) + 1):
            for par in itertools.combinations(can, size):
                B = np.full((n, n), -np.inf)                # dependency arcs
                for k, (i, j) in enumerate(zip(src, tgt)):
                    if cyc[k] or k in par:
                        B[i, j] = max(B[i, j], th - d[j])
                        B[j, i] = max(B[j, i], th - d[i])
                    else:
                        B[i, j] = max(B[i, j], d[i])
                S, ok = _earliest_starts(np.maximum(O, B), n + 2)
                if ok.any():
                    span = np.where(ok, (S + d).max(1), np.inf)
                    candidates.append(np.r_[A, S[int(np.argmin(span))]])
    X = np.array(candidates, float)
    out = problem.evaluate(X, return_as_dictionary=True)
    X, F = X[(out["G"] <= 0).all(1)], out["F"][(out["G"] <= 0).all(1)]
    keep = nondominated(F)
    return X[keep], F[keep]
