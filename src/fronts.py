import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


def nondominated(F, decimals=6):
    """Indices of the distinct non-dominated rows of F (objective vectors equal to `decimals` count once;
    the first occurrence is kept). Dominance is also checked on the rounded values, so that round-off cannot keep a point."""
    F = np.asarray(F, float)
    _, first = np.unique(F.round(decimals), axis=0, return_index=True)
    first = np.sort(first)
    keep = NonDominatedSorting().do(F[first].round(decimals), only_non_dominated_front=True)
    return first[np.sort(keep)]
