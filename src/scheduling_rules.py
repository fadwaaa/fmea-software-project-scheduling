import numpy as np
from config import EPS


def overlap(s_i, f_i, s_j, f_j):
    return np.minimum(f_i, f_j) - np.maximum(s_i, s_j)


def is_sequential(f_i, s_j):
    return f_i <= s_j + EPS


def is_parallel(o, theta):
    return o >= theta - EPS


def _clean(v):
    return np.where(v <= EPS, 0.0, v) if np.ndim(v) else (0.0 if v <= EPS else float(v))


def acyclic_violation(s_i, f_i, s_j, f_j, theta):
    """Distance to the closer admissible arrangement: 0 if and only if Eq. (4) or Eq. (6) holds."""
    to_sequential = np.maximum(0.0, f_i - s_j)
    to_parallel = np.maximum(0.0, theta - overlap(s_i, f_i, s_j, f_j))
    return _clean(np.minimum(to_sequential, to_parallel))


def cyclic_violation(s_i, f_i, s_j, f_j, theta):
    """0 if and only if Eq. (6) holds."""
    return _clean(np.maximum(0.0, theta - overlap(s_i, f_i, s_j, f_j)))
