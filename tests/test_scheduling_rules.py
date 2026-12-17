import pytest
from src.scheduling_rules import overlap, is_sequential, is_parallel, acyclic_violation, cyclic_violation

TH = 1.0
# name, source [s, f], target [s, f], expected arrangement, expected acyclic violation
ACYCLIC = [
    ("sequential with a gap", (0, 3), (4, 6), "sequential", 0.0),
    ("target starts when source finishes", (0, 3), (3, 5), "sequential", 0.0),
    ("reversed and disjoint", (3, 5), (0, 2), "infeasible", 2.0),
    ("reversed and touching", (3, 5), (0, 3), "infeasible", 1.0),
    ("overlap below threshold", (0, 3), (2.5, 5), "infeasible", 0.5),
    ("overlap equal to threshold", (0, 3), (2, 5), "parallel", 0.0),
    ("worked example, reversed start", (6, 9), (0, 7), "parallel", 0.0),
    ("reversed start below threshold", (6.5, 9), (0, 7), "infeasible", 0.5),
    ("target contained in source", (0, 6), (2, 4), "parallel", 0.0),
    ("short source contained in target", (1, 1 + 2 / 3), (0, 3), "infeasible", 1 / 3),
]


def arrangement(src, tgt):
    if is_sequential(src[1], tgt[0]):
        return "sequential"
    return "parallel" if is_parallel(overlap(*src, *tgt), TH) else "infeasible"


@pytest.mark.parametrize("name,src,tgt,expected,_", ACYCLIC)
def test_acyclic_arrangement(name, src, tgt, expected, _):
    assert arrangement(src, tgt) == expected


@pytest.mark.parametrize("name,src,tgt,_,violation", ACYCLIC)
def test_acyclic_violation_is_zero_exactly_when_feasible(name, src, tgt, _, violation):
    assert acyclic_violation(*src, *tgt, TH) == pytest.approx(violation)


@pytest.mark.parametrize("src,tgt,violation", [((0, 3), (2, 5), 0.0), ((0, 3), (2.5, 5), 0.5), ((0, 2), (3, 5), 2.0)])
def test_cyclic_violation_requires_overlap(src, tgt, violation):
    assert cyclic_violation(*src, *tgt, TH) == pytest.approx(violation)


def test_threshold_is_a_parameter():
    assert is_parallel(overlap(0, 3, 2.5, 5), 0.5) and not is_parallel(overlap(0, 3, 2.5, 5), 1.0)


def test_overlap_just_below_theta_is_infeasible():
    # dependency rules: source 0-3, target 2.01-5: overlap 0.99 < theta = 1 and not sequential
    from src.scheduling_rules import acyclic_violation
    assert acyclic_violation(0.0, 3.0, 2.01, 5.0, 1.0) == pytest.approx(0.01)
