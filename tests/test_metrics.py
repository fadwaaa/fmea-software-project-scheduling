import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD
from config import ROOT
from src.metrics import (MetricsError, run_front, reference_front, bounds, normalise, hv_reference, score, ranking,
                         reference_sensitivity, baseline_analysis, exact_analysis, additional_analysis,
                         condition, _additional_summary)


def front_run(instance, algorithm, seed, F):
    F = np.asarray(F, float)
    return dict(instance=instance, algorithm=algorithm, seed=seed, X=np.arange(len(F) * 2.0).reshape(-1, 2), F=F)


# ---------- HV reference value r ----------
@pytest.mark.parametrize("m, r", [(1.3, 1.4), (1.25, 1.3), (1.0, 1.1), (0.4, 1.1), (1.05, 1.1), (2.0, 2.1)])
def test_r_is_the_smallest_one_decimal_value_above_the_worst_best_point(m, r):
    fronts = [np.array([[m, 0.0, 0.0], [m + 0.5, 0.0, 0.0]]), np.array([[0.2, 0.1, 0.0]])]
    assert hv_reference(fronts) == r


def test_point_on_the_box_boundary_forces_r_up():
    # 13 * 0.1 = 1.3000000000000003 and 1.2999999999999998 both lie on the boundary 1.3
    assert hv_reference([np.array([[13 * 0.1, 0.0, 0.0]])]) == 1.4
    assert hv_reference([np.array([[1.2999999999999998, 0.0, 0.0]])]) == 1.4


def test_r_uses_the_best_point_of_each_run_and_the_worst_run():
    fronts = [np.array([[1.27, 0.0, 0.0], [0.5, 0.5, 0.5]]),      # best point max 0.5
              np.array([[1.27, 1.21, 0.0]])]                        # only point, max 1.27
    r = hv_reference(fronts)
    assert r == 1.3 and isinstance(r, float) and round(r, 1) == r


def test_r_needs_a_point_in_every_run():
    with pytest.raises(ValueError):
        hv_reference([np.empty((0, 3))])


# ---------- fronts and normalisation ----------
def test_empty_front_error_names_the_runs():
    runs = [front_run("i", "A", 1, [[0, 1, 1], [1, 0, 0]]), front_run("i", "B", 7, np.empty((0, 3))),
            front_run("i", "C", 9, np.empty((0, 3)))]
    with pytest.raises(MetricsError, match=r"i B 7.*i C 9"):
        score(runs)


def test_constant_objective_raises_metrics_error():
    with pytest.raises(MetricsError):
        bounds(np.array([[1, 2, 3], [2, 1, 3]], float), "i")


def test_front_rule_drops_infeasible_dominated_and_duplicate_rows():
    F = np.array([[1, 1, 1], [0, 0, 0], [2, 2, 2], [1, 1, 1], [0, 5, 0], [0, 5, 0]], float)
    G = np.array([[0, 0], [0.1, 0], [0, -1], [0, 0], [-1, 0], [0, -2]], float)
    X = np.arange(12.0).reshape(6, 2)
    Xf, Ff = run_front(X, F, G)
    assert Ff.tolist() == [[1, 1, 1], [0, 5, 0]]
    assert Xf.tolist() == [X[0].tolist(), X[4].tolist()]


def test_reference_front_is_the_nondominated_union():
    a = front_run("i", "A", 1, [[0, 2, 1], [2, 0, 1]])
    b = front_run("i", "B", 1, [[0, 2, 1], [1, 1, 0], [3, 3, 3]])
    X, F = reference_front([(a["X"], a["F"]), (b["X"], b["F"])])
    assert sorted(F.tolist()) == [[0, 2, 1], [1, 1, 0], [2, 0, 1]] and len(X) == 3


def test_reference_front_maps_to_unit_box():
    R = np.array([[2, 10, 5], [4, 6, 7], [3, 8, 6]], float)
    lo, span = bounds(R)
    assert lo.tolist() == [2, 6, 5] and span.tolist() == [2, 4, 2]
    N = normalise(R, lo, span)
    assert N.min(0).tolist() == [0, 0, 0] and N.max(0).tolist() == [1, 1, 1]


def test_constant_objective_in_reference_front_stops_with_a_clear_error():
    R = np.array([[2, 10, 5], [4, 6, 5], [3, 8, 5]], float)
    with pytest.raises(ValueError, match="small_low.*objective 3"):
        bounds(R, "small_low")


# ---------- HV and IGD ----------
@pytest.fixture
def example():
    a = front_run("i", "A", 1, [[1, 4, 2], [3, 1, 2]])
    b = front_run("i", "B", 1, [[2, 2, 1], [5, 5, 5]])
    c = front_run("i", "C", 1, [[1, 4, 2], [3, 1, 2], [2, 2, 1]])   # identical to the reference front
    return [a, b, c]


def test_hv_and_igd_agree_with_direct_pymoo_calls(example):
    rows, r, refs = score(example)
    R = np.array([[1, 4, 2], [3, 1, 2], [2, 2, 1]], float)
    lo, span = R.min(0), R.max(0) - R.min(0)
    norm = [(run["F"] - lo) / span for run in example]
    assert max(min(n.max(1)) for n in norm) == 1.0      # A's best point touches the box: r = 1.1
    assert r == 1.1
    for run, n, (_, row) in zip(example, norm, rows.iterrows()):
        assert row.hv == pytest.approx(HV(ref_point=np.full(3, r))(n))
        assert row.igd == pytest.approx(IGD((R - lo) / span)(n))
        assert row.n_front == len(run["F"])
    assert rows.igd.iloc[2] == 0
    assert sorted(refs["i"]["F"].tolist()) == sorted(R.tolist())


def test_build_restricts_the_runs_that_make_the_reference(example):
    rows, _, refs = score(example, build=lambda run: run["algorithm"] in ("A", "B"))
    assert sorted(refs["i"]["F"].tolist()) == [[1, 4, 2], [2, 2, 1], [3, 1, 2]]
    assert len(rows) == 3 and rows.igd.iloc[2] == 0
    with pytest.raises(ValueError, match="instance i: objective 3"):   # A alone: objective 3 constant
        score(example, build=lambda run: run["algorithm"] == "A")


# ---------- reference-front sensitivity ----------
def test_reference_sensitivity_r_comes_from_the_remaining_algorithms_only():
    runs = [front_run("i", "A", 1, [[0, 1, 1], [1, 0, 0]]), front_run("i", "B", 1, [[0.5, 0.5, 0.5]]),
            front_run("i", "C", 1, [[3, 3, 3]])]
    assert score(runs)[1] == 3.1
    rows, r, _ = score(runs, build=lambda run: run["algorithm"] != "C")
    assert r == 1.1 and rows.hv.iloc[2] == 0


def test_reference_sensitivity_records_the_r_of_each_exclusion():
    runs = synthetic_main()
    rs = reference_sensitivity(runs).attrs["r"]
    assert set(rs) == {"NSGA2", "NSGA3", "SMSEMOA"}
    for a, r in rs.items():
        assert r == score(runs, build=lambda run: run["algorithm"] != a)[1]
    assert rs["SMSEMOA"] != score(runs)[1]       # without the worst algorithm the box shrinks


def synthetic_main(instances=("i1",), seeds=range(3)):
    runs = []
    for inst in instances:
        for s in seeds:
            e = 0.01 * s
            runs.append(front_run(inst, "NSGA2", s, [[0 + e, 2, 2], [2, 0 + e, 2], [2, 2, 0 + e]]))   # dominant
            runs.append(front_run(inst, "NSGA3", s, [[1, 3, 3], [3, 1 + e, 3], [3, 3, 1]]))
            runs.append(front_run(inst, "SMSEMOA", s, [[2, 4, 4], [4, 2, 4], [4, 4, 2 + e]]))
    return runs


def test_excluding_a_non_dominant_algorithm_keeps_the_ranking():
    table = reference_sensitivity(synthetic_main())
    kept = table[table.excluded != "NSGA2"]
    assert kept.same.all()
    assert set(kept.main_ranking) == {"NSGA2>NSGA3>SMSEMOA"}


def test_reference_sensitivity_has_36_rows_for_6_instances():
    table = reference_sensitivity(synthetic_main(instances=[f"i{k}" for k in range(6)]))
    assert len(table) == 36
    assert list(table.columns)[:6] == ["instance", "excluded", "metric", "main_ranking", "new_ranking", "same"]
    for a in ("NSGA2", "NSGA3", "SMSEMOA"):
        assert {f"main_mean_{a}", f"new_mean_{a}"} <= set(table.columns)
    main_rows = score(synthetic_main(instances=[f"i{k}" for k in range(6)]))[0]
    row = table[(table.instance == "i0") & (table.metric == "hv")].iloc[0]
    assert row.main_mean_NSGA3 == pytest.approx(main_rows[(main_rows.instance == "i0")
                                                          & (main_rows.algorithm == "NSGA3")].hv.mean())


def test_ranking_orders_hv_descending_and_igd_ascending():
    rows = pd.DataFrame(dict(instance="i", algorithm=["A", "A", "B", "B"], hv=[1, 1, 2, 2], igd=[1, 1, 2, 2]))
    assert ranking(rows, "hv") == "B>A" and ranking(rows, "igd") == "A>B"


def test_ranking_writes_tied_means_with_equals():
    rows = pd.DataFrame(dict(instance="i", algorithm=["C", "A", "B"], hv=[2.0, 1.0, 2.0], igd=[0.5, 0.5, 0.1]))
    assert ranking(rows, "hv") == "B=C>A" and ranking(rows, "igd") == "B>A=C"


# ---------- constructive baseline and exact Pareto front ----------
def test_baseline_uses_seeds_2000_2009_of_the_algorithms_plus_the_baseline():
    main = synthetic_main(seeds=[2000, 2001, 2015])
    base = [front_run("i1", "BASELINE", s, [[5, 5, 0.5]]) for s in (2000, 2001)]
    rows, summary, r = baseline_analysis(main, base, seeds=(2000, 2001))
    assert len(rows) == 8 and set(rows.method) == {"NSGA2", "NSGA3", "SMSEMOA", "BASELINE"}
    assert list(rows.columns) == ["instance", "method", "seed", "hv", "igd"]
    assert len(summary) == 4 and {"hv_mean", "hv_sd", "igd_mean", "igd_sd"} <= set(summary.columns)


def test_exact_front_evaluated_as_a_run_gives_100_percent_and_igd_0():
    E = np.array([[0, 2, 2], [2, 0, 2], [2, 2, 0], [1, 1, 1]], float)
    exact = (np.zeros((4, 2)), E)
    runs = [front_run("exact", "NSGA2", 2000, E), front_run("exact", "NSGA3", 2000, [[2, 2, 0], [1, 1.5, 1]])]
    rows, summary, r = exact_analysis(runs, exact)
    assert rows.hv_percent.iloc[0] == pytest.approx(100) and rows.igd.iloc[0] == pytest.approx(0)
    assert rows.hv_percent.iloc[1] < 100
    assert list(rows.columns) == ["algorithm", "seed", "hv", "hv_percent", "igd"]
    assert set(summary.algorithm) == {"NSGA2", "NSGA3", "all"}
    assert summary.set_index("algorithm").loc["all", "hv_percent_max"] == pytest.approx(100)


E3 = np.array([[0, 2, 2], [2, 0, 2], [2, 2, 0], [1, 1, 1]], float)


def test_exact_stops_if_a_run_dominates_the_exact_front():
    runs = [front_run("exact", "NSGA2", 2000, E3), front_run("exact", "NSGA3", 2001, [[1, 1, 0.5]])]
    with pytest.raises(MetricsError, match="NSGA3 2001"):
        exact_analysis(runs, (np.zeros((4, 2)), E3))


def test_round_off_below_the_tolerance_does_not_count_as_beating_the_exact_front():
    runs = [front_run("exact", "NSGA2", 2000, E3 - 1e-12)]
    rows, _ = exact_analysis(runs, (np.zeros((len(E3), 2)), E3))[:2]
    assert len(rows) == 1


def test_exact_stops_if_a_run_point_is_not_covered_by_the_exact_front():
    E = E3[:3]                         # (1, 1, 1) is missing: neither dominated by nor dominating the "exact" points
    runs = [front_run("exact", "NSGA2", 2000, [[1, 1, 1]])]
    with pytest.raises(MetricsError, match="NSGA2 2000.*not covered"):
        exact_analysis(runs, (np.zeros((3, 2)), E))


# ---------- additional instances ----------
def test_condition_of_an_instance():
    assert condition("small_low_2") == "small_low" and condition("large_high") == "large_high"


ALGS = ("NSGA2", "NSGA3", "SMSEMOA")
SEEDS3 = (2000, 2001, 2002)
MAIN_FRONT = [[1, 1, 0], [0, 1, 1], [1, 0, 1]]


def main_runs(seeds=(2000, 2001, 2002, 2003)):
    return [front_run("small_low", a, s, MAIN_FRONT) for a in ALGS for s in seeds]


def test_additional_uses_five_instances_per_condition_including_the_main_one():
    add = [front_run(f"small_low_{k}", a, s, [[k, 1, 0], [0, k, 1 + (a == "NSGA3")], [1, 0, k]])
           for k in (2, 3, 4, 5) for a in ALGS for s in SEEDS3]
    rows, summary, r = additional_analysis(add, main_runs())     # main seed 2003 is left out
    assert len(rows) == 45 and set(rows.instance) == {"small_low", "small_low_2", "small_low_3", "small_low_4",
                                                      "small_low_5"}
    assert set(rows.seed) == set(SEEDS3) and rows.tradeoff.all()
    assert list(rows.columns) == ["instance", "condition", "algorithm", "seed", "tradeoff", "n_ref", "ref_found",
                                  "hv", "igd"]
    assert list(summary.columns) == ["condition", "algorithm", "n_instances", "n_no_tradeoff", "hv_mean", "hv_sd",
                                     "igd_mean", "igd_sd"]
    s = summary.set_index("algorithm").loc["NSGA3"]
    vals = rows[rows.algorithm == "NSGA3"].groupby("instance").hv.mean()
    assert s.n_instances == 5 and s.n_no_tradeoff == 0
    assert s.hv_sd == pytest.approx(np.std(vals, ddof=1)) and s.hv_mean == pytest.approx(vals.mean())


def test_additional_averages_the_seeds_of_each_instance_before_the_sd_across_instances():
    """Hand-computed: per-instance means over seeds 2, 4 and 6 -> SD across instances = 2 (not the SD of the 6 runs)."""
    rows = pd.DataFrame(dict(condition="c", algorithm="A", instance=["i1", "i1", "i2", "i2", "i3", "i3"],
                             seed=[1, 2] * 3, tradeoff=True, hv=[1.0, 3.0, 3.0, 5.0, 5.0, 7.0],
                             igd=[0.1, 0.1, 0.2, 0.2, 0.6, 0.6]))
    s = _additional_summary(rows).iloc[0]
    assert s.n_instances == 3 and s.n_no_tradeoff == 0
    assert s.hv_mean == pytest.approx(4.0) and s.hv_sd == pytest.approx(2.0)
    assert s.igd_mean == pytest.approx(0.3) and s.igd_sd == pytest.approx(np.std([0.1, 0.2, 0.6], ddof=1))
    one = _additional_summary(rows[rows.instance == "i1"]).iloc[0]
    assert one.n_instances == 1 and one.hv_mean == pytest.approx(2.0) and np.isnan(one.hv_sd)


FLAT = {"NSGA2": [[0, 1, 2], [1, 0, 2]], "NSGA3": [[0, 1, 2]], "SMSEMOA": [[0, 1, 2 + 1e-12]]}   # objective 3 constant


def test_additional_instance_without_tradeoff_gets_nan_and_is_left_out_of_r_and_summary():
    trade = [front_run(f"small_low_{k}", a, s, [[k, 1, 0], [0, k, 1 + (a == "NSGA3")], [1, 0, k]])
             for k in (2, 3, 4) for a in ALGS for s in SEEDS3]
    flat = [front_run("small_low_5", a, s, FLAT[a]) for a in ALGS for s in SEEDS3]
    rows, summary, r = additional_analysis(trade + flat, main_runs())
    f = rows[rows.instance == "small_low_5"].set_index("algorithm")
    assert not f.tradeoff.any() and f.hv.isna().all() and f.igd.isna().all()
    assert (f.n_ref == 2).all()
    assert list(f.loc["NSGA2"].ref_found) == [2] * 3 and list(f.loc["NSGA3"].ref_found) == [1] * 3
    assert list(f.loc["SMSEMOA"].ref_found) == [1] * 3              # equal to 6 decimals counts as present
    t = rows[rows.instance != "small_low_5"]
    assert t.tradeoff.all() and t.hv.notna().all() and (t.n_ref == t.ref_found).any()
    m = t[t.instance == "small_low"]                    # every run holds the whole 3-point reference front
    assert (m.n_ref == 3).all() and (m.ref_found == 3).all()
    k2 = t[t.instance == "small_low_2"].set_index("algorithm")   # NSGA3's (0, 2, 2) is dominated by (0, 2, 1)
    assert (k2.n_ref == 3).all() and list(k2.ref_found.sort_index()) == [3] * 3 + [2] * 3 + [3] * 3
    s = summary.set_index("algorithm")
    assert (s.n_instances == 4).all() and (s.n_no_tradeoff == 1).all() and s.hv_mean.notna().all()
    assert r == score(trade + main_runs(SEEDS3))[1]


def test_additional_stops_if_no_instance_has_a_tradeoff():
    flat = [front_run(f"small_low_{k}", a, s, FLAT[a]) for k in (2, 3, 4, 5) for a in ALGS for s in SEEDS3]
    main = [front_run("small_low", a, s, FLAT[a]) for a in ALGS for s in SEEDS3]
    with pytest.raises(MetricsError, match="trade-off"):
        additional_analysis(flat, main)


def test_additional_stops_if_a_seed_is_missing():
    add = [front_run(f"small_low_{k}", a, s, [[k, 1, 0], [0, k, 1], [1, 0, k]])
           for k in (2, 3, 4, 5) for a in ALGS for s in SEEDS3 if (k, a, s) != (3, "NSGA2", 2001)]
    with pytest.raises(MetricsError, match="small_low_3 NSGA2.*2001"):
        additional_analysis(add, main_runs())


def test_additional_stops_if_an_algorithm_is_missing_for_an_instance():
    add = [front_run(f"small_low_{k}", a, s, [[k, 1, 0], [0, k, 1], [1, 0, k]])
           for k in (2, 3, 4, 5) for a in ALGS for s in SEEDS3 if (k, a) != (4, "NSGA3")]
    with pytest.raises(MetricsError, match="small_low_4 NSGA3 seed 2000"):
        additional_analysis(add, main_runs())


def test_additional_stops_on_an_additional_run_with_another_seed():
    add = [front_run(f"small_low_{k}", a, s, [[k, 1, 0], [0, k, 1], [1, 0, k]])
           for k in (2, 3, 4, 5) for a in ALGS for s in SEEDS3]
    add.append(front_run("small_low_2", "NSGA2", 2005, [[2, 1, 0], [0, 2, 1], [1, 0, 2]]))
    with pytest.raises(MetricsError, match="small_low_2 NSGA2 2005"):
        additional_analysis(add, main_runs())


def test_an_objective_equal_to_6_decimals_counts_as_constant():
    """Same 6-decimal rule as the front de-duplication: a ulp-level spread is no trade-off."""
    F = [[0, 1, 2.0], [1, 0, 2.0 + 4.4e-16], [0.5, 0.5, 2.0 + 8.9e-16]]
    with pytest.raises(MetricsError, match="objective 3"):
        bounds(np.array(F), "i")
    rows, _, refs = score([front_run("i", "A", 1, F), front_run("j", "A", 1, MAIN_FRONT)], allow_no_tradeoff=True)
    assert not refs["i"]["tradeoff"] and refs["j"]["tradeoff"] and rows.hv.isna().tolist() == [True, False]


def test_ref_found_uses_the_6_decimal_rule():
    R = [[0, 1, 1], [1, 0, 1], [0.5, 0.5, 0.5]]
    rows = score([front_run("i", "A", 1, R), front_run("i", "B", 1, [[0, 1, 1 + 4e-7], [1, 0, 1 + 6e-7]])],
                 allow_no_tradeoff=True)[0]
    assert rows.n_ref.tolist() == [3, 3] and rows.ref_found.tolist() == [3, 1]


def test_additional_stops_on_a_duplicated_run():
    add = [front_run(f"small_low_{k}", a, s, [[k, 1, 0], [0, k, 1], [1, 0, k]])
           for k in (2, 3, 4, 5) for a in ALGS for s in SEEDS3]
    add.append(add[0])
    with pytest.raises(MetricsError, match=r"small_low_2 NSGA2 seed 2000 \(2 runs\)"):
        additional_analysis(add, main_runs())


def test_additional_rows_and_summary_follow_the_condition_order():
    add = [front_run(f"{c}_{k}", a, s, [[k, 1, 0], [0, k, 1], [1, 0, k]])
           for c in ("large_high", "small_low") for k in (5, 4, 3, 2) for a in ALGS[::-1] for s in SEEDS3[::-1]]
    main = [front_run(c, a, s, MAIN_FRONT) for c in ("large_high", "small_low") for a in ALGS for s in SEEDS3]
    rows, summary, _ = additional_analysis(add, main)
    key = ["instance", "algorithm", "seed"]
    assert rows.condition.iloc[0] == "small_low" and rows.index.tolist() == list(range(len(rows)))
    for c, g in rows.groupby("condition", sort=False):
        assert g[key].values.tolist() == g.sort_values(key)[key].values.tolist()
    assert summary[["condition", "algorithm"]].values.tolist() == [[c, a] for c in ("small_low", "large_high")
                                                                    for a in ALGS]


def test_score_still_stops_on_a_constant_objective_by_default():
    runs = [front_run("i", a, 1, FLAT[a]) for a in ALGS]
    with pytest.raises(MetricsError, match="objective 3"):
        score(runs)


def test_additional_stops_unless_every_condition_has_five_instances():
    add = [front_run(f"small_low_{k}", a, s, [[k, 1, 0], [0, k, 1], [1, 0, k]])
           for k in (2, 3, 4) for a in ALGS for s in SEEDS3]
    with pytest.raises(MetricsError, match="small_low: 4"):
        additional_analysis(add, main_runs())
    with pytest.raises(MetricsError):                    # no additional instances at all (missing data folder)
        additional_analysis([], main_runs())


# ---------- command line, end to end on small runs made for the tests ----------
from conftest import small_results


def copy_inputs(experiment, dst):
    """Copy only the inputs of compute_metrics.py (runs/ and the exact front), never earlier outputs."""
    shutil.copytree(small_results() / experiment / "runs", dst / experiment / "runs")
    if (small_results() / experiment / "exact_front.npz").exists():
        shutil.copy(small_results() / experiment / "exact_front.npz", dst / experiment / "exact_front.npz")


def cli(results):
    return subprocess.run([sys.executable, str(ROOT / "compute_metrics.py"), "--results", str(results)],
                          capture_output=True, text=True, cwd=ROOT)


@pytest.fixture(scope="module")
def small_copy(tmp_path_factory):
    dst = tmp_path_factory.mktemp("res")
    for e in ("main", "baseline", "additional", "exact"):
        copy_inputs(e, dst)
    return dst


def test_cli_writes_every_output(small_copy):
    out = cli(small_copy)
    assert out.returncode == 0, out.stderr
    for f in ("main/metrics.csv", "main/hv_reference.csv", "main/sensitivity_reference.csv", "baseline/metrics.csv",
              "baseline/summary.csv", "baseline/hv_reference.csv", "exact/metrics.csv", "exact/summary.csv",
              "exact/hv_reference.csv", "additional/metrics.csv", "additional/summary.csv",
              "additional/hv_reference.csv"):
        assert (small_copy / f).exists(), f
    assert sorted(f.name for f in small_copy.iterdir()) == ["additional", "baseline", "exact", "main"]
    m = pd.read_csv(small_copy / "main" / "metrics.csv")
    assert len(m) == 540 and list(m.columns) == ["instance", "algorithm", "seed", "n_front", "hv", "igd"]
    assert len(list((small_copy / "main" / "reference_fronts").glob("*.npz"))) == 6
    assert len(list((small_copy / "main" / "fronts").glob("*.npz"))) == 540
    assert len(pd.read_csv(small_copy / "main" / "sensitivity_reference.csv")) == 36
    assert pd.read_csv(small_copy / "main" / "hv_reference.csv").analysis.tolist() == [
        "main", "without_NSGA2", "without_NSGA3", "without_SMSEMOA"]
    for e in ("baseline", "exact", "additional"):
        assert pd.read_csv(small_copy / e / "hv_reference.csv").analysis.tolist() == [e]


def test_cli_skips_a_missing_optional_experiment(tmp_path):
    copy_inputs("exact", tmp_path)
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline" / "metrics.csv").write_text("old")
    out = cli(tmp_path)
    assert out.returncode == 0, out.stderr
    assert "skipped" in out.stdout and "main" in out.stdout
    assert (tmp_path / "exact" / "metrics.csv").exists() and not (tmp_path / "main" / "metrics.csv").exists()
    old = [l for l in out.stdout.splitlines() if "old output" in l]
    assert len(old) == 1 and "baseline/metrics.csv" in old[0]
    assert (tmp_path / "baseline" / "metrics.csv").read_text() == "old"


def test_cli_fails_clearly_when_seeds_are_missing(tmp_path):
    copy_inputs("main", tmp_path)
    (tmp_path / "main" / "runs" / "small_low_NSGA3_risk_2007.npz").unlink()
    out = cli(tmp_path)
    assert out.returncode == 1 and "Traceback" not in out.stderr
    assert "small_low_NSGA3_risk_2007" in out.stdout + out.stderr


def test_cli_stops_when_a_saved_run_does_not_match_its_file_name(tmp_path):
    copy_inputs("main", tmp_path)
    f = tmp_path / "main" / "runs" / "small_low_NSGA2_risk_2000.npz"
    d = dict(np.load(f))
    d["seed"] = np.array(2001)
    np.savez_compressed(f, **d)
    out = cli(tmp_path)
    assert out.returncode == 1 and "Traceback" not in out.stderr
    assert "small_low_NSGA2_risk_2000.npz" in out.stderr and "seed" in out.stderr
    assert not (tmp_path / "main" / "metrics.csv").exists()


def test_cli_stops_on_a_constant_objective_and_writes_nothing(tmp_path):
    for e in ("main", "exact"):
        copy_inputs(e, tmp_path)
    d = np.load(tmp_path / "exact" / "exact_front.npz")
    np.savez(tmp_path / "exact" / "exact_front.npz", X=d["X"][:1], F=d["F"][:1])   # one point: all constant
    before = sorted(p.name for p in tmp_path.iterdir())
    out = cli(tmp_path)
    assert out.returncode == 1
    assert "Traceback" not in out.stderr
    lines = [l for l in out.stderr.splitlines() if l.strip()]
    assert len(lines) == 1 and lines[0].startswith("ERROR") and "objective" in lines[0]
    assert sorted(p.name for p in tmp_path.iterdir()) == before


# ---------- overlap threshold in the run labels ----------
def test_check_labels_compares_theta_when_the_job_has_one(tmp_path):
    from compute_metrics import _check_labels
    labels = dict(instance=np.array("small_low"), algorithm=np.array("NSGA2"), seed=np.array(2000),
                  objectives=np.array("risk"))
    from pathlib import Path
    job = dict(instance=Path("small_low.xlsx"), algorithm="NSGA2", seed=2000, objectives="risk")
    f = tmp_path / "x.npz"
    _check_labels({**labels, "theta": np.array(1.25)}, {**job, "theta": 1.25}, f)
    _check_labels(labels, job, f)
    with pytest.raises(MetricsError):
        _check_labels(labels, {**job, "theta": 1.25}, f)
    with pytest.raises(MetricsError):
        _check_labels({**labels, "theta": np.array(1.25)}, job, f)
