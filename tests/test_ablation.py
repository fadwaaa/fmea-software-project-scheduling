import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import config
from config import ROOT
from src.ablation import (MODELS, common_makespans, lowest_risk, match_seed, compare, summarise, rescore,
                          median_comparison, run_schedules, pair_risks, place_links, figure3)
from src.instance import load_instance
from src.metrics import run_front
from src.problem import SchedulingProblem


FIG3_COLUMNS = ["instance", "seed", "comparison", "rule", "d_no_risk", "median_no_risk", "d_count", "median_count"]


def F_of(makespans, risks=None, imbalances=None):
    m = np.asarray(makespans, float)
    r = np.zeros_like(m) if risks is None else np.asarray(risks, float)
    i = np.zeros_like(m) if imbalances is None else np.asarray(imbalances, float)
    return np.c_[r, m, i]


# ---------- common makespans: equal for the three models ----------
def test_only_makespans_reached_by_every_model_are_kept():
    ms = {"no_risk": [100, 100.5, 103, 200], "count": [200, 100, 102.5], "proposed": [101, 100, 200, 103]}
    assert common_makespans(ms) == [100, 200]
    assert common_makespans({"no_risk": [100], "count": [], "proposed": [100]}) == []


def test_close_but_different_makespans_are_not_common():
    assert common_makespans({"a": [100], "b": [100.001], "c": [100]}) == []
    assert common_makespans({"a": [100], "b": [101], "c": [100]}) == []


def test_round_off_does_not_separate_equal_makespans():
    assert len(common_makespans({"a": [100], "b": [100 * (1 + 1e-10)], "c": [100]})) == 1
    assert len(common_makespans({"a": [100, 100 * (1 + 1e-12)], "b": [100], "c": [100]})) == 1   # counted once


# ---------- lowest-risk schedule per model and comparison ----------
def test_lowest_risk_then_lowest_imbalance_then_lowest_makespan_then_first():
    F = np.array([[5, 100, 1], [3, 100.5, 9], [3, 100.4, 2], [3, 100.2, 2], [3, 100.2, 2], [1, 150, 0]], float)
    inside = np.array([1, 1, 1, 1, 1, 0], bool)
    assert lowest_risk(F, inside) == 3


def test_match_seed_selects_the_lowest_risk_schedule_of_each_model_at_the_common_makespan():
    F = {"no_risk": F_of([100, 100, 100.8], risks=[9, 7, 1]), "count": F_of([100, 150], risks=[4, 1]),
         "proposed": F_of([100.1, 100, 100], risks=[0, 3, 2])}
    w = match_seed(F)
    assert len(w) == 1 and w[0]["makespan"] == 100
    assert (w[0]["no_risk"], w[0]["count"], w[0]["proposed"]) == (1, 0, 2)


def test_match_seed_gives_one_comparison_per_common_makespan():
    F = {"no_risk": F_of([150, 100]), "count": F_of([100, 150]), "proposed": F_of([100, 120, 150])}
    w = match_seed(F)
    assert [x["makespan"] for x in w] == [100, 150]
    assert (w[1]["no_risk"], w[1]["count"], w[1]["proposed"]) == (0, 1, 2)


# ---------- comparison table ----------
@pytest.mark.parametrize("p, v, out", [(1.0, 2.0, "lower"), (2.0, 1.0, "higher"), (1.0, 1.0, "equal"),
                                       (0.0, 1e-10, "equal"), (1000.0, 1000.0 + 1e-7, "equal"),
                                       (1000.0, 1000.0 + 1e-5, "lower"), (0.0, 1e-8, "lower")])
def test_lower_equal_higher_with_relative_tolerance(p, v, out):
    assert compare(p, v) == out


def comparison_row(instance, seed, risks, makespans=(10, 10, 10), imbalances=(1, 1, 1)):
    row = dict(instance=instance, seed=seed, makespan=makespans[0])
    for m, r, ms, im in zip(MODELS, risks, makespans, imbalances):
        row.update({f"{m}_risk": r, f"{m}_makespan": ms, f"{m}_imbalance": im})
    return row


def test_table7_averages_comparisons_within_a_seed_then_seeds():
    rows = [comparison_row("i", 1, (4, 2, 1)), comparison_row("i", 1, (4, 2, 1)), comparison_row("i", 1, (4, 2, 1)),
            comparison_row("i", 2, (4, 2, 10))]
    t = summarise(pd.DataFrame(rows), instances=["i"], seeds=[1, 2, 3]).set_index("model")
    assert t.loc["proposed", "risk"] == pytest.approx(5.5)          # (1 + 10) / 2, not (1+1+1+10) / 4
    assert t.loc["no_risk", "risk"] == pytest.approx(4)
    assert (t["n_comparisons"] == 4).all() and (t["n_seeds_with_comparison"] == 2).all()
    assert (t["n_seeds_without_comparison"] == 1).all()


def test_table7_counts_proposed_lower_equal_higher_per_variant():
    rows = [comparison_row("i", 1, (4, 2, 1)), comparison_row("i", 1, (4, 1, 1)), comparison_row("i", 2, (4, 2, 10)),
            comparison_row("i", 2, (1, 1, 1 + 1e-12))]
    t = summarise(pd.DataFrame(rows), instances=["i"], seeds=[1, 2]).set_index("model")
    assert tuple(t.loc["no_risk", ["proposed_lower", "equal", "proposed_higher"]]) == (2, 1, 1)
    assert tuple(t.loc["count", ["proposed_lower", "equal", "proposed_higher"]]) == (1, 2, 1)
    assert t.loc["proposed", ["proposed_lower", "equal", "proposed_higher"]].isna().all()


def test_table7_instance_without_any_comparison_is_reported_not_dropped():
    t = summarise(pd.DataFrame([comparison_row("i", 1, (1, 1, 1))]), instances=["i", "j"], seeds=[1])
    j = t[t.instance == "j"]
    assert len(j) == 3 and (j.n_seeds_without_comparison == 1).all() and j.risk.isna().all()


# ---------- default Gantt chart comparison: median risk differences ----------
def gantt_rows(ds, dc=None, seeds=None, comparisons=None):
    """ds, dc: risk differences of the no-risk and count variants to the proposed model (dc default: ds)."""
    n = len(ds)
    seeds = seeds or [2000 + k for k in range(n)]
    comparisons = comparisons or [1] * n
    return pd.DataFrame(dict(instance="small_low", seed=seeds, comparison=comparisons,
                             no_risk_risk=[50.0 + d for d in ds],
                             count_risk=[50.0 + d for d in (ds if dc is None else dc)], proposed_risk=[50.0] * n))


def test_default_comparison_has_the_risk_differences_closest_to_the_medians():
    w = gantt_rows([60, -2, 25, 30, 20], [8, 1, 5, 9, 2])
    assert median_comparison(w, "small_low") == (2002, 1, dict(no_risk=25, count=5), dict(no_risk=25, count=5))


def test_default_comparison_takes_both_variants_into_account():
    # seed 2002 has exactly the median difference to no_risk (25) but an extreme one to count; seed 2003 is near both
    w = gantt_rows([60, -2, 25, 30, 20], [4, 1, 90, 5, 8])
    assert median_comparison(w, "small_low")[:2] == (2003, 1)


def test_default_comparison_uses_only_the_instance_and_every_seed():
    w = pd.concat([gantt_rows([60, -2, 25, 30, 20]), gantt_rows([0, 0, 0]).assign(instance="other")])
    assert median_comparison(w, "small_low")[:2] == (2002, 1)
    assert median_comparison(w, "missing") is None


def test_default_comparison_ties_go_to_the_lowest_seed_then_the_lowest_comparison():
    w = gantt_rows([10, 30, 30, 10], seeds=[2003, 2003, 2001, 2001], comparisons=[2, 1, 2, 1])
    seed, k, d, med = median_comparison(w, "small_low")      # medians 20, every difference is 10 away
    assert (seed, k, med["no_risk"], med["count"]) == (2001, 1, 20, 20) and d["no_risk"] == d["count"] == 10


def test_default_comparison_treats_round_off_differences_from_the_median_as_ties():
    # median of 0.1 and 0.7 is 0.4; in floats 0.1 looks closer, but both are 0.3 away: the lower seed (0.7) wins
    w = pd.DataFrame(dict(instance="small_low", seed=[2001, 2003], comparison=[1, 1], no_risk_risk=[0.7, 0.1],
                          count_risk=[0.7, 0.1], proposed_risk=[0.0, 0.0]))
    med = np.median([0.7, 0.1])
    assert abs(0.1 - med) < abs(0.7 - med)
    assert median_comparison(w, "small_low")[:2] == (2001, 1)


# ---------- rescoring with Eq. (11) ----------
@pytest.fixture(scope="module")
def small():
    return load_instance(config.DATA / "main" / "small_low.xlsx")


def test_rescore_gives_eq11_risk_makespan_and_imbalance(small):
    p = SchedulingProblem(small, "risk")
    X = np.random.default_rng(0).uniform(p.xl, p.xu, (7, p.n_var))
    F = rescore(p, X)
    A, S, D, Fin = p.decode(X)
    assert np.allclose(F[:, 0], p.risk(A, S, D, Fin))
    assert np.allclose(F[:, 1], Fin.max(1))
    count = SchedulingProblem(small, "count").evaluate(X, return_values_of=["F"])
    assert np.allclose(F[:, 1:], count[:, 1:])


def test_run_schedules_uses_the_runs_own_front_and_rescores_it(small):
    p = SchedulingProblem(small, "risk")
    X = np.random.default_rng(1).uniform(p.xl, p.xu, (6, p.n_var))
    own = SchedulingProblem(small, "none").evaluate(X, return_as_dictionary=True)
    G = np.zeros_like(own["G"])
    G[0, 0] = 1.0                                                     # row 0 infeasible
    s = run_schedules(p, X, own["F"], G)
    Xf, _ = run_front(X, own["F"], G)
    assert np.array_equal(s["X"], Xf) and 0 not in s["rows"]
    assert np.array_equal(X[s["rows"]], s["X"]) and np.allclose(s["F"], rescore(p, Xf))



class RiskInX:
    """Stand-in for SchedulingProblem(inst, "risk"): X = [risk, makespan, imbalance] gives F = X."""
    def evaluate(self, X, return_values_of):
        return np.asarray(X, float)


@pytest.mark.parametrize("order", [[0, 1, 2], [1, 0, 2], [2, 1, 0]])
def test_equal_own_objective_duplicates_keep_the_lowest_risk_schedule(order):
    """Among feasible schedules with the same own objectives (6 decimals), the representative of the
    front point is the one with the lowest Eq. (11) risk (ties: first), whatever the population order."""
    X = np.array([[50, 10, 1], [30, 10, 1], [99, 20, 0.5]], float)[order]
    F_own = X[:, 1:] + np.array([0, 1e-8])          # 'none' objectives; the two duplicates agree to 6 decimals
    s = run_schedules(RiskInX(), X, F_own, np.zeros((3, 1)))
    assert sorted(map(tuple, s["F"])) == [(30, 10, 1), (99, 20, 0.5)]
    assert np.array_equal(X[s["rows"]], s["X"])
    front_points = run_front(X, F_own, np.zeros((3, 1)))[1]
    assert np.allclose(np.sort(F_own[s["rows"]].round(6), 0), np.sort(front_points.round(6), 0))


def test_equal_risk_duplicates_keep_the_first():
    X = np.array([[30, 10, 1], [30, 10, 1.0000001], [99, 20, 0.5]], float)
    s = run_schedules(RiskInX(), X, X[:, 1:], np.zeros((3, 1)))
    assert list(s["rows"]) == [0, 2]


# ---------- Gantt charts ----------
def test_pair_risks_sum_to_the_risk_of_the_schedule(small):
    p = SchedulingProblem(small, "risk")
    X = np.random.default_rng(2).uniform(p.xl, p.xu, (20, p.n_var))
    edges = {tuple(sorted(e)) for e in zip(small.src, small.tgt)}
    found = [pair_risks(p, x) for x in X]
    assert any(found)
    for pairs, f in zip(found, rescore(p, X)):
        assert sum(pairs.values()) == pytest.approx(f[0]) and set(pairs) <= edges


def test_figure3_shows_every_task_every_risk_and_the_objective_values(small, tmp_path):
    import matplotlib.pyplot as plt
    p = SchedulingProblem(small, "risk")
    X = np.random.default_rng(2).uniform(p.xl, p.xu, (3, p.n_var))
    fig = figure3(p, dict(zip(MODELS, X)), tmp_path / "fig")
    assert (tmp_path / "fig.png").stat().st_size > 0 and not (tmp_path / "fig.pdf").exists()
    assert len(fig.axes) == 4                                            # three schedules and the colour scale
    for ax, x, (r, ms, im), name in zip(fig.axes, X, rescore(p, X), ("First variant", "Second variant", "Proposed")):
        assert len(ax.patches) == small.n_tasks and len(ax.get_yticks()) == small.n_devs
        pairs = pair_risks(p, x)
        shown = [a.get_text() for a in ax.texts if a.get_weight() == "bold"]
        assert sorted(shown) == sorted(f"{v:.2f}" for v in pairs.values())
        ids = [a.get_text() for a in ax.texts if a.get_weight() != "bold" and not a.get_text().startswith("Team")]
        assert sorted(ids, key=int) == [str(t) for t in range(small.n_tasks)]
        title = ax.get_title(loc="left")
        assert name in title
        assert title.endswith(f"risk = {r:.2f}, makespan = {ms:.2f}, workload imbalance = {im:.2f}")
    assert fig.axes[3].get_xlabel() == "Coordination risk"
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["Coordination risk between dependent tasks",
                                                                  "Task without coordination needs"]
    plt.close(fig)


def test_links_and_labels_avoid_the_task_numbers_and_each_other():
    number = (4.0, 6.0, 0.6, 1.4)                                        # in the middle of both overlaps, row 1
    placed = place_links([(0, 10, 0, 2, "50.0"), (0, 10, 0, 2, "20.0")], [number], 20)
    assert [p[3] for p in placed] == ["50.0", "20.0"] and all(0 < p[0] < 10 for p in placed)
    assert all(not 4.0 <= p[0] <= 6.0 for p in placed) and placed[0][0] != placed[1][0]


def test_paper_figure_hides_no_task_number():
    """The schedules of Fig. 3: no link or risk label covers a task number."""
    import matplotlib.pyplot as plt
    folder = ROOT / "results" / "ablation"
    g = pd.read_csv(folder / "fig3_comparison.csv").iloc[0]
    with np.load(folder / "schedules.npz") as z:
        X = {m: z[f"{g.instance}_{g.seed}_{g.comparison}_{m}"] for m in MODELS}
    p = SchedulingProblem(load_instance(config.DATA / "main" / f"{g.instance}.xlsx"), "risk")
    fig = figure3(p, X, Path(tempfile.mkdtemp()) / "fig")
    draw = fig.canvas.get_renderer()
    whole = fig.bbox
    for part in [fig.legends[0], *fig.axes]:                             # nothing is cut off at the edges
        b = part.get_tightbbox(draw)
        assert b.x0 >= 0 and b.y0 >= 0 and b.x1 <= whole.x1 and b.y1 <= whole.y1
    for ax in fig.axes[:3]:
        texts = [a for a in ax.texts if not a.get_text().startswith("Team")]
        ids = {a.get_text(): a.get_window_extent(draw) for a in texts if a.get_weight() != "bold"}
        risks = [a.get_window_extent(draw) for a in texts if a.get_weight() == "bold"]
        links = [ax.transData.transform(np.c_[line.get_xdata(), line.get_ydata()]) for line in ax.lines
                 if line.get_marker() == "o"]
        assert len(links) == len(risks) > 0
        for t, b in ids.items():
            assert not any(min(b.x1, r.x1) > max(b.x0, r.x0) and min(b.y1, r.y1) - max(b.y0, r.y0) > 0.25 * b.height
                           for r in risks), f"task {t} under a risk label"
            assert not any(b.x0 < q[0, 0] < b.x1 and q[:, 1].min() < b.y1 and q[:, 1].max() > b.y0
                           for q in links), f"task {t} crossed by a link"
    plt.close(fig)


def test_figure3_is_drawn_when_no_task_is_linked(small, tmp_path):
    import matplotlib.pyplot as plt
    p = SchedulingProblem(small, "risk")
    x = np.r_[np.zeros(p.n_tasks), np.arange(p.n_tasks) * 1000.0]        # one task after the other
    assert pair_risks(p, x) == {}
    plt.close(figure3(p, {m: x for m in MODELS}, tmp_path / "fig"))
    assert (tmp_path / "fig.png").exists()


# ---------- command line, end to end on small runs made for the tests ----------
from conftest import small_results


def cli(results, *args):
    return subprocess.run([sys.executable, str(ROOT / "run_ablation.py"), "--results", str(results), *args],
                          capture_output=True, text=True, cwd=ROOT)


def copy_small(dst):
    """Copy of the small runs. They are too short to reach common makespans by themselves, so for a few seeds both
    variants get the population of the proposed model's run, evaluated with their own objectives."""
    for e in ("main", "ablation"):
        shutil.copytree(small_results() / e / "runs", dst / e / "runs")
    for inst in ("small_low", "medium_low"):
        instance = load_instance(config.DATA / "main" / f"{inst}.xlsx")
        for objectives in ("none", "count"):
            p = SchedulingProblem(instance, objectives)
            for seed in range(2000, 2005):
                f = dst / "ablation" / "runs" / f"{inst}_NSGA2_{objectives}_{seed}.npz"
                X = np.load(dst / "main" / "runs" / f"{inst}_NSGA2_risk_{seed}.npz")["X"]
                F, G = p.evaluate(X.astype(float), return_values_of=["F", "G"])
                np.savez_compressed(f, **{**np.load(f), "X": X, "F": F, "G": G})
    return dst


@pytest.fixture(scope="module")
def small_out(tmp_path_factory):
    dst = copy_small(tmp_path_factory.mktemp("abl"))
    return dst, cli(dst)


def test_cli_writes_comparisons_table7_schedules_and_figure(small_out):
    dst, out = small_out
    assert out.returncode == 0, out.stderr
    a = dst / "ablation"
    w, t = pd.read_csv(a / "comparisons.csv"), pd.read_csv(a / "table7.csv")
    assert len(t) == len(config.MAIN_INSTANCES) * 3
    assert set(t.model) == set(MODELS)
    for m in MODELS:
        for c in ("risk", "makespan", "imbalance", "run", "row"):
            assert f"{m}_{c}" in w.columns
    assert set(w.instance) >= {"small_low", "medium_low"}
    assert (w.no_risk_risk > w.proposed_risk).any()      # the models do not all select the same schedule
    for m in MODELS:     # the three selected schedules have the same makespan
        assert np.allclose(w[f"{m}_makespan"], w.makespan, rtol=1e-8, atol=0)
    S = np.load(a / "schedules.npz")
    assert len(S.files) == 3 * len(w)
    assert (a / "fig3_gantt.png").exists() and not list(a.glob("*.pdf"))
    n_win = t.groupby("instance").n_comparisons.first()
    assert n_win.sum() == len(w)


def test_cli_saved_schedules_reproduce_the_comparisons_rows(small_out):
    dst, _ = small_out
    a = dst / "ablation"
    w, S = pd.read_csv(a / "comparisons.csv"), np.load(a / "schedules.npz")
    for inst, rows in w.groupby("instance"):
        p = SchedulingProblem(load_instance(config.DATA / "main" / f"{inst}.xlsx"), "risk")
        for _, r in rows.head(3).iterrows():
            for m in MODELS:
                x = S[f"{inst}_{r.seed}_{r.comparison}_{m}"]
                assert np.allclose(rescore(p, x[None])[0], r[[f"{m}_risk", f"{m}_makespan", f"{m}_imbalance"]]
                                   .to_numpy(float))
                d = np.load(dst / ("main" if m == "proposed" else "ablation") / "runs" / r[f"{m}_run"])
                assert np.array_equal(d["X"][int(r[f"{m}_row"])], x)


def test_cli_gantt_option_chooses_another_comparison(tmp_path, small_out):
    w = pd.read_csv(small_out[0] / "ablation" / "comparisons.csv")
    r = w.iloc[-1]
    dst = copy_small(tmp_path)                       # own copy: small_out keeps the default outputs
    out = cli(dst, "--gantt", r.instance, str(r.seed), str(r.comparison))
    assert out.returncode == 0, out.stderr
    assert f"{r.instance} seed {r.seed} comparison {r.comparison}" in out.stdout
    f = pd.read_csv(dst / "ablation" / "fig3_comparison.csv", keep_default_na=False)
    assert list(f.columns) == FIG3_COLUMNS and len(f) == 1
    g = f.iloc[0]
    assert (g.instance, int(g.seed), int(g.comparison), g.rule) == (r.instance, r.seed, r.comparison, "--gantt")
    assert float(g.d_no_risk) == pytest.approx(r.no_risk_risk - r.proposed_risk, rel=1e-12, abs=1e-12)
    assert float(g.d_count) == pytest.approx(r.count_risk - r.proposed_risk, rel=1e-12, abs=1e-12)
    assert g.median_no_risk == g.median_count == ""


def test_cli_rejects_a_comparison_that_does_not_exist_and_writes_nothing(tmp_path):
    dst = copy_small(tmp_path)
    out = cli(dst, "--gantt", "small_low", "2000", "999")
    assert out.returncode == 1 and "Traceback" not in out.stderr and "ERROR" in out.stderr
    assert not (dst / "ablation" / "table7.csv").exists()


def test_cli_stops_when_runs_are_missing_and_writes_nothing(tmp_path):
    dst = copy_small(tmp_path)
    (dst / "ablation" / "runs" / "medium_low_NSGA2_count_2011.npz").unlink()
    (dst / "main" / "runs" / "small_high_NSGA2_risk_2029.npz").unlink()
    out = cli(dst)
    assert out.returncode == 1 and "Traceback" not in out.stderr
    err = out.stderr.strip()
    assert err.startswith("ERROR") and len(err.splitlines()) == 1
    assert "medium_low_NSGA2_count_2011" in err and "small_high_NSGA2_risk_2029" in err
    assert not (dst / "ablation" / "table7.csv").exists()


def test_cli_stops_when_a_saved_run_does_not_match_its_file_name(tmp_path):
    dst = copy_small(tmp_path)
    f = dst / "ablation" / "runs" / "small_low_NSGA2_none_2000.npz"
    d = dict(np.load(f))
    d["objectives"] = np.array("count")
    np.savez_compressed(f, **d)
    out = cli(dst)
    assert out.returncode == 1 and "Traceback" not in out.stderr
    err = out.stderr.strip()
    assert err.startswith("ERROR") and len(err.splitlines()) == 1 and "objectives" in err
    assert not (dst / "ablation" / "table7.csv").exists()


def default_choice(comparisons_csv):
    w = pd.read_csv(comparisons_csv)
    w = w[w.instance == "small_low"].copy()
    d1, d2 = w.no_risk_risk - w.proposed_risk, w["count_risk"] - w.proposed_risk
    dist = (d1 - d1.median()).abs() + (d2 - d2.median()).abs()
    w["dist"] = np.where(dist <= dist.min() + 1e-9 * max(1.0, abs(d1.median()), abs(d2.median())), 0.0, dist)
    r = w.sort_values(["dist", "seed", "comparison"], kind="stable").iloc[0]
    return int(r.seed), int(r.comparison)


def test_cli_default_figure_comparison_is_the_median_risk_difference(small_out):
    dst, out = small_out
    seed, k = default_choice(dst / "ablation" / "comparisons.csv")
    assert f"fig3_gantt.png: small_low seed {seed} comparison {k}" in out.stdout
    assert "median" in out.stdout


def test_cli_writes_the_default_figure_comparison_with_its_rule_d_and_median(small_out):
    dst, out = small_out
    a = dst / "ablation"
    seed, k = default_choice(a / "comparisons.csv")
    f = pd.read_csv(a / "fig3_comparison.csv")
    assert list(f.columns) == FIG3_COLUMNS and len(f) == 1
    g = f.iloc[0]
    assert (g.instance, int(g.seed), int(g.comparison), g.rule) == ("small_low", seed, k, "median rule")
    w = pd.read_csv(a / "comparisons.csv")
    w = w[w.instance == "small_low"]
    r = (w.seed == seed) & (w.comparison == k)
    for v in ("no_risk", "count"):
        d = w[f"{v}_risk"] - w.proposed_risk
        assert g[f"d_{v}"] == pytest.approx(float(d[r].iloc[0]), rel=1e-12, abs=1e-12)
        assert g[f"median_{v}"] == pytest.approx(float(d.median()), rel=1e-12, abs=1e-12)


def test_cli_without_any_small_low_comparison_writes_the_tables_but_no_figure(tmp_path):
    dst = copy_small(tmp_path)
    for f in (dst / "ablation" / "runs").glob("small_low_NSGA2_none_*.npz"):   # no feasible schedule: no comparison
        d = dict(np.load(f))
        d["G"] = np.ones_like(d["G"])
        np.savez_compressed(f, **d)
    out = cli(dst)
    assert out.returncode == 0, out.stderr
    assert "fig3_gantt.png not drawn" in out.stdout
    a = dst / "ablation"
    assert (a / "table7.csv").exists() and (a / "comparisons.csv").exists() and not (a / "fig3_gantt.png").exists()
    assert not (a / "fig3_comparison.csv").exists()
    t = pd.read_csv(a / "table7.csv")
    assert (t[t.instance == "small_low"].n_seeds_without_comparison == len(config.SEEDS)).all()


@pytest.mark.parametrize("objectives, column", [("none", 0), ("none", 1), ("count", 0), ("count", 1), ("count", 2),
                                                ("risk", 0), ("risk", 1), ("risk", 2)])
def test_cli_stops_when_saved_objectives_disagree_with_the_recomputed_ones(tmp_path, objectives, column):
    """Each column of the run's own objectives is checked: makespan and imbalance ('none'); count, makespan and
    imbalance ('count'); risk, makespan and imbalance ('risk'). A run with a non-empty front is tampered with."""
    dst = copy_small(tmp_path)
    folder = "main" if objectives == "risk" else "ablation"
    f = dst / folder / "runs" / f"small_low_NSGA2_{objectives}_2005.npz"
    d = dict(np.load(f))
    d["F"] = d["F"].astype(float)
    d["F"][:, column] += 1.0
    np.savez_compressed(f, **d)
    out = cli(dst)
    assert out.returncode == 1 and "Traceback" not in out.stderr
    err = out.stderr.strip()
    assert err.startswith("ERROR") and len(err.splitlines()) == 1 and f.name in err
    assert not (dst / "ablation" / "table7.csv").exists()


def test_cli_stops_when_a_front_schedule_is_infeasible_when_recomputed(tmp_path):
    dst = copy_small(tmp_path)
    f = dst / "ablation" / "runs" / "small_low_NSGA2_count_2005.npz"
    d = dict(np.load(f))
    n = d["X"].shape[1] // 2
    d["X"] = d["X"].astype(float)
    d["X"][:, n:] = 0.0                     # every task starts at 0: same-developer tasks overlap (Eq. 19); G kept
    np.savez_compressed(f, **d)
    out = cli(dst)
    assert out.returncode == 1 and "Traceback" not in out.stderr
    err = out.stderr.strip()
    assert err.startswith("ERROR") and len(err.splitlines()) == 1 and f.name in err and "infeasible" in err
    assert not (dst / "ablation" / "table7.csv").exists()


def test_cli_removes_a_stale_figure_only_when_it_succeeds(tmp_path):
    dst = copy_small(tmp_path)
    a = dst / "ablation"
    stale = ["fig3_gantt.png", "fig3_comparison.csv"]
    for name in stale:
        (a / name).write_text("stale")
    out = cli(dst, "--gantt", "small_low", "2000", "999")        # error: nothing written, nothing removed
    assert out.returncode == 1
    assert all((a / name).read_text() == "stale" for name in stale)
    for f in (dst / "ablation" / "runs").glob("small_low_NSGA2_none_*.npz"):   # success, but no figure drawn
        d = dict(np.load(f))
        d["G"] = np.ones_like(d["G"])
        np.savez_compressed(f, **d)
    out = cli(dst)
    assert out.returncode == 0, out.stderr
    assert "fig3_gantt.png not drawn" in out.stdout
    assert not any((a / name).exists() for name in stale)


def test_panels_use_the_model_names_of_the_paper():
    from src.ablation import TITLES
    assert list(TITLES.values()) == ["(a) First variant", "(b) Second variant", "(c) Proposed model"]
