import codecs
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from config import ROOT
from src.statistics import (PAIRS, StatisticsError, holm, a12, summary, wilcoxon_holm, a12_table, format_summary,
                            friedman, friedman_table, gate, statistics_tables, ALPHA, check_main)
import config


def metrics_file(results):
    """Where run_statistics.py reads the main metrics (results/main/metrics.csv); the folder is created."""
    (results / "main").mkdir(parents=True, exist_ok=True)
    return results / "main" / "metrics.csv"


# ---------- hand examples ----------
def test_holm_hand_example():
    # sorted 0.01, 0.02, 0.04 -> 3*0.01=0.03, max(0.03, 2*0.02=0.04)=0.04, max(0.04, 1*0.04)=0.04 (original order kept)
    assert np.allclose(holm([0.04, 0.01, 0.02]), [0.04, 0.03, 0.04])


def test_holm_is_monotone_and_capped_at_one():
    # sorted 0.03, 0.04, 0.5 -> 0.09, max(0.09, 0.08)=0.09, 0.5 ; and 0.6*2 capped at 1
    assert np.allclose(holm([0.5, 0.03, 0.04]), [0.5, 0.09, 0.09])
    assert np.allclose(holm([0.6, 0.7]), [1.0, 1.0])


def test_a12_hand_examples():
    assert a12([3, 4, 5], [0, 1, 2]) == 1.0
    assert a12([0, 1, 2], [3, 4, 5]) == 0.0
    assert a12([1, 1, 1], [1, 1, 1]) == 0.5
    # pairs (x > y): 2>1 counts 1, 2=2 counts 0.5, 1=1 counts 0.5 -> (1 + 0.5 + 0.5) / 4
    assert a12([1, 2], [1, 2]) == 0.5
    assert a12([2, 3], [1, 2]) == (1 + 0.5 + 1 + 1) / 4


# ---------- long-table functions ----------
def long_table(seed=0, n=12, instances=("small_low", "large_high")):
    rng = np.random.default_rng(seed)
    rows = []
    for inst in instances:
        for k, alg in enumerate(("NSGA2", "NSGA3", "SMSEMOA")):
            for s in range(2000, 2000 + n):
                rows.append(dict(instance=inst, algorithm=alg, seed=s, hv=rng.random() + 0.1 * k,
                                 igd=rng.random() - 0.1 * k))
    return pd.DataFrame(rows)


def test_summary_mean_sd_ddof1_and_n():
    t = long_table()
    s = summary(t, "hv")
    v = t[(t.instance == "small_low") & (t.algorithm == "NSGA3")].hv
    row = s[(s.instance == "small_low") & (s.algorithm == "NSGA3")].iloc[0]
    assert row["mean"] == pytest.approx(v.mean()) and row["sd"] == pytest.approx(np.std(v, ddof=1)) and row["n"] == 12


def test_pairing_is_by_seed_not_by_row_order():
    t = long_table()
    shuffled = t.sample(frac=1, random_state=3).reset_index(drop=True)
    for metric in ("hv", "igd"):
        pd.testing.assert_frame_equal(wilcoxon_holm(t, metric), wilcoxon_holm(shuffled, metric))
        pd.testing.assert_frame_equal(a12_table(t, metric), a12_table(shuffled, metric))


def test_wilcoxon_uses_the_pairs_in_the_paper_order():
    w = wilcoxon_holm(long_table(), "hv")
    assert list(w.index) == [f"{a} vs {b}" for a, b in PAIRS]
    assert PAIRS == (("SMSEMOA", "NSGA2"), ("SMSEMOA", "NSGA3"), ("NSGA2", "NSGA3"))
    assert list(w.columns) == ["small_low", "large_high"]


def test_wilcoxon_matches_scipy_paired_on_seed():
    from scipy.stats import wilcoxon
    t = long_table()
    sub = t[t.instance == "small_low"].pivot(index="seed", columns="algorithm", values="hv")
    raw = [wilcoxon(sub[a], sub[b]).pvalue for a, b in PAIRS]
    assert np.allclose(wilcoxon_holm(t, "hv")["small_low"].values, holm(raw))


def test_a12_direction_first_algorithm_larger():
    t = long_table()
    t.loc[t.algorithm == "SMSEMOA", "hv"] += 10
    a = a12_table(t, "hv")
    assert (a.loc["SMSEMOA vs NSGA2"] == 1.0).all() and (a.loc["SMSEMOA vs NSGA3"] == 1.0).all()


def test_missing_seed_for_pairing_is_an_error():
    t = long_table()
    t = t[~((t.instance == "large_high") & (t.algorithm == "NSGA3") & (t.seed == 2005))]
    with pytest.raises(StatisticsError, match="large_high.*NSGA3.*2005"):
        wilcoxon_holm(t, "hv")
    with pytest.raises(StatisticsError):
        a12_table(t, "igd")


def test_friedman_matches_scipy_paired_on_seed():
    from scipy.stats import friedmanchisquare
    t = long_table()
    sub = t[t.instance == "large_high"].pivot(index="seed", columns="algorithm", values="igd")
    want = friedmanchisquare(sub["NSGA2"], sub["NSGA3"], sub["SMSEMOA"]).pvalue
    assert friedman(t, "igd")["large_high"] == pytest.approx(want)
    shuffled = t.sample(frac=1, random_state=5).reset_index(drop=True)
    pd.testing.assert_frame_equal(friedman_table(t), friedman_table(shuffled))
    assert list(friedman_table(t).columns) == ["hv_p", "igd_p"]


def test_gate_marks_pairwise_cells_na_where_friedman_not_significant():
    w = pd.DataFrame({"a": [0.01, 0.02, 0.03], "b": [0.5, 0.6, 0.7]}, index=["x", "y", "z"])
    g = gate(w, pd.Series({"a": 0.049, "b": 0.05}))
    assert list(g["a"]) == [0.01, 0.02, 0.03] and list(g["b"]) == ["N/A"] * 3
    assert ALPHA == 0.05


def test_statistics_tables_gate_wilcoxon_but_not_a12():
    t = long_table()
    t.loc[(t.instance == "small_low") & (t.algorithm == "SMSEMOA"), "hv"] += 10   # Friedman significant there
    tables = statistics_tables(t)
    f = tables["friedman"]
    for inst in ("small_low", "large_high"):
        cells = list(tables["wilcoxon_holm_hv"][inst])
        if f.loc[inst, "hv_p"] < ALPHA:
            assert all(c != "N/A" for c in cells)
        else:
            assert cells == ["N/A"] * 3
        assert all(c != "N/A" for c in tables["a12_hv"][inst])
    assert f.loc["small_low", "hv_p"] < ALPHA


def test_holm_rejects_nan():
    with pytest.raises(StatisticsError, match="NaN"):
        holm([0.01, np.nan, 0.2])


def identical_pair_table():
    # NSGA2 == NSGA3 on every seed of small_low; SMSEMOA much larger there, so Friedman is significant (gate open)
    t = long_table()
    sl = t.instance == "small_low"
    t.loc[sl & (t.algorithm == "NSGA3"), "hv"] = t.loc[sl & (t.algorithm == "NSGA2"), "hv"].values
    t.loc[sl & (t.algorithm == "SMSEMOA"), "hv"] += 10
    return t


def test_all_zero_differences_with_open_gate_is_an_error():
    t = identical_pair_table()
    assert friedman(t, "hv")["small_low"] < ALPHA
    with pytest.raises(StatisticsError, match="small_low.*hv.*NSGA2 vs NSGA3"):
        statistics_tables(t)


def test_nan_wilcoxon_p_with_open_gate_is_an_error(monkeypatch):
    import src.statistics as st
    t = long_table()
    t.loc[(t.instance == "small_low") & (t.algorithm == "SMSEMOA"), "hv"] += 10
    real = st.wilcoxon
    monkeypatch.setattr(st, "wilcoxon", lambda x, y: type("R", (), {"pvalue": np.nan})()
                        if x.name == "SMSEMOA" and y.name == "NSGA3" else real(x, y))
    with pytest.raises(StatisticsError, match="small_low.*hv.*SMSEMOA vs NSGA3"):
        statistics_tables(t)


def test_undefined_wilcoxon_is_ignored_where_gated():
    # large_high igd: NSGA3 identical to NSGA2 (Wilcoxon undefined), SMSEMOA = NSGA2 +/- 0.01 alternately, so the
    # rank sums are equal and Friedman p = 1 (a real, non-NaN p >= 0.05): gate closed, cells N/A, no error
    t = long_table()
    lh = t.instance == "large_high"
    base = t.loc[lh & (t.algorithm == "NSGA2"), "igd"].values
    t.loc[lh & (t.algorithm == "NSGA3"), "igd"] = base
    t.loc[lh & (t.algorithm == "SMSEMOA"), "igd"] = base + 0.01 * np.where(np.arange(len(base)) % 2, 1, -1)
    p = friedman(t, "igd")["large_high"]
    assert not np.isnan(p) and p >= ALPHA
    assert list(statistics_tables(t)["wilcoxon_holm_igd"]["large_high"]) == ["N/A"] * 3


def test_nan_friedman_is_an_error():
    # all three algorithms identical on large_high igd: Friedman undefined (NaN) -> error, never a silent N/A
    t = long_table()
    lh = t.instance == "large_high"
    for alg in ("NSGA3", "SMSEMOA"):
        t.loc[lh & (t.algorithm == alg), "igd"] = t.loc[lh & (t.algorithm == "NSGA2"), "igd"].values
    with pytest.raises(StatisticsError, match="large_high.*igd.*Friedman"):
        friedman(t, "igd")
    with pytest.raises(StatisticsError, match="large_high.*igd.*Friedman"):
        statistics_tables(t)


def test_cli_nan_friedman_is_one_line_error(tmp_path):
    t = main_table()
    m = t.instance == "medium_high"
    for alg in ("NSGA3", "SMSEMOA"):
        t.loc[m & (t.algorithm == alg), "hv"] = t.loc[m & (t.algorithm == "NSGA2"), "hv"].values
    t.to_csv(metrics_file(tmp_path), index=False)
    out = subprocess.run(CLI + ["--results", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 1 and "Traceback" not in out.stderr
    assert len(out.stderr.strip().splitlines()) == 1 and "medium_high" in out.stderr and "Friedman" in out.stderr
    assert not (tmp_path / "main" / "statistics").exists()


def test_duplicated_seed_is_an_error():
    t = long_table()
    t = pd.concat([t, t.iloc[[0]]], ignore_index=True)
    with pytest.raises(StatisticsError, match="small_low.*NSGA2.*2000.*more than once"):
        statistics_tables(t)


def main_table():
    rows = [dict(instance=i, algorithm=a, seed=s, hv=float(s % 7) + k, igd=float(s % 5) - 0.1 * k)
            for i in config.MAIN_INSTANCES for k, a in enumerate(config.ALGORITHMS) for s in config.SEEDS]
    return pd.DataFrame(rows)


def test_check_main_accepts_the_full_design():
    check_main(main_table())


@pytest.mark.parametrize("change, message", [
    (lambda t: t[t.instance != "large_low"], "large_low"),
    (lambda t: t.assign(algorithm=t.algorithm.replace("NSGA3", "MOEAD")), "MOEAD"),
    (lambda t: t[~((t.instance == "medium_low") & (t.algorithm == "SMSEMOA") & (t.seed == 2029))], "2029"),
    (lambda t: t.assign(hv=t.hv.where(t.index != 5)), "NaN"),
    (lambda t: t.assign(igd=t.igd.where(t.index != 5)), "NaN"),
    (lambda t: t.assign(hv=t.hv.where(t.index != 5, np.inf)), "not finite"),
    (lambda t: pd.concat([t, t.iloc[[3]]]), "more than once"),
])
def test_check_main_rejects_other_designs(change, message):
    with pytest.raises(StatisticsError, match=message):
        check_main(change(main_table()))


def test_format_of_mean_and_sd():
    assert format_summary(160.77043, 66.8812) == "160.7704 (±66.88)"


# ---------- CLI ----------
CLI = [sys.executable, str(ROOT / "run_statistics.py")]
FILES = ["friedman.csv", "summary_hv.csv", "summary_igd.csv", "wilcoxon_holm_hv.csv", "wilcoxon_holm_igd.csv", "a12_hv.csv",
         "a12_igd.csv"]


def test_cli_end_to_end_on_small_runs(tmp_path):
    from conftest import small_results
    src = small_results()
    shutil.copy(src / "main" / "metrics.csv", metrics_file(tmp_path))
    out = subprocess.run(CLI + ["--results", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "fig1_hv.png" in out.stdout and "Figures" not in out.stdout
    assert_paper_layout(tmp_path / "main" / "statistics")


def test_cli_missing_metrics_is_one_line_error(tmp_path):
    out = subprocess.run(CLI + ["--results", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 1 and "Traceback" not in out.stderr
    assert len(out.stderr.strip().splitlines()) == 1 and "metrics.csv" in out.stderr


def test_cli_missing_seed_is_one_line_error(tmp_path):
    t = main_table()
    t[~((t.algorithm == "NSGA2") & (t.seed == 2003))].to_csv(metrics_file(tmp_path), index=False)
    out = subprocess.run(CLI + ["--results", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 1 and "Traceback" not in out.stderr
    assert len(out.stderr.strip().splitlines()) == 1 and "2003" in out.stderr
    assert not (tmp_path / "main" / "statistics").exists()


@pytest.mark.parametrize("change, message", [
    (lambda t: t[t.instance != "small_high"], "small_high"),
    (lambda t: t.assign(algorithm=t.algorithm.replace("NSGA2", "MOEAD")), "MOEAD"),
    (lambda t: t.assign(hv=t.hv.where(t.index != 7)), "NaN"),
    (lambda t: pd.concat([t, t.iloc[[3]]]), "more than once"),
])
def test_cli_invalid_design_is_one_line_error(tmp_path, change, message):
    change(main_table()).to_csv(metrics_file(tmp_path), index=False)
    out = subprocess.run(CLI + ["--results", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 1 and "Traceback" not in out.stderr
    assert len(out.stderr.strip().splitlines()) == 1 and message in out.stderr
    assert not (tmp_path / "main" / "statistics").exists()


def test_cli_writes_plain_utf8_csv(tmp_path):
    main_table().to_csv(metrics_file(tmp_path), index=False)
    out = subprocess.run(CLI + ["--results", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "fig1_hv.png" in out.stdout and "Figures" not in out.stdout
    raw = (tmp_path / "main" / "statistics" / "summary_hv.csv").read_bytes()
    assert not raw.startswith(codecs.BOM_UTF8) and "±".encode("utf-8") in raw


# ---------- one row per instance, instance summary and plots ----------
from config import DATA
from src.statistics import paper_layout, table1, figure


def assert_paper_layout(folder):
    """Every table has one row per instance, in the order of MAIN_INSTANCES."""
    for f in FILES:
        t = pd.read_csv(folder / f, index_col=0, keep_default_na=False)
        assert t.index.name == "instance" and list(t.index) == list(config.MAIN_INSTANCES), f
    assert list(pd.read_csv(folder / "friedman.csv", index_col=0).columns) == ["hv_p", "igd_p"]
    assert list(pd.read_csv(folder / "summary_hv.csv", index_col=0).columns) == ["NSGA2", "NSGA3", "SMSEMOA"]
    assert list(pd.read_csv(folder / "a12_hv.csv", index_col=0).columns) == [f"{a} vs {b}" for a, b in PAIRS]


def test_cli_writes_tables_in_paper_layout_with_the_same_values(tmp_path):
    t = main_table()
    t.to_csv(metrics_file(tmp_path), index=False)
    out = subprocess.run(CLI + ["--results", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "fig1_hv.png" in out.stdout and "Figures" not in out.stdout
    assert_paper_layout(tmp_path / "main" / "statistics")
    expected = statistics_tables(t)
    for name, table in expected.items():
        written = pd.read_csv(tmp_path / "main" / "statistics" / f"{name}.csv", index_col=0, keep_default_na=False)
        want = paper_layout(table)
        assert written.shape == want.shape, name
        assert (written.astype(str).values == want.astype(str).values).all() or \
            np.allclose(written.replace("N/A", np.nan).astype(float), want.replace("N/A", np.nan).astype(float),
                        equal_nan=True), name


def test_paper_layout_turns_instance_columns_into_rows():
    t = pd.DataFrame({"small_low": [1, 2], "large_high": [3, 4]}, index=["NSGA2", "NSGA3"])
    p = paper_layout(t)
    assert list(p.index) == ["small_low", "large_high"] and p.index.name == "instance"
    assert list(p.columns) == ["NSGA2", "NSGA3"] and p.loc["large_high", "NSGA3"] == 4
    f = pd.DataFrame({"hv_p": [0.1]}, index=pd.Index(["small_low"], name="instance"))
    assert paper_layout(f).equals(f)            # already one row per instance


def test_table1_has_the_columns_of_table_1():
    t = table1(DATA / "main")
    assert t.index.name == "instance" and list(t.index) == list(config.MAIN_INSTANCES)
    assert list(t.columns) == ["tasks", "developers", "teams", "dependencies", "cyclic_dependencies",
                               "average_coupling_degree"]
    assert t.loc["small_low"].tolist() == [50, 10, 3, 37, 2, 0.353]
    assert t.loc["large_high"].tolist() == [200, 30, 6, 220, 24, 0.651]


def test_figure_has_low_and_high_coupling_panels_with_one_line_per_algorithm():
    fig = figure(summary(main_table(), "hv"), "HV")
    low, high = fig.axes[:2]
    assert low.get_title() == "Low coupling" and high.get_title() == "High coupling"
    assert [x.get_text() for x in low.get_xticklabels()] == ["Small-Low", "Medium-Low", "Large-Low"]
    assert len(low.get_lines()) == 3 and len(high.get_lines()) == 3


def test_cli_writes_table1_and_figures(tmp_path):
    main_table().to_csv(metrics_file(tmp_path), index=False)
    out = subprocess.run(CLI + ["--results", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "fig1_hv.png" in out.stdout and "Figures" not in out.stdout
    assert pd.read_csv(tmp_path / "main" / "table1.csv", index_col=0).equals(table1(DATA / "main"))
    assert not (tmp_path / "table1.csv").exists()
    for name in ("fig1_hv", "fig2_igd"):
        assert (tmp_path / "main" / "statistics" / f"{name}.png").stat().st_size > 1000, name
    assert not list((tmp_path / "main" / "statistics").glob("*.pdf"))


def test_cli_error_writes_no_table1(tmp_path):
    out = subprocess.run(CLI + ["--results", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 1 and not (tmp_path / "main" / "table1.csv").exists()
