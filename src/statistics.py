import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import wilcoxon, friedmanchisquare
import config
from src.instance import load_instance

ALGORITHMS = ("NSGA2", "NSGA3", "SMSEMOA")
ALPHA = 0.05      # Friedman gate for the pairwise tests
NA = "N/A"
PAIRS = (("SMSEMOA", "NSGA2"), ("SMSEMOA", "NSGA3"), ("NSGA2", "NSGA3"))   # order of the rows of the pairwise tables


class StatisticsError(ValueError):
    """The metrics table cannot be analysed (e.g. a seed missing for pairing)."""


def holm(p):
    """Holm step-down adjusted p-values (as statsmodels multipletests(method='holm')), in the input order."""
    p = np.asarray(p, float)
    if np.isnan(p).any():
        raise StatisticsError(f"Holm correction got a NaN p-value: {p.tolist()}")
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def a12(a, b):
    """Vargha-Delaney A12: pairs x in a, y in b with x > y count 1, ties 0.5, divided by m n."""
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None, :]
    return float(((a > b).sum() + 0.5 * (a == b).sum()) / (a.size * b.size))


def _instances(rows):
    """Instances in a fixed order, independent of the row order: config.MAIN_INSTANCES, then any other name
    alphabetically."""
    known = list(config.MAIN_INSTANCES)
    present = set(rows.instance)
    return [i for i in known if i in present] + sorted(present - set(known))


def check_main(rows):
    """Main experiment (no failed runs): instances exactly config.MAIN_INSTANCES, algorithms exactly
    ALGORITHMS, each instance/algorithm with exactly the seeds config.SEEDS once, and no NaN hv/igd."""
    def names(values):
        return ", ".join(sorted(map(str, values)))
    for col in ("instance", "algorithm", "seed", "hv", "igd"):
        if col not in rows.columns:
            raise StatisticsError(f"metrics table has no column {col!r}")
    for col, want in (("instance", config.MAIN_INSTANCES), ("algorithm", ALGORITHMS)):
        got = set(rows[col])
        if got != set(want):
            raise StatisticsError(f"{col}s must be exactly {names(want)}; missing: {names(set(want) - got) or '-'}; "
                                  f"unknown: {names(got - set(want)) or '-'}")
    for metric in ("hv", "igd"):
        nan = rows[~np.isfinite(rows[metric].astype(float))]
        if len(nan):
            raise StatisticsError(f"{metric} is NaN or not finite in run(s): " + "; ".join(
                f"{r.instance} {r.algorithm} {r.seed}" for r in nan.itertuples()))
    seeds = set(config.SEEDS)
    for (inst, alg), g in rows.groupby(["instance", "algorithm"], sort=False):
        dup = sorted(set(g.seed[g.seed.duplicated()]))
        if dup:
            raise StatisticsError(f"instance {inst}, {alg}: seed(s) {dup} appear more than once")
        if set(g.seed) != seeds:
            raise StatisticsError(f"instance {inst}, {alg}: seeds must be {min(seeds)}-{max(seeds)}; missing: "
                                  f"{sorted(seeds - set(g.seed)) or '-'}; unknown: {sorted(set(g.seed) - seeds) or '-'}")


def summary(rows, metric):
    """Per instance and algorithm: mean, SD (ddof=1) and n of `metric`; NaN (failed runs) skipped."""
    g = rows.groupby(["instance", "algorithm"], sort=False)[metric]
    return g.agg(mean="mean", sd="std", n="count").reset_index()


def format_summary(mean, sd):
    """Format of the mean (SD) tables, e.g. '1.0621 (±0.07)'."""
    return f"{mean:.4f} (±{sd:.2f})"


def summary_table(rows, metric):
    """Layout: rows = algorithms, columns = instances, cells 'mean (±sd)'."""
    s = summary(rows, metric)
    t = s.assign(cell=[format_summary(m, d) for m, d in zip(s["mean"], s["sd"])])
    t = t.pivot(index="algorithm", columns="instance", values="cell")
    return t.loc[[a for a in ALGORITHMS if a in t.index], _instances(rows)]


def paired(rows, instance, metric):
    """Seed-aligned values of `metric` for one instance: DataFrame indexed by seed, one column per algorithm,
    built by merging on seed. Any missing value raises StatisticsError."""
    sub = rows[rows.instance == instance]
    table = None
    for alg in ALGORITHMS:
        part = sub[sub.algorithm == alg][["seed", metric]]
        if part.seed.duplicated().any():
            raise StatisticsError(f"instance {instance}, {alg}: seed(s) "
                                  f"{sorted(set(part.seed[part.seed.duplicated()]))} appear more than once")
        part = part.rename(columns={metric: alg})
        table = part if table is None else table.merge(part, on="seed", how="outer")
    table = table.set_index("seed").sort_index()
    bad = table.isna()
    if bad.any().any():
        missing = [f"{alg} seed(s) {list(table.index[bad[alg]])}" for alg in ALGORITHMS if bad[alg].any()]
        raise StatisticsError(f"instance {instance}: {metric} missing for pairing: " + "; ".join(missing))
    return table


def _per_pair(rows, metric, stat):
    out = {}
    for inst in _instances(rows):
        t = paired(rows, inst, metric)
        out[inst] = [stat(t[a], t[b]) for a, b in PAIRS]
    return pd.DataFrame(out, index=[f"{a} vs {b}" for a, b in PAIRS]).rename_axis("comparison")


def _wilcoxon_p(x, y):
    """Raw Wilcoxon p, or NaN when the test is undefined: NaN from scipy, or every paired difference zero
    (scipy 1.18 then returns p = 1.0 from an empty sample, with a RuntimeWarning)."""
    if (np.asarray(x, float) == np.asarray(y, float)).all():
        return np.nan
    return float(wilcoxon(x, y).pvalue)


def wilcoxon_holm(rows, metric, open_instances=None):
    """Per instance, scipy.stats.wilcoxon (default arguments) of each pair, paired by seed; Holm
    correction over the three p-values of the instance. Rows = comparisons, columns = instances.
    An undefined test (NaN p, or all differences zero) raises StatisticsError naming instance, metric and pair for
    the instances in `open_instances` (default: all); for the other (gated) instances the column is left NaN."""
    raw = _per_pair(rows, metric, _wilcoxon_p)
    out = raw.copy()
    for inst in raw.columns:
        bad = list(raw.index[raw[inst].isna()])
        if not bad:
            out[inst] = holm(raw[inst].values)
        elif open_instances is None or inst in open_instances:
            raise StatisticsError(f"instance {inst}, {metric}: Wilcoxon test undefined (NaN p or all paired "
                                  f"differences zero) for {', '.join(bad)}")
        else:
            out[inst] = np.nan
    return out


def friedman(rows, metric):
    """Per instance, scipy.stats.friedmanchisquare of the three algorithms, paired by seed. Series
    instance -> p. An undefined test (NaN p, e.g. all three algorithms identical on every seed) raises
    StatisticsError naming instance and metric: never a silent N/A through the gate."""
    out = {}
    for inst in _instances(rows):
        t = paired(rows, inst, metric)
        with np.errstate(invalid="ignore", divide="ignore"):
            p = float(friedmanchisquare(*(t[a] for a in ALGORITHMS)).pvalue)
        if np.isnan(p):
            raise StatisticsError(f"instance {inst}, {metric}: Friedman test undefined (NaN p; the three algorithms "
                                  "give identical values on every seed)")
        out[inst] = p
    return pd.Series(out, name=f"{metric}_p")


def friedman_table(rows):
    """Friedman table: rows = instances, columns hv_p, igd_p."""
    return pd.concat([friedman(rows, m) for m in ("hv", "igd")], axis=1).rename_axis("instance")


def gate(pvalues, friedman_p, alpha=ALPHA):
    """Reported pairwise table: the columns (instances) whose Friedman p is not below `alpha` become "N/A"."""
    out = pvalues.astype(object)
    for inst in out.columns:
        if not friedman_p[inst] < alpha:
            out[inst] = NA
    return out


def a12_table(rows, metric):
    """A12 of each pair per instance (unrounded)."""
    return _per_pair(rows, metric, lambda x, y: a12(x.values, y.values))


def statistics_tables(rows):
    """The reported tables (name -> DataFrame; p-values and A12 unrounded): friedman, then summary, wilcoxon_holm
    (gated by Friedman) and a12 for hv and igd."""
    f = friedman_table(rows)
    tables = {"friedman": f}
    for metric in ("hv", "igd"):
        tables[f"summary_{metric}"] = summary_table(rows, metric)
        p = f[f"{metric}_p"]
        w = wilcoxon_holm(rows, metric, list(p.index[p < ALPHA]))
        tables[f"wilcoxon_holm_{metric}"] = gate(w, p)
        tables[f"a12_{metric}"] = a12_table(rows, metric)
    return tables



def paper_layout(table):
    """One row per instance. Tables computed with instances as columns are transposed;
    a table that already has one row per instance (Friedman) is returned unchanged."""
    if table.index.name == "instance":
        return table
    out = table.T
    out.index.name = "instance"
    out.columns.name = None
    return out


def table1(folder):
    """Summary of the main instances in `folder` (one row per instance)."""
    rows = []
    for name in config.MAIN_INSTANCES:
        path = folder / f"{name}.xlsx"
        inst = load_instance(path)
        rows.append({"instance": name, "tasks": inst.n_tasks, "developers": inst.n_devs,
                     "teams": len(pd.read_excel(path, sheet_name="teams")), "dependencies": len(inst.src),
                     "cyclic_dependencies": int(inst.is_cyclic.sum()),
                     "average_coupling_degree": round(float(inst.coupling.mean()), 3)})
    return pd.DataFrame(rows).set_index("instance")


NAMES = {"small_low": "Small-Low", "small_high": "Small-High", "medium_low": "Medium-Low",
         "medium_high": "Medium-High", "large_low": "Large-Low", "large_high": "Large-High"}
LABELS = {"NSGA2": "NSGA-II", "NSGA3": "NSGA-III", "SMSEMOA": "SMS-EMOA"}
STYLES = {"NSGA2": dict(color="#1f77b4", marker="s", hatch="///"),
          "NSGA3": dict(color="#d62728", marker="o", hatch=None),
          "SMSEMOA": dict(color="#2ca02c", marker="^", hatch="...")}
GROUPS = {"Low coupling": ["small_low", "medium_low", "large_low"],
          "High coupling": ["small_high", "medium_high", "large_high"]}


def figure(summary_rows, metric_label):
    """HV or IGD plot: mean (line) and mean +/- SD (band) per algorithm, low-coupling instances left, high-coupling
    instances right. `summary_rows` is the output of summary(rows, metric)."""
    s = summary_rows.set_index(["algorithm", "instance"])
    fig = Figure(figsize=(12, 5))
    axes = fig.subplots(1, 2, sharey=True)
    for ax, (title, instances) in zip(axes, GROUPS.items()):
        x = [NAMES[i] for i in instances]
        for alg in ALGORITHMS:
            st = STYLES[alg]
            m = np.array([s.loc[(alg, i), "mean"] for i in instances])
            sd = np.array([s.loc[(alg, i), "sd"] for i in instances])
            ax.plot(x, m, label=LABELS[alg], marker=st["marker"], color=st["color"], linewidth=2.5, markersize=8,
                    zorder=10)
            ax.fill_between(x, m - sd, m + sd, color=st["color"], alpha=0.15, hatch=st["hatch"],
                            edgecolor=st["color"], linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Scale (problem size)")
        ax.grid(True, linestyle=":", alpha=0.4)
    axes[0].set_ylabel(f"{metric_label} mean and SD")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, title="Algorithms", frameon=True)
    fig.tight_layout(rect=[0, 0.1, 1, 1])
    return fig
