import re
from math import floor
import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD
import config
from src.fronts import nondominated

K_TOL = 1e-9   # in units of k = 10 r: a best point less than 1e-10 below a one-decimal value r counts as ON it
DECIMALS = 6   # objective values equal to 6 decimals are the same value (as in src/fronts.nondominated)


class MetricsError(ValueError):
    """The saved results cannot be scored (constant objective, empty front, impossible exact front...)."""


def run_front(X, F, G):
    """Front of a run = distinct non-dominated rows among the feasible ones (all G <= 0)."""
    ok = np.flatnonzero((np.asarray(G) <= 0).all(1))
    i = ok[nondominated(np.asarray(F)[ok])] if len(ok) else ok
    return np.asarray(X)[i], np.asarray(F, float)[i]


def reference_front(fronts):
    """Distinct non-dominated points of the union of the given (X, F) fronts."""
    X = np.vstack([x for x, _ in fronts])
    F = np.vstack([f for _, f in fronts])
    i = nondominated(F)
    return X[i], F[i]


def bounds(F_ref, instance=""):
    """Per-objective min and range of the reference front. A constant objective cannot be
    normalised, so it stops with an error instead of giving silently scale-dependent HV/IGD. Constant = a single
    value when rounded to DECIMALS."""
    lo, hi = F_ref.min(0), F_ref.max(0)
    span = hi - lo
    flat = [j for j in range(F_ref.shape[1]) if np.unique(F_ref[:, j].round(DECIMALS)).size == 1]
    if flat:
        raise MetricsError(f"instance {instance}: objective {flat[0] + 1} has the same value in every point of the "
                         "reference front, so it cannot be normalised")
    return lo, span


def normalise(F, lo, span):
    return (np.asarray(F, float) - lo) / span


def hv_reference(normalised_fronts):
    """HV reference value: smallest one-decimal r > 1 that keeps >= 1 point of EVERY run strictly inside [0, r]^3.
    Worked on integers k = 10 r; a best point within K_TOL (k units) below k/10 counts as on it (r goes up)."""
    worst = -np.inf
    for F in normalised_fronts:
        if len(F) == 0:
            raise MetricsError("a run has an empty front: no HV reference value keeps one of its points inside")
        worst = max(worst, float(np.asarray(F).max(1).min()))
    k = max(11, floor(worst * 10 + K_TOL) + 1)
    return k / 10


def hv(Fn, r):
    """Hypervolume of a normalised front w.r.t. (r, r, r); points outside the box add nothing."""
    return float(HV(ref_point=np.full(Fn.shape[1], r))(Fn)) if len(Fn) else 0.0


def igd(Fn, Rn):
    """IGD of a normalised front w.r.t. the normalised reference front."""
    return float(IGD(Rn)(Fn))


def _labels(run):
    return {k: v for k, v in run.items() if k not in ("X", "F")}


def _names(runs):
    return "; ".join(f"{r['instance']} {r['algorithm']} {r['seed']}" for r in runs)


def score(runs, build=lambda run: True, reference=None, allow_no_tradeoff=False):
    """Score every run. The runs selected by `build` make the reference front of each instance (unless
    `reference` gives it: instance -> (X, F)) and the single r of the analysis. Returns (rows, r, refs) with
    refs: instance -> dict(X, F, lo, span, tradeoff).
    allow_no_tradeoff: an instance whose reference front has a constant objective (no trade-off) gets hv = igd = NaN
    and is left out of r instead of stopping; rows then also hold tradeoff, n_ref and ref_found (reference-front
    points present in the run's front, rows equal to DECIMALS as in the front de-duplication)."""
    empty = [run for run in runs if len(run["F"]) == 0]
    if empty:
        raise MetricsError(f"empty front (no feasible solution) in run(s): {_names(empty)}")
    refs = {}
    for inst in dict.fromkeys(run["instance"] for run in runs):
        if reference is not None:
            X, F = reference[inst]
        else:
            X, F = reference_front([(r["X"], r["F"]) for r in runs if r["instance"] == inst and build(r)])
        try:
            lo, span = bounds(F, inst)
        except MetricsError:
            if not allow_no_tradeoff:
                raise
            refs[inst] = dict(X=X, F=F, lo=None, span=None, tradeoff=False)
            continue
        refs[inst] = dict(X=X, F=F, lo=lo, span=span, tradeoff=True)
    if allow_no_tradeoff and not any(ref["tradeoff"] for ref in refs.values()):
        raise MetricsError("no instance has a trade-off: every reference front has a constant objective")
    norm = [normalise(run["F"], ref["lo"], ref["span"]) if ref["tradeoff"] else None
            for run, ref in ((run, refs[run["instance"]]) for run in runs)]
    r = hv_reference([n for run, n in zip(runs, norm) if build(run) and n is not None])
    rows = []
    for run, n in zip(runs, norm):
        ref = refs[run["instance"]]
        row = dict(_labels(run), n_front=len(run["F"]),
                   hv=hv(n, r) if n is not None else np.nan,
                   igd=igd(n, normalise(ref["F"], ref["lo"], ref["span"])) if n is not None else np.nan)
        if allow_no_tradeoff:
            row.update(tradeoff=ref["tradeoff"], n_ref=len(ref["F"]), ref_found=_found(ref["F"], run["F"]))
        rows.append(row)
    return pd.DataFrame(rows), r, refs


def _found(R, F):
    """Number of points of R present in F (some row of F equal to it when both are rounded to DECIMALS)."""
    R, F = np.asarray(R, float).round(DECIMALS)[:, None, :], np.asarray(F, float).round(DECIMALS)[None, :, :]
    return int((R == F).all(2).any(1).sum())


def ranking(rows, metric):
    """Reference-front sensitivity: algorithms ordered by mean HV (higher first) or mean IGD (lower first),
    e.g. 'NSGA2>SMSEMOA>NSGA3'; exactly equal means are written as a tie, 'NSGA2=NSGA3>SMSEMOA' (tied names alphabetical)."""
    order = rows.groupby("algorithm")[metric].mean().sort_values(ascending=(metric == "igd"), kind="stable")
    text = order.index[0]
    for prev, (name, mean) in zip(order.values, list(order.items())[1:]):
        text += ("=" if mean == prev else ">") + name
    return text


def _means(rows, metric, prefix):
    return {f"{prefix}_mean_{a}": v for a, v in rows.groupby("algorithm")[metric].mean().items()}


def reference_sensitivity(runs, main_rows=None):
    """Reference-front sensitivity: per instance, reference front (normalisation and r) rebuilt WITHOUT each
    algorithm in turn; the ranking of all three algorithms is compared with the ranking under the full reference front. Returns the
    table (instance, excluded, metric, main_ranking, new_ranking, same, main_mean_<alg>..., new_mean_<alg>...);
    the r of each exclusion is in table.attrs["r"]."""
    main_rows = score(runs)[0] if main_rows is None else main_rows
    table, rs = [], {}
    for excluded in dict.fromkeys(run["algorithm"] for run in runs):
        new_rows, rs[excluded], _ = score(runs, build=lambda run: run["algorithm"] != excluded)
        for inst in dict.fromkeys(run["instance"] for run in runs):
            for metric in ("hv", "igd"):
                m, n = main_rows[main_rows.instance == inst], new_rows[new_rows.instance == inst]
                old, new = ranking(m, metric), ranking(n, metric)
                table.append(dict(instance=inst, excluded=excluded, metric=metric, main_ranking=old,
                                  new_ranking=new, same=old == new, **_means(m, metric, "main"),
                                  **_means(n, metric, "new")))
    out = pd.DataFrame(table).sort_values(["instance", "excluded", "metric"], kind="stable")
    out.attrs["r"] = rs
    return out.reset_index(drop=True)


def _summary(rows, by):
    g = rows.groupby(by, sort=False)
    out = g.agg(n=("hv", "size"), hv_mean=("hv", "mean"), hv_sd=("hv", "std"),
                igd_mean=("igd", "mean"), igd_sd=("igd", "std"))
    return out.reset_index()


def baseline_analysis(main_runs, baseline_runs, seeds):
    """Constructive baseline: reference front per instance = algorithms' main runs with the baseline `seeds` + baseline
    runs; own normalisation and own r. Returns (rows, summary per instance and method, r)."""
    seeds = set(seeds)
    runs = [run for run in main_runs if run["seed"] in seeds] + list(baseline_runs)
    rows, r, _ = score(runs)
    rows = rows.rename(columns={"algorithm": "method"})[["instance", "method", "seed", "hv", "igd"]]
    return rows, _summary(rows, ["instance", "method"]), r


def exact_analysis(runs, exact):
    """Exact Pareto front: normalised with the EXACT front's min/max, r over the runs, HV % of the exact front's HV and
    IGD to the exact front. Stops if a run point is not weakly dominated by some exact point (within config.EPS),
    or HV % exceeds 100 (second safeguard): the front would not be exact. Returns (rows, summary with the min-max HV % per algorithm and overall, r)."""
    inst = runs[0]["instance"]
    E = np.asarray(exact[1], float)
    rows, r, refs = score(runs, reference={inst: exact})
    beats = [run for run in runs if not _covered(run["F"], E)]
    if beats:
        raise MetricsError(f"exact Pareto front: point(s) of run(s) {_names(beats)} are not covered by the exact front "
                           "(dominate it or lie outside it)")
    ref = refs[inst]
    hv_exact = hv(normalise(ref["F"], ref["lo"], ref["span"]), r)
    rows["hv_percent"] = 100 * rows.hv / hv_exact
    over = [run for run, p in zip(runs, rows.hv_percent) if p > 100 + 1e-9]
    if over:
        raise MetricsError(f"exact Pareto front: HV above 100% of the exact front in run(s) {_names(over)}")
    rows = rows[["algorithm", "seed", "hv", "hv_percent", "igd"]]
    parts = [(a, g.hv_percent) for a, g in rows.groupby("algorithm", sort=False)] + [("all", rows.hv_percent)]
    summary = pd.DataFrame([dict(algorithm=a, hv_percent_min=v.min(), hv_percent_max=v.max(), hv_exact=hv_exact)
                            for a, v in parts])
    return rows, summary, r


def _covered(F, E, tol=config.EPS):
    """True if every row of F is weakly dominated by some row of E (E <= F + tol in every objective). This holds
    for any feasible point when E is the exact front; differences below config.EPS are round-off."""
    F, E = np.asarray(F, float)[:, None, :], E[None, :, :]
    return bool((E <= F + tol).all(2).any(1).all())


def condition(instance):
    """Additional instances: condition of an instance stem, e.g. 'small_low_2' -> 'small_low' (main instances: the stem)."""
    return re.sub(r"_\d+$", "", instance)


def additional_analysis(additional_runs, main_runs, seeds=config.ADDITIONAL_SEEDS):
    """Additional instances (descriptive analysis; the instance is the replication unit): the additional
    instances plus the main instances (their runs with `seeds`); own reference front per instance, one r over all.
    An instance whose reference front has a constant objective has no trade-off: hv = igd = NaN, left out of r and
    of the summary. Returns (rows, summary, r); summary per scale and coupling combination, and algorithm: mean
    over the seeds of each instance, then mean and SD (ddof=1) over the trade-off instances."""
    seeds = tuple(seeds)
    other = [run for run in additional_runs if run["seed"] not in seeds]
    if other:
        raise MetricsError(f"additional instances: run(s) with a seed outside {seeds}: {_names(other)}")
    runs = list(additional_runs) + [run for run in main_runs if run["seed"] in seeds]
    counts = pd.Series({run["instance"]: condition(run["instance"]) for run in runs}).value_counts()
    if counts.empty or (counts != 5).any():
        found = ", ".join(f"{c}: {n}" for c, n in counts.sort_index().items()) or "none"
        raise MetricsError(f"additional instances: needs 5 instances per scale and coupling combination "
                           f"(4 additional + the main one); "
                           f"found {found}")
    have = pd.Series([(run["instance"], run["algorithm"], run["seed"]) for run in runs]).value_counts()
    algorithms = list(dict.fromkeys(run["algorithm"] for run in runs))
    bad = [f"{i} {a} seed {s} ({have.get((i, a, s), 0)} runs)"
           for i in dict.fromkeys(run["instance"] for run in runs) for a in algorithms for s in seeds
           if have.get((i, a, s), 0) != 1]
    if bad:
        raise MetricsError("additional instances: needs exactly one run per instance, algorithm and seed; "
                           + "; ".join(bad))
    rows, r, _ = score(runs, allow_no_tradeoff=True)
    rows["condition"] = rows.instance.map(condition)
    rows = rows[["instance", "condition", "algorithm", "seed", "tradeoff", "n_ref", "ref_found", "hv", "igd"]]
    rows = rows.sort_values(["condition", "instance", "algorithm", "seed"], key=_condition_order, kind="stable")
    rows = rows.reset_index(drop=True)
    return rows, _additional_summary(rows), r


def _condition_order(col):
    """Sort key: conditions in the order of config.MAIN_INSTANCES (then any other), other columns as they are."""
    if col.name != "condition":
        return col
    order = list(config.MAIN_INSTANCES)
    return col.map(lambda c: (order.index(c), "") if c in order else (len(order), c))


def _additional_summary(rows):
    """Per scale and coupling combination, and algorithm: hv/igd averaged over the seeds of each instance, then
    over the trade-off instances."""
    inst = rows.groupby(["condition", "algorithm", "instance"], sort=False).agg(
        tradeoff=("tradeoff", "all"), hv=("hv", "mean"), igd=("igd", "mean")).reset_index()
    out = []
    for (c, a), g in inst.groupby(["condition", "algorithm"], sort=False):
        t = g[g.tradeoff]
        out.append(dict(condition=c, algorithm=a, n_instances=len(t), n_no_tradeoff=int((~g.tradeoff).sum()),
                        hv_mean=t.hv.mean(), hv_sd=t.hv.std(ddof=1), igd_mean=t.igd.mean(), igd_sd=t.igd.std(ddof=1)))
    return pd.DataFrame(out)
