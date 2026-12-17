import numpy as np
import pandas as pd
from src.metrics import run_front

MODELS = ("no_risk", "count", "proposed")
VARIANTS = ("no_risk", "count")
RUNS = {"no_risk": ("ablation", "none"), "count": ("ablation", "count"), "proposed": ("main", "risk")}
TITLES = {"no_risk": "(a) First variant", "count": "(b) Second variant", "proposed": "(c) Proposed model"}
TOL = 1e-9     # relative round-off tolerance (equal makespans, equal risks)


# ---------- schedules of a run in original units ----------
def rescore(problem, X):
    """Proposed objectives of the schedules X: risk (Eq. 11), makespan (Eq. 12), imbalance (Eq. 13-15).
    `problem` must be SchedulingProblem(inst, "risk")."""
    return problem.evaluate(np.atleast_2d(np.asarray(X, float)), return_values_of=["F"])


def run_schedules(problem, X, F, G):
    """Front of a run under its own objectives (F, G as saved), rescored with the proposed objectives.
    When several feasible schedules share a front point (own objectives equal to 6 decimals, the front's
    duplicate rule), the one with the lowest Eq. (11) risk represents it (ties: first in the population) instead of
    the first one. rows = row of each schedule in the saved population X."""
    X, F = np.asarray(X, float), np.asarray(F, float)
    front, _ = run_front(np.arange(len(X))[:, None], F, G)
    if not len(front):
        return dict(rows=front[:, 0], X=X[:0], F=np.empty((0, 3)))
    ok = np.flatnonzero((np.asarray(G) <= 0).all(1))
    key = F.round(6)
    groups = [ok[(key[ok] == key[r]).all(1)] for r in front[:, 0]]
    risk = dict(zip(np.concatenate(groups), rescore(problem, X[np.concatenate(groups)])[:, 0]))
    rows = np.array([g[np.argmin([risk[i] for i in g])] for g in groups])
    return dict(rows=rows, X=X[rows], F=rescore(problem, X[rows]))


# ---------- common makespans ----------
def _equal(makespans, t, tol=TOL):
    return np.abs(np.asarray(makespans, float) - t) <= tol * t


def common_makespans(makespans, tol=TOL):
    """Makespans reached by every model, in ascending order; makespans = {model: makespans}. Two makespans are the
    same when they are equal up to round-off."""
    common = []
    for t in np.sort(np.concatenate([np.asarray(m, float).ravel() for m in makespans.values()])):
        if common and _equal(t, common[-1], tol):
            continue
        if all(_equal(m, t, tol).any() for m in makespans.values()):
            common.append(float(t))
    return common


def lowest_risk(F, inside):
    """Index (in F) of the lowest-risk schedule among `inside`; ties: imbalance, makespan, then first."""
    idx = np.flatnonzero(inside)
    order = np.lexsort((idx, F[idx, 1], F[idx, 2], F[idx, 0]))
    return int(idx[order[0]])


def match_seed(F_by_model):
    """Common makespans of one instance and seed with the index of each model's selected schedule (in its F)."""
    return [dict(makespan=t, **{m: lowest_risk(F, _equal(F[:, 1], t)) for m, F in F_by_model.items()})
            for t in common_makespans({m: F[:, 1] for m, F in F_by_model.items()})]


# ---------- comparison table ----------
def compare(proposed, variant, tol=TOL):
    """Whether the proposed model's risk is lower, equal or higher than the variant's (relative tolerance)."""
    if abs(proposed - variant) <= tol * max(1.0, abs(proposed), abs(variant)):
        return "equal"
    return "lower" if proposed < variant else "higher"


def summarise(comparisons, instances, seeds):
    """Comparison table: one row per instance and model, with the mean risk, makespan and
    imbalance of the compared schedules (averaged within each seed, then across seeds)."""
    rows = []
    for inst in instances:
        w = comparisons[comparisons.instance == inst] if len(comparisons) else comparisons
        with_comparison = w.seed.nunique() if len(w) else 0
        for m in MODELS:
            row = dict(instance=inst, model=m)
            for c in ("risk", "makespan", "imbalance"):
                row[c] = w.groupby("seed")[f"{m}_{c}"].mean().mean() if len(w) else np.nan
            row.update(n_seeds_with_comparison=with_comparison, n_seeds_without_comparison=len(seeds) - with_comparison,
                       n_comparisons=len(w))
            outcome = [compare(p, v) for p, v in zip(w["proposed_risk"], w[f"{m}_risk"])] if len(w) else []
            for col, key in (("proposed_lower", "lower"), ("equal", "equal"), ("proposed_higher", "higher")):
                row[col] = np.nan if m == "proposed" else outcome.count(key)
            rows.append(row)
    return pd.DataFrame(rows)


def analyse(schedules, instances, seeds):
    """schedules[(instance, seed, model)] = dict(file, rows, X, F). Returns comparisons (DataFrame, one row
    per comparison, `comparison` numbered from 1 within the seed by ascending makespan), table 7 and the selected X
    by key '<instance>_<seed>_<comparison>_<model>'."""
    rows, chosen = [], {}
    for inst in instances:
        for seed in seeds:
            S = {m: schedules[inst, seed, m] for m in MODELS}
            for k, w in enumerate(match_seed({m: s["F"] for m, s in S.items()}), start=1):
                row = dict(instance=inst, seed=seed, comparison=k, makespan=w["makespan"])
                for m in MODELS:
                    i, s = w[m], S[m]
                    row.update({f"{m}_risk": s["F"][i, 0], f"{m}_makespan": s["F"][i, 1],
                                f"{m}_imbalance": s["F"][i, 2], f"{m}_run": s["file"], f"{m}_row": int(s["rows"][i])})
                    chosen[f"{inst}_{seed}_{k}_{m}"] = s["X"][i]
                rows.append(row)
    comparisons = pd.DataFrame(rows, columns=["instance", "seed", "comparison", "makespan"]
                           + [f"{m}_{c}" for m in MODELS for c in ("risk", "makespan", "imbalance", "run", "row")])
    return comparisons, summarise(comparisons, instances, seeds), chosen


# ---------- Gantt charts ----------
def median_comparison(comparisons, instance):
    """Median rule: default comparison of the Gantt chart. Over ALL comparisons of `instance` (every seed), the risk
    differences to the proposed model, d = risk(variant) - risk(proposed), are computed for both variants; the comparison
    with the smallest sum of distances to the two medians is the most typical one (ties: lowest seed, then lowest
    comparison). Sums within TOL x max(1, |medians|) of the smallest count as tied (round-off must not decide).
    Returns (seed, comparison, d, median) with d and median = {variant: value}, or None when the instance has no
    comparison."""
    w = comparisons[comparisons.instance == instance]
    if not len(w):
        return None
    d = {v: (w[f"{v}_risk"] - w.proposed_risk).to_numpy(float) for v in VARIANTS}
    med = {v: float(np.median(d[v])) for v in VARIANTS}
    dist = sum(np.abs(d[v] - med[v]) for v in VARIANTS)
    tied = dist <= dist.min() + TOL * max(1.0, *(abs(m) for m in med.values()))
    best = np.lexsort((w.comparison.to_numpy(), w.seed.to_numpy(), ~tied))[0]
    return int(w.seed.iloc[best]), int(w.comparison.iloc[best]), {v: float(d[v][best]) for v in VARIANTS}, med


GREY = "#f1f1f1"     # tasks without coordination needs


def pair_risks(problem, x):
    """{(i, j): risk} of the pairs of tasks with a coordination need in schedule x; a pair that depends on each
    other in both directions has two needs, which are added. The values sum to Eq. (11)."""
    r = problem.dependency_risk(*problem.decode(np.asarray(x, float)[None]))[0]
    pairs = {}
    for k in np.flatnonzero(r):
        p = tuple(sorted((int(problem.inst.src[k]), int(problem.inst.tgt[k]))))
        pairs[p] = pairs.get(p, 0.0) + float(r[k])
    return pairs


def _covered(a, b):
    """Common area of the boxes (x0, x1, y0, y1) a and b."""
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[2], b[2]))


def place_links(links, numbers, xmax):
    """Position of each link and of its risk label, so that they hide as little as possible of the task numbers (boxes
    `numbers`) and of the links and labels already placed. links = (start and end of the overlap, the two rows, label).
    Returns (x of the link, row, row, label, left side of the label, y of the label)."""
    placed, lines, labels = [], [], []
    for lo, hi, y0, y1, text in links:
        width = (0.006 + 0.0075 * len(text)) * xmax
        best = None
        for share in np.linspace(0.08, 0.92, 29):                  # the link stays inside the overlap
            at = lo + (hi - lo) * share
            line = (at - 0.004 * xmax, at + 0.004 * xmax, y0 - 0.25, y1 + 0.25)
            on_line = sum(_covered(line, o) for o in numbers) + sum(_covered(line, o) for o in lines + labels)
            for y in np.arange(y0, y1 + 0.1, 0.25):
                for left in (at + 0.006 * xmax, at - 0.006 * xmax - width):
                    box = (left, left + width, y - 0.45, y + 0.45)
                    outside = max(0.0, -box[0]) + max(0.0, box[1] - xmax)
                    cost = (on_line + sum(_covered(box, o) for o in numbers + lines + labels) + outside,
                            abs(share - 0.5) + abs(y - (y0 + y1) / 2) / 10 + 0.1 * (left < at))
                    if best is None or (round(cost[0], 6), cost[1]) < best[0]:
                        best = (round(cost[0], 6), cost[1]), at, left, y, line, box
        _, at, left, y, line, box = best
        lines.append(line)
        labels.append(box)
        placed.append((at, y0, y1, text, left, y))
    return placed


def draw_gantt(ax, problem, x, title, cmap, norm, xmax=None):
    """One schedule: rows = developers grouped by team, one bar per task. Each pair of tasks with a coordination need
    is linked and labelled with its risk; a task is coloured by the highest risk among its links, grey without any."""
    A, S, D, E = (v[0] for v in problem.decode(np.asarray(x, float)[None]))
    teams, pairs = problem.inst.teams, pair_risks(problem, x)
    highest = {}
    for pair, r in pairs.items():
        for t in pair:
            highest[t] = max(highest.get(t, 0.0), r)
    order = sorted(range(problem.n_devs), key=lambda d: (teams[d], d))
    row = {d: y for y, d in enumerate(order)}
    xmax = float(E.max()) if xmax is None else xmax
    for t in range(problem.n_tasks):
        linked = t in highest
        ax.barh(row[A[t]], D[t], left=S[t], height=0.74, linewidth=0.5, zorder=2,
                color=cmap(norm(highest[t])) if linked else GREY, edgecolor="#444444" if linked else "#bbbbbb")
        colour = "#555555" if not linked else "white" if norm(highest[t]) > 0.6 else "black"
        ax.text(S[t] + 0.004 * xmax, row[A[t]], str(t), ha="left", va="center", fontsize=7 if linked else 6.5,
                zorder=5, color=colour)
    numbers = [(S[t], S[t] + (0.006 + 0.0095 * len(str(t))) * xmax, row[A[t]] - 0.4, row[A[t]] + 0.4)
               for t in range(problem.n_tasks)]
    for at, y0, y1, text, left, y in place_links(
            [(max(S[i], S[j]), min(E[i], E[j]), *sorted((row[A[i]], row[A[j]])), f"{r:.2f}")
             for (i, j), r in sorted(pairs.items(), key=lambda p: -p[1])], numbers, xmax):
        ax.plot([at, at], [y0, y1], color="black", linewidth=1.1, marker="o", markersize=2.8, zorder=4)
        ax.text(left, y, text, fontsize=7.5, weight="bold", ha="left", va="center", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.92))
    for y in range(1, len(order)):
        if teams[order[y]] != teams[order[y - 1]]:
            ax.axhline(y - 0.5, color="black", linewidth=0.7, linestyle="--", zorder=1)
    for team in sorted(set(teams)):
        ax.text(1.008, np.mean([row[d] for d in order if teams[d] == team]), f"Team {team}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8)
    ax.set_yticks(range(len(order)), [f"D{d}" for d in order], fontsize=7.5)
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_xlim(0, xmax * 1.006)
    ax.tick_params(axis="x", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, fontsize=9.5, weight="bold", loc="left")


def figure3(problem, X_by_model, path):
    """One Gantt chart per model (a, b, c), same time axis and colour scale, each titled with its risk, makespan and
    workload imbalance. Saved as <path>.png (dpi 300); returns the figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    F = {m: rescore(problem, X_by_model[m])[0] for m in MODELS}
    cmap = LinearSegmentedColormap.from_list("risk", ["#fbe3d0", "#f0a070", "#cf4a2c", "#7d1414"])
    norm = Normalize(0, max([1.0] + [r for m in MODELS for r in pair_risks(problem, X_by_model[m]).values()]))
    height = 1.0 + 3 * (0.125 * problem.n_devs + 0.3)
    with plt.rc_context({"font.family": ["Times New Roman", "DejaVu Serif"]}):
        fig, axes = plt.subplots(3, 1, figsize=(6.9, height), sharex=True)
        for ax, m in zip(axes, MODELS):
            r, ms, im = F[m]
            draw_gantt(ax, problem, X_by_model[m], f"{TITLES[m]}: risk = {r:.2f}, makespan = {ms:.2f}, "
                       f"workload imbalance = {im:.2f}", cmap, norm, xmax=max(f[1] for f in F.values()))
        axes[-1].set_xlabel("Time", fontsize=9)
        fig.tight_layout(rect=(0, 0.42 / height, 1, 1), h_pad=0.5)
        bar = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), orientation="horizontal",
                           cax=fig.add_axes([0.1, 0.36 / height, 0.3, 0.085 / height]))
        bar.set_label("Coordination risk", fontsize=8, labelpad=1)
        fig.legend(handles=[Line2D([], [], color="black", linewidth=1.1, marker="o", markersize=2.8),
                            Patch(facecolor=GREY, edgecolor="#bbbbbb", linewidth=0.5)],
                   labels=["Coordination risk between dependent tasks", "Task without coordination needs"],
                   loc="center left", bbox_to_anchor=(0.5, 0.27 / height), ncols=1, fontsize=8, frameon=False,
                   labelspacing=0.3, handlelength=1.6, handletextpad=0.5)
        bar.ax.tick_params(labelsize=7.5, length=2)
        fig.savefig(f"{path}.png", dpi=300)
    return fig
