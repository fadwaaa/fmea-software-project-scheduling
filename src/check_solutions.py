import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

import config

EPS = config.EPS
RTOL = 1e-9          # relative tolerance between recomputed and saved objectives
RULES = ("skill", "acyclic", "cyclic", "exclusivity", "bounds")
F_COLUMNS = {"risk": ("risk", "makespan", "imbalance"), "none": ("makespan", "imbalance"),
             "count": ("parallel", "makespan", "imbalance")}
FACTOR = {"A": config.ALPHA, "I": 1.0, "B": config.BETA}


class CheckInstance:
    """Tasks, developers and dependencies of one instance, read from an Excel file or from plain lists.

    edges: list of (source, target, is_cyclic, coupling_degree) in file order."""

    def __init__(self, sp, types, profiles, experience, teams, edges, name="custom"):
        self.sp = [float(v) for v in sp]
        self.types = [str(t) for t in types]
        self.profiles = [list(p) for p in profiles]
        self.experience = [str(e) for e in experience]
        self.teams = list(teams)
        self.edges = [(int(i), int(j), bool(c), float(w)) for i, j, c, w in edges]
        self.name = name
        self.n_tasks, self.n_devs = len(self.sp), len(self.profiles)
        self._severity_terms = None

    @classmethod
    def from_lists(cls, sp, types, profiles, experience, teams, edges, name="custom"):
        return cls(sp, types, profiles, experience, teams, edges, name)

    @classmethod
    def from_file(cls, path):
        """Read the sheets tasks, developers and dependencies (task_id and dev_id are row indices)."""
        sheets = pd.read_excel(path, sheet_name=None)
        t, d, e = sheets["tasks"], sheets["developers"], sheets["dependencies"]
        if list(t.task_id) != list(range(len(t))) or list(d.dev_id) != list(range(len(d))):
            raise ValueError(f"{path}: task_id and dev_id must equal their row index")
        profiles = [parse_profile(p) for p in d.profile]
        edges = list(zip(e.source_task_id, e.target_task_id, e.is_cyclic, e.coupling_degree))
        return cls(t.sp, t.type, profiles, d.experience, d.team_id, edges, Path(path).stem)

    def duration(self, task, dev):
        """Duration of a task on a developer: story points x T_REF x experience factor."""
        return self.sp[task] * config.T_REF * FACTOR[self.experience[dev]]

    def start_upper(self, task):
        """Upper bound of a start time: horizon of sequential execution by beginners minus the task's own length."""
        return sum(self.sp) * config.T_REF * config.BETA - self.sp[task] * config.T_REF * config.BETA

    def successors(self, task):
        """Graph successors of a task, in the order the dependencies are listed in the file."""
        return [j for i, j, _, _ in self.edges if i == task]

    def severity_terms(self, k):
        """(task, coupling) pairs whose durations make up the severity of dependency k = (ti -> tj) (Eq. 8):
        each task of A(tj) (tj and every task reachable from it) once, weighted by the highest coupling
        among the dependencies reaching it from ti or from another task of A(tj)."""
        if self._severity_terms is None:
            self._severity_terms = [self._reach(i, j) for i, j, _, _ in self.edges]
        return self._severity_terms[k]

    def _reach(self, i, j):
        affected, queue = [j], [j]
        while queue:
            for x in self.successors(queue.pop(0)):
                if x not in affected:
                    affected.append(x)
                    queue.append(x)
        sources = set(affected) | {i}
        return [(h, max(w for a, b, _, w in self.edges if b == h and a in sources)) for h in affected]


def parse_profile(value):
    """Skill names of a developer profile: the quoted names in text like "['API', 'UI/UX']"
    (some files write them as "[np.str_('DB')]", which the same rule reads)."""
    return re.findall(r"'([^']*)'", value) if isinstance(value, str) else [str(s) for s in value]


def decode(inst, x):
    """Developers (rounded genes), start and finish times of a schedule vector."""
    n = inst.n_tasks
    devs = [int(round(float(g))) for g in x[:n]]          # Python round(): half to even, like numpy.rint
    starts = [float(v) for v in x[n:2 * n]]
    finish = [starts[t] + inst.duration(t, devs[t]) if 0 <= devs[t] < inst.n_devs else starts[t]
              for t in range(n)]
    return devs, starts, finish


def overlap(s_i, f_i, s_j, f_j):
    """Overlap of two intervals (as in Eq. 6): min(f_i, f_j) - max(s_i, s_j); negative when apart."""
    return min(f_i, f_j) - max(s_i, s_j)


def is_sequential(f_i, s_j):
    """Eq. (4): the target starts once the source has finished."""
    return f_i <= s_j + EPS


def is_parallel(s_i, f_i, s_j, f_j, theta):
    """Eq. (6): the two tasks overlap by at least theta."""
    return overlap(s_i, f_i, s_j, f_j) >= theta - EPS


def check_schedule(inst, x, theta=config.THETA_OVERLAP):
    """Violations per rule and a feasible flag.

    skill: tasks whose type is not in their developer's profile (Eq. 17);
    acyclic / cyclic: indices of violated dependencies (Eqs. 4 and 6);
    exclusivity: task pairs (a, b), a < b, overlapping by more than EPS on one developer (Eq. 19);
    bounds: tasks with a developer gene outside [0, m-1] or a start outside [0, upper bound]."""
    devs, s, f = decode(inst, x)
    out = {"bounds": bound_violations(inst, devs, s)}
    out["skill"] = [t for t in range(inst.n_tasks)
                    if t not in out["bounds"] and inst.types[t] not in inst.profiles[devs[t]]]
    out["acyclic"], out["cyclic"] = [], []
    for k, (i, j, cyclic, _) in enumerate(inst.edges):
        parallel = is_parallel(s[i], f[i], s[j], f[j], theta)
        if cyclic and not parallel:
            out["cyclic"].append(k)
        if not cyclic and not (parallel or is_sequential(f[i], s[j])):
            out["acyclic"].append(k)
    out["exclusivity"] = [(a, b) for a in range(inst.n_tasks) for b in range(a + 1, inst.n_tasks)
                          if devs[a] == devs[b] and overlap(s[a], f[a], s[b], f[b]) > EPS]
    out["counts"] = {r: len(out[r]) for r in RULES}
    out["feasible"] = sum(out["counts"].values()) == 0
    return out


def bound_violations(inst, devs, starts):
    """Tasks whose developer is not in 0..m-1 or whose start is not in [0, upper bound] (with EPS)."""
    return [t for t in range(inst.n_tasks)
            if not 0 <= devs[t] <= inst.n_devs - 1 or not -EPS <= starts[t] <= inst.start_upper(t) + EPS]


def parallel_count(inst, x, theta=config.THETA_OVERLAP):
    """Number of dependencies scheduled in parallel (ablation objective 'count')."""
    _, s, f = decode(inst, x)
    return sum(is_parallel(s[i], f[i], s[j], f[j], theta) for i, j, _, _ in inst.edges)


def objectives(inst, x, theta=config.THETA_OVERLAP, omega=config.OMEGA, detection=config.DETECTION):
    """(coordination breakdown risk Eq. 11, makespan Eq. 12, workload imbalance Eq. 13-15)."""
    devs, s, f = decode(inst, x)
    return risk(inst, devs, s, f, theta, omega, detection), max(f), imbalance(inst, devs)


def risk(inst, devs, s, f, theta, omega, detection):
    """Eq. (11): sum over parallel dependencies of severity x occurrence x detection."""
    total = 0.0
    for k, (i, j, _, _) in enumerate(inst.edges):
        if not is_parallel(s[i], f[i], s[j], f[j], theta):
            continue
        severity = sum(w * inst.duration(u, devs[u]) for u, w in inst.severity_terms(k))        # Eq. (8)
        occurrence = omega if inst.teams[devs[i]] != inst.teams[devs[j]] else 1.0               # Eq. (9)
        covered = (inst.types[j] in inst.profiles[devs[i]]) + (inst.types[i] in inst.profiles[devs[j]])
        total += severity * occurrence * detection[2 - covered]                                 # Eq. (10)
    return total


def imbalance(inst, devs):
    """Eq. (13)-(15): population standard deviation of the total assigned duration over all m developers."""
    load = [0.0] * inst.n_devs
    for t, d in enumerate(devs):
        load[d] += inst.duration(t, d)
    mean = sum(load) / len(load)
    return math.sqrt(sum((v - mean) ** 2 for v in load) / len(load))


# ---------------------------------------------------------------- saved runs

def find_instance(stem, data=config.DATA):
    """The instance file with this stem under data/main, data/additional or data/exact."""
    for folder in ("main", "additional", "exact"):
        path = Path(data) / folder / f"{stem}.xlsx"
        if path.exists():
            return path
    raise FileNotFoundError(f"no instance file {stem}.xlsx under {data}")


def mismatch(a, b):
    """Relative difference |a - b| / max(|a|, |b|, 1) (absolute for values below 1, e.g. zero imbalance);
    infinite unless both values are finite (a nan or inf objective never matches)."""
    if not (math.isfinite(a) and math.isfinite(b)):
        return math.inf
    return abs(a - b) / max(abs(a), abs(b), 1.0)


def recompute(inst, x, kind, theta=config.THETA_OVERLAP):
    """Objective vector in the column order of the saved F for the run's objectives variant."""
    r, makespan, imb = objectives(inst, x, theta)
    first = {"risk": [r], "none": [], "count": [parallel_count(inst, x, theta)]}[kind]
    return first + [makespan, imb]


def check_run(path, data=config.DATA, cache=None):
    """Check every row of X of one run file; returns n_solutions, n_infeasible and max_mismatch."""
    cache = {} if cache is None else cache
    with np.load(path, allow_pickle=False) as rec:
        stem, kind, X, F = str(rec["instance"]), str(rec["objectives"]), rec["X"], rec["F"]
        theta = float(rec["theta"]) if "theta" in rec.files else config.THETA_OVERLAP   # stored only for theta runs
    if stem not in cache:
        cache[stem] = CheckInstance.from_file(find_instance(stem, data))
    inst = cache[stem]
    same_shape = len(X) == len(F) and F.ndim == 2 and F.shape[1] == len(F_COLUMNS[kind])
    n_bad, worst = 0, 0.0 if same_shape else math.inf     # X and F must describe the same solutions
    for x in X:                                   # every row of X is checked for feasibility
        n_bad += not check_schedule(inst, x, theta)["feasible"]
    for x, saved in zip(X, F) if same_shape else ():   # a shape difference is already a mismatch (inf)
        if any(not 0 <= round(float(g)) < inst.n_devs for g in x[:inst.n_tasks]):
            worst = math.inf                      # no objectives for a developer that does not exist
            continue
        worst = max([worst] + [mismatch(a, b) for a, b in zip(recompute(inst, x, kind, theta), saved)])
    return {"run": Path(path).stem, "instance": stem, "objectives": kind,
            "n_solutions": len(X), "n_infeasible": n_bad, "max_mismatch": worst}


def check_experiment(folder, data=config.DATA, rtol=RTOL):
    """Check all runs/*.npz of an experiment folder, write checks.csv; returns (table, all_ok).
    A missing folder gives an empty table (all_ok False)."""
    folder = Path(folder)
    files = sorted(p for p in (folder / "runs").glob("*.npz") if not p.name.endswith(".tmp.npz"))
    cache = {}
    table = pd.DataFrame([check_run(p, data, cache) for p in files],
                         columns=["run", "instance", "objectives", "n_solutions", "n_infeasible", "max_mismatch"])
    if len(table):
        table.to_csv(folder / "checks.csv", index=False)
    elif folder.exists():              # no run files: remove a stale table (and never create the folder)
        (folder / "checks.csv").unlink(missing_ok=True)
    ok = bool(len(table)) and (table.n_infeasible == 0).all() and (table.max_mismatch <= rtol).all()
    return table, bool(ok)
