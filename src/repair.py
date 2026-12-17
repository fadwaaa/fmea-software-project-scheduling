import heapq
import itertools
import networkx as nx
import numpy as np
from pymoo.core.repair import Repair
from config import EPS


class InfeasibleInstanceError(ValueError):
    """Raised when a group of cyclic tasks cannot receive developers allowing the required overlap."""


class ScheduleRepair(Repair):
    ALIGN_ITERATIONS = 20      # attempts to align a cyclic group before using a common start

    def __init__(self, problem):
        super().__init__()
        inst, theta = problem.inst, problem.theta
        self.n, self.m, self.theta, self.xu = inst.n_tasks, inst.n_devs, theta, problem.xu[inst.n_tasks:]
        cond = nx.condensation(inst.graph)
        self.groups = [sorted(cond.nodes[b]["members"]) for b in cond]
        self.group_succ = [list(cond.successors(b)) for b in cond]
        self.group_indeg = [cond.in_degree(b) for b in cond]
        self.pred = [list(inst.graph.predecessors(t)) for t in range(self.n)]
        self.dur = inst.duration.tolist()
        self.skilled = [[int(d) for d in np.flatnonzero(row)] for row in inst.skill]
        # qualifying developer assignments of each cyclic group: distinct, skilled, duration >= theta
        self.options = {}
        for b, tasks in enumerate(self.groups):
            if len(tasks) < 2:
                continue
            opts = [ds for ds in itertools.product(*[self.skilled[t] for t in tasks])
                    if len(set(ds)) == len(ds) and min(self.dur[t][d] for t, d in zip(tasks, ds)) >= theta - EPS]
            if not opts:
                raise InfeasibleInstanceError(
                    f"{inst.name}: cyclic tasks {tasks} cannot receive distinct skill-compatible developers "
                    f"with durations of at least theta = {theta}, so no feasible schedule exists")
            self.options[b] = opts
        self.option_sets = {b: frozenset(o) for b, o in self.options.items()}   # fast membership test only

    def _do(self, problem, X, random_state=None, **kwargs):
        if random_state is None:   # a global generator would make runs irreproducible
            raise ValueError("ScheduleRepair needs pymoo's random_state")
        return np.array([self.repair_one(x, random_state) for x in X])

    def repair_one(self, x, rng):
        n, th = self.n, self.theta
        A = [int(a) for a in np.clip(np.rint(x[:n]), 0, self.m - 1)]
        P0 = [float(v) for v in x[n:]]
        for t in range(n):
            if A[t] not in self.skilled[t]:
                A[t] = self.skilled[t][int(rng.integers(len(self.skilled[t])))]   # same draws as rng.choice, faster
        for b, opts in self.options.items():
            tasks = self.groups[b]
            cur = tuple(A[t] for t in tasks)
            if cur not in self.option_sets[b]:
                shared = [sum(u == v for u, v in zip(o, cur)) for o in opts]
                most = max(shared)
                best = [o for o, k in zip(opts, shared) if k == most]
                for t, d in zip(tasks, best[int(rng.integers(len(best)))]):
                    A[t] = d
        D = [self.dur[t][A[t]] for t in range(n)]
        Q = [P0[t] + D[t] for t in range(n)]          # proposed finish times
        S, F, free = [0.0] * n, [0.0] * n, [0.0] * self.m

        def earliest(t, st, preds):
            """Earliest start >= st satisfying every dependency on an already placed predecessor."""
            du, seq, par = D[t], [], []
            for q in preds:
                (par if min(Q[q], Q[t]) - max(P0[q], P0[t]) >= th - EPS else seq).append(q)
            for q in seq:
                st = max(st, F[q])
            changed = True
            while changed:
                changed = False
                for q in par:
                    if st >= F[q] or min(F[q], st + du) - max(S[q], st) >= th - EPS:
                        continue
                    e = S[q] + th - du
                    st = e if st < e and D[q] >= th - EPS and du >= th - EPS else F[q]
                    changed = True
            return st

        deg = list(self.group_indeg)
        key = [min(P0[t] for t in tasks) for tasks in self.groups]
        heap = [(key[b], b) for b in range(len(self.groups)) if deg[b] == 0]
        heapq.heapify(heap)
        while heap:
            _, b = heapq.heappop(heap)
            tasks = self.groups[b]
            if len(tasks) == 1:
                t = tasks[0]
                S[t] = earliest(t, free[A[t]], self.pred[t])
                F[t] = S[t] + D[t]
                free[A[t]] = F[t]
            else:
                ext = {t: [q for q in self.pred[t] if q not in tasks] for t in tasks}
                e = {t: earliest(t, free[A[t]], ext[t]) for t in tasks}
                for _ in range(self.ALIGN_ITERATIONS):   # align the cyclic tasks so that they overlap by theta
                    top = max(e.values())
                    f = {t: earliest(t, max(e[t], top + th - D[t]), ext[t]) for t in tasks}
                    if f == e:
                        break
                    e = f
                if not all(min(e[a] + D[a], e[c] + D[c]) - max(e[a], e[c]) >= th - EPS
                           for a in tasks for c in tasks if a < c):
                    st = max([free[A[t]] for t in tasks] + [F[q] for t in tasks for q in ext[t]])
                    e = {t: st for t in tasks}     # common start: overlap = shortest duration >= theta
                for t in tasks:
                    S[t], F[t] = e[t], e[t] + D[t]
                    free[A[t]] = F[t]
            for c in self.group_succ[b]:
                deg[c] -= 1
                if deg[c] == 0:
                    heapq.heappush(heap, (key[c], c))
        # starts never exceed xu mathematically (chains of earlier finish times); clip floating-point round-off only
        return np.r_[A, np.minimum(S, self.xu)].astype(float)
