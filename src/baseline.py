import heapq
import itertools
import networkx as nx
import numpy as np
from config import EPS


class SerialScheduleGenerator:
    def __init__(self, problem):
        inst = problem.inst
        self.n, self.m = inst.n_tasks, inst.n_devs
        self.dur = inst.duration
        self.cond = nx.condensation(inst.graph)
        self.groups = {b: sorted(self.cond.nodes[b]["members"]) for b in self.cond}
        self.ext_pred = {b: [q for t in g for q in inst.graph.predecessors(t) if q not in g]
                         for b, g in self.groups.items()}
        skilled = [np.flatnonzero(row) for row in inst.skill]
        self.options, self.opt_dur = {}, {}   # developer choices of each group and their durations, computed once
        for b, g in self.groups.items():
            opts = [ds for ds in itertools.product(*[skilled[t] for t in g])
                    if len(g) == 1 or (len(set(ds)) == len(ds)
                                       and min(self.dur[t, d] for t, d in zip(g, ds)) >= problem.theta - EPS)]
            self.options[b] = np.array(opts, int)
            self.opt_dur[b] = np.stack([self.dur[t, self.options[b][:, k]] for k, t in enumerate(g)], axis=1)
        self.order = list(self.cond)                       # order in which the random priorities are drawn
        self.succ = {b: list(self.cond.successors(b)) for b in self.cond}
        self.indeg = {b: self.cond.in_degree(b) for b in self.cond}

    def one(self, rng):
        A, S, F = np.zeros(self.n, int), np.zeros(self.n), np.zeros(self.n)
        free, load = np.zeros(self.m), np.zeros(self.m)
        w, explore = rng.random(), 0.5 * rng.random()
        key = {b: rng.random() for b in self.order}
        deg = dict(self.indeg)
        heap = [(key[b], b) for b in self.order if deg[b] == 0]
        heapq.heapify(heap)
        while heap:                                        # random order respecting the dependencies
            _, b = heapq.heappop(heap)
            g, opts, dur = self.groups[b], self.options[b], self.opt_dur[b]
            ready = max((F[q] for q in self.ext_pred[b]), default=0.0)
            start = np.maximum(ready, free[opts].max(1))
            if rng.random() < explore:
                pick = int(rng.integers(len(opts)))
            else:
                score = (1 - w) * (start[:, None] + dur).max(1) + w * (load[opts] + dur).max(1)
                pick = int(np.argmin(score))
            for k, t in enumerate(g):
                d = opts[pick, k]
                A[t], S[t], F[t] = d, start[pick], start[pick] + dur[pick, k]
                free[d] = F[t]
                load[d] += dur[pick, k]
            for c in self.succ[b]:
                deg[c] -= 1
                if deg[c] == 0:
                    heapq.heappush(heap, (key[c], c))
        return np.r_[A, S].astype(float)

    def sample(self, n_samples, rng):
        return np.array([self.one(rng) for _ in range(n_samples)])
