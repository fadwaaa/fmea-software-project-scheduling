import networkx as nx
import numpy as np
from pymoo.core.problem import Problem
import config
from src.scheduling_rules import overlap, is_parallel, acyclic_violation, cyclic_violation

BLOCK = 50   # solutions evaluated together (limits memory for the exclusivity check)


class SchedulingProblem(Problem):
    def __init__(self, inst, objectives="risk", theta=config.THETA_OVERLAP, omega=config.OMEGA,
                 detection=config.DETECTION, calendar=None):
        self.inst, self.objectives, self.theta, self.omega = inst, objectives, theta, omega
        self.detection = np.asarray(detection, float)
        self.n_tasks, self.n_devs = inst.n_tasks, inst.n_devs
        self.calendar = calendar or [[] for _ in range(inst.n_devs)]   # unavailable (start, end) per developer
        self.cycle_groups = [sorted(c) for c in nx.strongly_connected_components(inst.graph) if len(c) > 1]
        self.acyc, self.cyc = np.flatnonzero(~inst.is_cyclic), np.flatnonzero(inst.is_cyclic)
        self.affected = self._affected_weights()
        n_dep = len(inst.src)
        self.exclusivity = slice(n_dep, n_dep + self.n_tasks)       # columns of G for Eq. (19)
        horizon = inst.sp.sum() * config.T_REF * config.BETA            # sequential execution by beginners
        xu = np.r_[np.full(self.n_tasks, self.n_devs - 1.0), np.maximum(0, horizon - inst.sp * config.T_REF * config.BETA)]
        n_obj = 2 if objectives == "none" else 3
        super().__init__(n_var=2 * self.n_tasks, n_obj=n_obj, n_ieq_constr=len(inst.src) + 2 * self.n_tasks,
                         xl=np.zeros(2 * self.n_tasks), xu=xu)

    def _affected_weights(self):
        """affected[k, h] = coupling weight of task h in the severity of dependency k = (ti -> tj) (Eq. 8), 0 unless
        h is in A(tj) = {tj} + descendants of tj: the highest coupling degree among the dependencies reaching h
        from ti or from another task in A(tj). Each affected task is counted once."""
        inst = self.inst
        coupling = {(a, b): c for a, b, c in zip(inst.src, inst.tgt, inst.coupling)}
        W = np.zeros((len(inst.src), self.n_tasks))
        for k, (a, b) in enumerate(zip(inst.src, inst.tgt)):
            reach = {b} | nx.descendants(inst.graph, b)
            for h in reach:
                W[k, h] = max(coupling[p, h] for p in inst.graph.predecessors(h) if p == a or p in reach)
        return W

    def decode(self, X):
        """Developer genes are rounded to the nearest developer index."""
        A = np.clip(np.rint(X[:, :self.n_tasks]), 0, self.n_devs - 1).astype(int)
        S = X[:, self.n_tasks:]
        D = self.inst.duration[np.arange(self.n_tasks), A]
        return A, S, D, S + D

    def parallel(self, S, F):
        i, j = self.inst.src, self.inst.tgt
        return is_parallel(overlap(S[:, i], F[:, i], S[:, j], F[:, j]), self.theta)

    def risk(self, A, S, D, F, omega=None, detection=None):
        """Eq. (11): sum of the risks of the coordination needs."""
        return self.dependency_risk(A, S, D, F, omega, detection).sum(1)

    def dependency_risk(self, A, S, D, F, omega=None, detection=None):
        """Risk of each dependency: severity x occurrence x detection (Eq. 7) if its tasks run in parallel, else 0."""
        inst, i, j = self.inst, self.inst.src, self.inst.tgt
        omega = self.omega if omega is None else omega
        detection = self.detection if detection is None else np.asarray(detection, float)
        severity = D @ self.affected.T
        occurrence = np.where(inst.teams[A[:, i]] != inst.teams[A[:, j]], omega, 1.0)
        covered = inst.skill[j, A[:, i]].astype(int) + inst.skill[i, A[:, j]].astype(int)   # 2, 1 or 0 skills covered
        return severity * occurrence * detection[2 - covered] * self.parallel(S, F)

    def objective_values(self, A, S, D, F):
        makespan = F.max(1)
        load = np.zeros((len(A), self.n_devs))
        np.add.at(load, (np.arange(len(A))[:, None], A), D)
        imbalance = load.std(1)                      # population standard deviation, Eq. (15)
        if self.objectives == "none":
            return np.c_[makespan, imbalance]
        first = self.parallel(S, F).sum(1) if self.objectives == "count" else self.risk(A, S, D, F)
        return np.c_[first, makespan, imbalance]

    def constraint_values(self, A, S, D, F):
        i, j = self.inst.src, self.inst.tgt
        dep = np.empty((len(A), len(i)))
        a, c = self.acyc, self.cyc
        dep[:, a] = acyclic_violation(S[:, i[a]], F[:, i[a]], S[:, j[a]], F[:, j[a]], self.theta)
        dep[:, c] = cyclic_violation(S[:, i[c]], F[:, i[c]], S[:, j[c]], F[:, j[c]], self.theta)
        # Eq. (19): overlap with the other tasks of the same developer (compared by task, so identical intervals count)
        o = np.maximum(0.0, overlap(S[:, :, None], F[:, :, None], S[:, None, :], F[:, None, :]))
        o *= A[:, :, None] == A[:, None, :]
        o[:, np.arange(self.n_tasks), np.arange(self.n_tasks)] = 0.0
        excl = o.sum(2)
        excl[excl <= config.EPS] = 0.0
        # Eq. (18): overlap with the unavailable periods of the assigned developer
        cal = np.zeros_like(excl)
        for d, periods in enumerate(self.calendar):
            for u0, u1 in periods:
                cal += np.where(A == d, np.maximum(0.0, overlap(S, F, u0, u1)), 0.0)
        return np.c_[dep, excl, cal]

    def _evaluate(self, X, out, *args, **kwargs):
        F, G = [], []
        for b in range(0, len(X), BLOCK):
            parts = self.decode(X[b:b + BLOCK])
            F.append(self.objective_values(*parts))
            G.append(self.constraint_values(*parts))
        out["F"], out["G"] = np.vstack(F), np.vstack(G)
