import re
from dataclasses import dataclass, field
import networkx as nx
import numpy as np
import pandas as pd
import config


def parse_profile(value):
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return re.findall(r"'([^']*)'", str(value))


@dataclass
class Instance:
    sp: np.ndarray            # story points per task
    types: list               # task type per task
    profiles: list            # list of skills per developer
    experience: list          # 'A' / 'I' / 'B' per developer
    teams: np.ndarray         # team per developer
    src: np.ndarray           # dependency source task
    tgt: np.ndarray           # dependency target task
    coupling: np.ndarray      # coupling degree of the dependency (of its target task)
    is_cyclic: np.ndarray = field(default=None)
    name: str = ""

    def __post_init__(self):
        self.n_tasks, self.n_devs = len(self.sp), len(self.profiles)
        self.graph = nx.DiGraph()
        self.graph.add_nodes_from(range(self.n_tasks))
        self.graph.add_edges_from(zip(self.src, self.tgt))
        # (t_i -> t_j) is cyclic iff a directed path leads from t_j back to t_i
        comp = {t: k for k, c in enumerate(nx.strongly_connected_components(self.graph)) for t in c}
        rule = np.array([comp[a] == comp[b] for a, b in zip(self.src, self.tgt)], bool)
        if self.is_cyclic is not None and not np.array_equal(np.asarray(self.is_cyclic, bool), rule):
            raise ValueError(f"{self.name}: is_cyclic flags disagree with the cyclic-dependency rule")
        self.is_cyclic = rule
        factor = {"A": config.ALPHA, "I": 1.0, "B": config.BETA}
        self.dev_factor = np.array([factor[e] for e in self.experience])
        self.duration = np.outer(self.sp, self.dev_factor) * config.T_REF     # duration[t, d]
        self.skill = np.array([[t in p for p in self.profiles] for t in self.types])  # skill[t, d]
        if not self.skill.any(1).all():
            raise ValueError(f"{self.name}: a task has no skill-compatible developer")

    @classmethod
    def from_lists(cls, sp, types, profiles, experience, teams, edges, name="custom"):
        e = np.array(edges, float).reshape(-1, 3)
        return cls(np.asarray(sp, float), list(types), [list(p) for p in profiles], list(experience),
                   np.asarray(teams), e[:, 0].astype(int), e[:, 1].astype(int), e[:, 2], None, name)


def load_instance(path):
    sheets = pd.read_excel(path, sheet_name=None)
    t, d, e = sheets["tasks"], sheets["developers"], sheets["dependencies"]
    if list(t.task_id) != list(range(len(t))) or list(d.dev_id) != list(range(len(d))):
        raise ValueError(f"{path}: task_id and dev_id must equal their row index")
    if e.duplicated(["source_task_id", "target_task_id"]).any():
        raise ValueError(f"{path}: duplicated dependency")
    return Instance(t.sp.to_numpy(float), list(t["type"]), [parse_profile(p) for p in d.profile],
                    list(d.experience), d.team_id.to_numpy(), e.source_task_id.to_numpy(int),
                    e.target_task_id.to_numpy(int), e.coupling_degree.to_numpy(float),
                    e.is_cyclic.to_numpy(bool), str(path.stem if hasattr(path, "stem") else path))
