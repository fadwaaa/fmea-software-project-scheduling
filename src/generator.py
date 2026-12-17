import os
import shutil
import tempfile
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
import config
from src.instance import Instance, parse_profile

TASK_TYPES = ["UI/UX", "Backend", "DB", "API", "Integration"]
STORY_POINT_DISTRIBUTION = {"small": {"values": [1, 2, 3], "probability": 0.50},
                            "medium": {"values": [5, 8], "probability": 0.40},
                            "large": {"values": [13], "probability": 0.10}}
EXPERIENCE_DISTRIBUTION = {"A": 0.25, "I": 0.50, "B": 0.25}
SKILL_COUNT_DISTRIBUTION = {1: 0.60, 2: 0.30, 3: 0.10}

# (total, cyclic) dependencies per scenario
TABLE1 = {"Small-Low": (37, 2), "Small-High": (55, 7), "Medium-Low": (74, 4), "Medium-High": (107, 10),
          "Large-Low": (145, 9), "Large-High": (220, 24)}
SCENARIO_PARAMETERS = {
    "Small-Low": {"tasks": 50, "developers": 10, "teams": 3, "coupling_avg": 0.3},
    "Small-High": {"tasks": 50, "developers": 10, "teams": 3, "coupling_avg": 0.8},
    "Medium-Low": {"tasks": 100, "developers": 20, "teams": 4, "coupling_avg": 0.3},
    "Medium-High": {"tasks": 100, "developers": 20, "teams": 4, "coupling_avg": 0.6},
    "Large-Low": {"tasks": 200, "developers": 30, "teams": 6, "coupling_avg": 0.3},
    "Large-High": {"tasks": 200, "developers": 30, "teams": 6, "coupling_avg": 0.8}}
for _k, (_total, _cyclic) in TABLE1.items():
    SCENARIO_PARAMETERS[_k].update(dependencies=_total, cyclic_deps=_cyclic)

SCALES = ("small", "medium", "large")
MAIN_SEED, ADDITIONAL_SEED = 42, 1   # first seed tried per scale
N_MAIN, N_ADDITIONAL, MAX_TRIES = 1, 4, 200   # pairs kept per scale; seeds tried after the first


def scenario_name(scale, level):
    return f"{scale.capitalize()}-{level.capitalize()}"


def skill_count_list(n):
    """Exact skill counts of n developers (60/30/10 of SKILL_COUNT_DISTRIBUTION, rounding to tri-skill)."""
    n_1, n_2 = int(n * SKILL_COUNT_DISTRIBUTION[1]), int(n * SKILL_COUNT_DISTRIBUTION[2])
    return [1] * n_1 + [2] * n_2 + [3] * (n - n_1 - n_2)


def generate_teams_df(name):
    return pd.DataFrame({"team_id": range(SCENARIO_PARAMETERS[name]["teams"]),
                         "name": [f"team_{i}" for i in range(SCENARIO_PARAMETERS[name]["teams"])]})


def generate_developers_df(name):
    """Balanced teams; exact 25/50/25 experience and 60/30/10 skill-count distributions."""
    n, n_teams = SCENARIO_PARAMETERS[name]["developers"], SCENARIO_PARAMETERS[name]["teams"]
    team_assignments = []
    for team in range(n_teams):
        team_assignments.extend([team] * (n // n_teams + (1 if team < n % n_teams else 0)))
    np.random.shuffle(team_assignments)
    n_a, n_i = int(n * EXPERIENCE_DISTRIBUTION["A"]), int(n * EXPERIENCE_DISTRIBUTION["I"])
    experience = ["A"] * n_a + ["I"] * n_i + ["B"] * (n - n_a - n_i)
    np.random.shuffle(experience)
    skill_counts = skill_count_list(n)
    np.random.shuffle(skill_counts)
    rows = []
    for i in range(n):
        profile = [str(s) for s in np.random.choice(TASK_TYPES, size=skill_counts[i], replace=False)]
        rows.append({"dev_id": i, "name": f"dev_{i}", "team_id": team_assignments[i],
                     "profile": profile, "experience": experience[i]})
    return pd.DataFrame(rows)


def generate_tasks_df(name):
    """Exact 50/40/10 story-point classes and equally many tasks of each type."""
    n = SCENARIO_PARAMETERS[name]["tasks"]
    d = STORY_POINT_DISTRIBUTION
    n_small, n_medium = int(n * d["small"]["probability"]), int(n * d["medium"]["probability"])
    sp = []
    for cls, count in (("small", n_small), ("medium", n_medium), ("large", n - n_small - n_medium)):
        for _ in range(count):
            sp.append(np.random.choice(d[cls]["values"]))
    np.random.shuffle(sp)
    types = []
    for i, t in enumerate(TASK_TYPES):
        types.extend([t] * (n // len(TASK_TYPES) + (1 if i < n % len(TASK_TYPES) else 0)))
    np.random.shuffle(types)
    return pd.DataFrame({"task_id": range(n), "name": [f"task_{i}" for i in range(n)],
                         "sp": [int(s) for s in sp], "type": types})


def generate_dependencies_df(name, tasks_df):
    """TABLE1 counts: disjoint 2- and 3-task cycles, then acyclic dependencies that close no loop,
    then coupling degrees (90% in one range, 10% in the other)."""
    p = SCENARIO_PARAMETERS[name]
    total_deps, cyclic_deps, coupling_avg = p["dependencies"], p["cyclic_deps"], p["coupling_avg"]
    task_ids = tasks_df["task_id"].tolist()
    acyclic_deps = total_deps - cyclic_deps
    rows, cycle_counter = [], 0

    # cycle sizes: about 70% of the cyclic dependencies in 2-task cycles, the rest in 3-task cycles
    target_2 = int(cyclic_deps * 0.7)
    target_2 -= target_2 % 2
    n_2, remaining = target_2 // 2, cyclic_deps - target_2
    n_3 = remaining // 3
    final_remaining = remaining - n_3 * 3
    if final_remaining >= 2:
        n_2 += final_remaining // 2
        final_remaining %= 2
    if final_remaining == 1 and n_3 >= 1:
        n_3 -= 1
        n_2 += 2

    used_in_cycles = set()
    for size, count in ((2, n_2), (3, n_3)):
        for _ in range(count):
            available = [t for t in task_ids if t not in used_in_cycles]
            if len(available) < size:
                raise ValueError(f"{name}: too few free tasks for {count} cycles of {size} tasks")
            members = np.random.choice(available, size=size, replace=False)
            used_in_cycles.update(members)
            for k in range(size):
                rows.append({"source_task_id": members[k], "target_task_id": members[(k + 1) % size],
                             "is_cyclic": True, "cycle_id": cycle_counter, "cycle_size": size})
            cycle_counter += 1

    existing = {(r["source_task_id"], r["target_task_id"]) for r in rows}
    available = [t for t in task_ids if t not in used_in_cycles]
    pairs = [(s, t) for s in available for t in available if s != t and (s, t) not in existing]
    np.random.shuffle(pairs)
    # an acyclic dependency is kept only if no path leads back from its target to its source
    H = nx.DiGraph(list(existing))
    H.add_nodes_from(task_ids)
    k = 0
    for source, target in pairs:
        if k == acyclic_deps:
            break
        if nx.has_path(H, target, source):
            continue
        H.add_edge(source, target)
        rows.append({"source_task_id": source, "target_task_id": target, "is_cyclic": False,
                     "cycle_id": np.nan, "cycle_size": np.nan})
        k += 1
    if k < acyclic_deps:
        raise ValueError(f"{name}: only {k} of {acyclic_deps} acyclic dependencies could be placed")

    n = len(rows)
    n_low = int(n * 0.9) if coupling_avg == 0.3 else int(n * 0.1)
    low = np.random.uniform(0.1, 0.5, n_low)
    high = np.random.uniform(0.5, 0.9, n - n_low)
    coupling = np.concatenate([low, high])
    np.random.shuffle(coupling)
    for i, r in enumerate(rows):
        r["coupling_degree"] = coupling[i]
    df = pd.DataFrame(rows)
    df[["source_task_id", "target_task_id"]] = df[["source_task_id", "target_task_id"]].astype(int)
    df[["cycle_id", "cycle_size"]] = df[["cycle_id", "cycle_size"]].astype(float)
    return df


def generate_scenario(name, seed):
    """One instance: seed, then teams, developers, tasks and dependencies in this order. The global
    random state is restored afterwards, so callers are not affected."""
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        teams = generate_teams_df(name)
        developers = generate_developers_df(name)
        tasks = generate_tasks_df(name)
        return {"teams": teams, "developers": developers, "tasks": tasks,
                "dependencies": generate_dependencies_df(name, tasks)}
    finally:
        np.random.set_state(state)


def generate_pair(scale, seed):
    """Low and High instance of a scale; reseeded before each, so both share teams, developers and tasks."""
    return tuple(generate_scenario(scenario_name(scale, level), seed) for level in ("low", "high"))


def to_instance(sheets, name=""):
    t, d, e = sheets["tasks"], sheets["developers"], sheets["dependencies"]
    return Instance(t.sp.to_numpy(float), list(t["type"]), [parse_profile(p) for p in d.profile],
                    list(d.experience), d.team_id.to_numpy(), e.source_task_id.to_numpy(int),
                    e.target_task_id.to_numpy(int), e.coupling_degree.to_numpy(float),
                    e.is_cyclic.to_numpy(bool), name)


def check_instance(inst):
    """Reasons why an instance is unusable (empty list if it passes): (a) every task type is in the
    profile of at least two developers; (b) every cycle can be executed: its tasks get
    distinct skill-compatible developers with duration >= THETA_OVERLAP."""
    reasons = []
    for t in dict.fromkeys(inst.types):
        holders = sum(t in p for p in inst.profiles)
        if holders < 2:
            reasons.append(f"task type {t} is held by {holders} developer(s)")
    ok = inst.skill & (inst.duration >= config.THETA_OVERLAP)
    for comp in nx.strongly_connected_components(inst.graph):
        if len(comp) < 2:
            continue
        tasks = sorted(int(t) for t in comp)
        B = nx.Graph()
        B.add_nodes_from(("t", t) for t in tasks)
        B.add_edges_from((("t", t), ("d", d)) for t in tasks for d in np.flatnonzero(ok[t]))
        matching = nx.bipartite.maximum_matching(B, top_nodes=[("t", t) for t in tasks])
        if len(matching) // 2 < len(tasks):
            reasons.append(f"cycle {tasks} cannot get distinct skill-compatible developers "
                           f"with duration >= {config.THETA_OVERLAP}")
    return reasons


def check_sheets(sheets, name):
    try:
        return check_instance(to_instance(sheets, name))
    except ValueError as e:                 # e.g. a task without any skill-compatible developer
        return [str(e)]


def write_instance(sheets, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = dict(sheets)
    out["developers"] = sheets["developers"].assign(profile=[str(list(p)) for p in sheets["developers"].profile])
    with pd.ExcelWriter(path) as w:
        for k in ("teams", "developers", "tasks", "dependencies"):
            out[k].to_excel(w, sheet_name=k, index=False)


def select_pairs(first_seed, n_pairs, folder):
    """For each scale, the first n_pairs seeds from first_seed upward whose Low and High instances both
    pass the checks. Returns {file stem: sheets} and the selection log."""
    out, log = {}, []
    for scale in SCALES:
        accepted = 0
        for seed in range(first_seed, first_seed + MAX_TRIES + 1):
            low, high = generate_pair(scale, seed)
            reasons = [f"{lv}: {r}" for lv, s in (("low", low), ("high", high))
                       for r in check_sheets(s, f"{scale}_{lv}_seed{seed}")]
            log.append({"scale": scale, "seed": seed, "accepted": not reasons, "reason": "; ".join(reasons)})
            if not reasons:
                accepted += 1
                suffix = "" if n_pairs == 1 else f"_{accepted + 1}"
                out[f"{scale}_low{suffix}"], out[f"{scale}_high{suffix}"] = low, high
                if accepted == n_pairs:
                    break
        else:
            raise RuntimeError(f"{folder} {scale}: only {accepted} of {n_pairs} seeds from {first_seed} "
                               f"to {first_seed + MAX_TRIES} pass the checks")
    return out, pd.DataFrame(log)


def paper_set():
    """All instances of data/main and data/additional: {folder: ({file stem: sheets}, selection log)} for main (one pair per
    scale, from seed 42) and additional (four pairs per scale, from seed 1)."""
    return {"main": select_pairs(MAIN_SEED, N_MAIN, "main"),
            "additional": select_pairs(ADDITIONAL_SEED, N_ADDITIONAL, "additional")}


def write_paper_set(data):
    """Build and check the whole set, write it into a temporary sibling folder, then swap data/main and
    data/additional into place; data/exact is not touched. Nothing changes if building or writing fails;
    if a move fails, the moves already made are undone (the previous folders come back)."""
    sets = paper_set()
    data = Path(data)
    data.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{data.name}_new_", dir=data.parent))
    try:
        for sub, (instances, log) in sets.items():
            for name, sheets in instances.items():
                write_instance(sheets, tmp / sub / f"{name}.xlsx")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    moves = [(data / sub, tmp / f"old_{sub}") for sub in sets if (data / sub).exists()]
    moves += [(tmp / sub, data / sub) for sub in sets]
    done = []
    try:
        for src, dst in moves:          # previous folders out first, then the new ones in
            os.replace(src, dst)
            done.append((src, dst))
    except Exception as e:
        try:
            for src, dst in reversed(done):
                os.replace(dst, src)
        except Exception as r:
            raise RuntimeError(f"could not place the new instances in {data} ({e}) and could not restore "
                               f"the previous folders ({r}); they are kept in {tmp}") from e
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError(f"could not place the new instances in {data} ({e}); "
                           f"the previous folders were restored") from e
    shutil.rmtree(tmp, ignore_errors=True)
    return {sub: log for sub, (_, log) in sets.items()}


def compare_files(new, old):
    """None if both files hold the same four sheets (floats up to np.isclose), else the first difference.
    Profiles are compared as parsed lists: stored text "[np.str_('DB')]" and "['DB']" count as equal."""
    a, b = pd.read_excel(new, sheet_name=None), pd.read_excel(old, sheet_name=None)
    for s in ("teams", "developers", "tasks", "dependencies"):
        if s not in a or s not in b:
            return f"sheet {s} missing"
        x, y = a[s], b[s]
        if list(x.columns) != list(y.columns) or len(x) != len(y):
            return f"sheet {s}: different columns or rows"
        for c in x.columns:
            u, v = x[c], y[c]
            if c == "profile":
                u, v = u.map(parse_profile), v.map(parse_profile)
            if pd.api.types.is_float_dtype(u) or pd.api.types.is_float_dtype(v):
                if not np.isclose(u.to_numpy(float), v.to_numpy(float), equal_nan=True).all():
                    return f"sheet {s}, column {c}"
            elif not (u.astype(str).to_numpy() == v.astype(str).to_numpy()).all():
                return f"sheet {s}, column {c}"
    return None
