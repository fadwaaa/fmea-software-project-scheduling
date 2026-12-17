import numpy as np
import pandas as pd
import pytest
from config import DATA
from src.generator import TABLE1, check_instance, check_sheets, generate_pair, generate_scenario, write_paper_set
from src.instance import Instance, load_instance

SHEETS = ("teams", "developers", "tasks", "dependencies")


@pytest.fixture(scope="module")
def paper(tmp_path_factory):
    root = tmp_path_factory.mktemp("paper")
    logs = write_paper_set(root)
    return root, logs


def all_files(root):
    return sorted((root / "main").glob("*.xlsx")) + sorted((root / "additional").glob("*.xlsx"))


def test_thirty_files_load_with_table1_counts_and_pass_checks(paper):
    root, logs = paper
    files = all_files(root)
    assert len(files) == 30 and not list(root.rglob("*.csv"))
    assert not (root / "exact").exists()
    for f in files:
        inst = load_instance(f)                     # validates is_cyclic flags
        scale, level = f.stem.split("_")[:2]
        total, cyclic = TABLE1[f"{scale.capitalize()}-{level.capitalize()}"]
        assert (len(inst.src), int(inst.is_cyclic.sum())) == (total, cyclic), f.stem
        assert check_instance(inst) == [], f.stem
    assert (logs["additional"].groupby("scale").accepted.sum() == 4).all()


def test_main_pairs_start_at_seed_42_and_skip_failing_seeds(paper):
    _, logs = paper
    log = logs["main"].fillna("")
    assert log[["scale", "seed", "accepted"]].values.tolist() == [
        ["small", 42, False], ["small", 43, True], ["medium", 42, True], ["large", 42, True]]
    expected = "low: task type API is held by 1 developer(s); high: task type API is held by 1 developer(s)"
    assert log.reason.tolist() == [expected, "", "", ""]


def test_seed_42_small_pair_is_rejected():
    for sheets, level in zip(generate_pair("small", 42), ("low", "high")):
        assert check_sheets(sheets, f"small_{level}") == ["task type API is held by 1 developer(s)"]


def test_additional_pairs_start_at_seed_1(paper):
    _, logs = paper
    log = logs["additional"]
    assert log.groupby("scale", sort=False).seed.min().tolist() == [1, 1, 1]
    accepted = log[log.accepted].groupby("scale", sort=False).seed.apply(list).to_dict()
    assert accepted == {"small": [3, 6, 7, 8], "medium": [1, 2, 3, 5], "large": [1, 2, 3, 4]}


@pytest.mark.parametrize("name, seed", [("small_low", 43), ("small_high", 43), ("medium_low", 42), ("large_high", 42)])
def test_main_instances_are_generated_from_their_selected_seed(paper, name, seed):
    import src.generator as g
    root, _ = paper
    scale, level = name.split("_")
    g.write_instance(generate_pair(scale, seed)[level == "high"], root.parent / f"{name}_direct.xlsx")
    assert g.compare_files(root / "main" / f"{name}.xlsx", root.parent / f"{name}_direct.xlsx") is None


def test_low_high_pair_shares_teams_developers_tasks(paper):
    root, _ = paper
    for low, high in [("main/small_low", "main/small_high"), ("additional/large_low_3", "additional/large_high_3")]:
        a = pd.read_excel(root / f"{low}.xlsx", sheet_name=None)
        b = pd.read_excel(root / f"{high}.xlsx", sheet_name=None)
        for s in ("teams", "developers", "tasks"):
            pd.testing.assert_frame_equal(a[s], b[s])
        assert not a["dependencies"].equals(b["dependencies"])


def test_same_seed_gives_identical_output():
    a, b = generate_pair("medium", 7), generate_pair("medium", 7)
    for x, y in zip(a, b):
        for s in SHEETS:
            pd.testing.assert_frame_equal(x[s], y[s])


def test_small_main_scenario_seed_43_has_table1_size():
    s = generate_scenario("Small-Low", 43)
    assert len(s["tasks"]) == 50 and len(s["dependencies"]) == 37


def test_no_passing_seed_within_the_tries_raises(monkeypatch):
    import src.generator as g
    monkeypatch.setattr(g, "MAX_TRIES", 0)            # only seed 42 is tried, and the small pair fails
    with pytest.raises(RuntimeError, match="main small: only 0 of 1 seeds from 42 to 42 pass the checks"):
        g.select_pairs(g.MAIN_SEED, g.N_MAIN, "main")


def crafted(profiles, sp, experience, edges, types=None):
    types = types or ["X"] * len(sp)
    return Instance.from_lists(sp, types, profiles, experience, [0] * len(profiles), edges)


def test_task_type_with_single_developer_fails():
    inst = crafted([["X"], ["X"], ["Y"]], [2, 2, 2], ["I"] * 3, [(0, 1, .5)], types=["X", "X", "Y"])
    reasons = check_instance(inst)
    assert len(reasons) == 1 and "Y" in reasons[0] and "1 developer" in reasons[0]


def test_cycle_without_distinct_compatible_developers_fails():
    # tasks 0 and 1 form a loop; only developer 0 is skilled with duration >= theta (developer 1 too short)
    inst = crafted([["X"], ["X"]], [1, 1], ["I", "A"], [(0, 1, .5), (1, 0, .5)])
    reasons = check_instance(inst)
    assert len(reasons) == 1 and "cycle" in reasons[0] and "[0, 1]" in reasons[0]


def test_executable_cycle_passes():
    inst = crafted([["X"], ["X"]], [2, 2], ["I", "A"], [(0, 1, .5), (1, 0, .5)])
    assert check_instance(inst) == []


def _cli(*args):
    import subprocess, sys
    root = DATA.parent
    return subprocess.run([sys.executable, str(root / "generate_instances.py"), *map(str, args)],
                          cwd=root, capture_output=True, text=True)


def test_cli_new_writes_nothing_when_a_check_fails(tmp_path):
    r = _cli("new", "--scale", "small", "--seed", 1, "--out", tmp_path)   # seed 1: one type with a single developer
    assert r.returncode == 1 and "held by 1 developer" in r.stdout and not list(tmp_path.iterdir())


def test_cli_new_writes_the_pair(tmp_path):
    r = _cli("new", "--scale", "small", "--seed", 3, "--out", tmp_path)
    assert r.returncode == 0
    assert sorted(f.name for f in tmp_path.iterdir()) == ["small_high_seed3.xlsx", "small_low_seed3.xlsx"]
    load_instance(tmp_path / "small_low_seed3.xlsx")


def _listing(root):
    import hashlib
    return {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(root.rglob("*")) if f.is_file()}


CLI_PAPER_OUT = {}


@pytest.fixture(scope="module")
def cli_paper(tmp_path_factory):
    root = tmp_path_factory.mktemp("cli_paper")
    r = _cli("all", "--data", root)
    assert r.returncode == 0
    CLI_PAPER_OUT["stdout"] = r.stdout
    return root


def test_cli_paper_writes_only_the_30_instances(cli_paper):
    assert len(list((cli_paper / "main").glob("*.xlsx"))) == 6
    assert len(list((cli_paper / "additional").glob("*.xlsx"))) == 24
    assert sorted(f.name for f in cli_paper.rglob("*") if f.is_file() and f.suffix != ".xlsx") == []
    assert not (cli_paper / "exact").exists()


def test_cli_paper_prints_every_skipped_seed_and_its_reason(cli_paper):
    skipped = [l for l in CLI_PAPER_OUT["stdout"].splitlines() if "skipped" in l]
    assert skipped[0] == ("main small seed 42 skipped: low: task type API is held by 1 developer(s); "
                          "high: task type API is held by 1 developer(s)")
    assert len(skipped) == 1 + 5                     # main: seed 42 (small); additional: 5 seeds
    assert all(l.startswith("additional ") for l in skipped[1:])


def test_cli_check_matches_a_fresh_paper_set_and_writes_nothing(cli_paper):
    before = _listing(cli_paper)
    r = _cli("check", "--data", cli_paper)
    assert r.returncode == 0
    lines = r.stdout.strip().splitlines()
    assert len(lines) == 30 and all(l.startswith("MATCH") for l in lines)      # the 30 instances
    assert _listing(cli_paper) == before


def test_cli_check_on_empty_dir_reports_every_file_missing(tmp_path):
    r = _cli("check", "--data", tmp_path)
    lines = r.stdout.strip().splitlines()
    assert r.returncode == 1 and len(lines) == 30
    assert all(l.startswith("DIFFERENT") and l.endswith("(missing)") for l in lines)
    assert not list(tmp_path.iterdir())


def test_cli_check_on_repository_data_matches_and_writes_nothing():
    before = _listing(DATA)
    r = _cli("check")                               # default --data is config.DATA
    assert _listing(DATA) == before
    lines = r.stdout.strip().splitlines()
    assert r.returncode == 0 and len(lines) == 30 and all(l.startswith("MATCH") for l in lines), r.stdout


@pytest.mark.parametrize("name, coupling", [("small_low", 0.353), ("small_high", 0.646),
                                            ("medium_high", 0.655), ("large_low", 0.349)])
def test_rebuilt_main_average_coupling(paper, name, coupling):
    root, _ = paper
    assert round(load_instance(root / "main" / f"{name}.xlsx").coupling.mean(), 3) == coupling


def test_cli_check_reports_extra_files(cli_paper, tmp_path):
    import shutil
    data = tmp_path / "data"
    shutil.copytree(cli_paper, data)
    shutil.copy(data / "main" / "small_low.xlsx", data / "additional" / "small_low_9.xlsx")
    r = _cli("check", "--data", data)
    assert r.returncode == 1 and "EXTRA  additional/small_low_9.xlsx" in r.stdout


def test_paper_set_replaces_main_and_additional_but_keeps_exact(tmp_path):
    (tmp_path / "exact").mkdir()
    (tmp_path / "exact" / "exact.xlsx").write_bytes(b"keep")
    (tmp_path / "additional").mkdir()
    (tmp_path / "additional" / "stale.xlsx").write_bytes(b"old")
    write_paper_set(tmp_path)
    assert (tmp_path / "exact" / "exact.xlsx").read_bytes() == b"keep"
    assert not (tmp_path / "additional" / "stale.xlsx").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["additional", "exact", "main"]
    assert not list(tmp_path.parent.glob(f".{tmp_path.name}_new_*"))     # temporary sibling removed


def test_paper_set_writes_nothing_when_a_step_fails(tmp_path, monkeypatch):
    import src.generator as g
    select = g.select_pairs
    def fail_additional(first_seed, n_pairs, folder):      # main succeeds, the additional step fails
        if folder == "additional":
            raise RuntimeError("no seeds")
        return select(first_seed, n_pairs, folder)
    monkeypatch.setattr(g, "select_pairs", fail_additional)
    data = tmp_path / "data"
    with pytest.raises(RuntimeError, match="no seeds"):
        g.write_paper_set(data)
    assert not data.exists() and not list(tmp_path.iterdir())


def test_generate_scenario_restores_global_random_state():
    import random
    np.random.seed(5); random.seed(5)
    expected = (np.random.rand(), random.random())
    np.random.seed(5); random.seed(5)
    generate_scenario("Small-Low", 42)
    assert (np.random.rand(), random.random()) == expected


def test_too_few_free_tasks_for_cycles_raises(monkeypatch):
    import src.generator as g
    params = {**g.SCENARIO_PARAMETERS["Small-Low"], "tasks": 3, "cyclic_deps": 4, "dependencies": 4}
    monkeypatch.setitem(g.SCENARIO_PARAMETERS, "Tiny", params)
    with pytest.raises(ValueError, match="too few free tasks"):
        g.generate_scenario("Tiny", 1)


def _failing_replace(monkeypatch, fail_on):
    import os
    import src.generator as g
    real, calls = os.replace, [0]
    def replace(src, dst):
        calls[0] += 1
        if calls[0] in fail_on:
            raise OSError(f"simulated failure on move {calls[0]}")
        real(src, dst)
    monkeypatch.setattr(g.os, "replace", replace)


@pytest.mark.parametrize("fail_on", [{2}, {3}])     # 2: moving the old additional out; 3: moving the new main in
def test_failed_swap_restores_the_previous_folders(cli_paper, tmp_path, monkeypatch, fail_on):
    import shutil
    data = tmp_path / "data"
    shutil.copytree(cli_paper, data)
    (data / "main" / "marker.txt").write_text("previous")
    before = _listing(data)
    _failing_replace(monkeypatch, fail_on)
    with pytest.raises(RuntimeError, match="previous folders were restored"):
        write_paper_set(data)
    assert _listing(data) == before
    assert not list(tmp_path.glob(".data_new_*"))


def test_failed_rollback_keeps_the_temporary_folder(cli_paper, tmp_path, monkeypatch):
    import re, shutil
    data = tmp_path / "data"
    shutil.copytree(cli_paper, data)
    _failing_replace(monkeypatch, {3, 4})              # 4: the first undo move
    with pytest.raises(RuntimeError, match="could not restore") as err:
        write_paper_set(data)
    kept = re.search(r"kept in (.+)$", str(err.value)).group(1)
    from pathlib import Path
    assert Path(kept).exists() and (Path(kept) / "old_main").exists()


def test_cli_has_no_paper_command(tmp_path):
    assert _cli("paper", "--data", tmp_path).returncode != 0
