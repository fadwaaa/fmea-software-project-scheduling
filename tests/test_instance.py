import pytest
from config import DATA, MAIN_INSTANCES
from src.instance import Instance, load_instance


def tiny(edges, profiles, experience=None, sp=None):
    n = 1 + max(max(a, b) for a, b, *_ in edges)
    return Instance.from_lists(
        sp=sp or [2] * n, types=["X"] * n, profiles=profiles,
        experience=experience or ["I"] * len(profiles), teams=[0] * len(profiles),
        edges=[(a, b, c) for a, b, c in edges])


@pytest.mark.parametrize("name", MAIN_INSTANCES)
def test_main_instances_load_and_flags_follow_rule(name):
    inst = load_instance(DATA / "main" / f"{name}.xlsx")   # raises if is_cyclic disagrees with the cyclic-dependency rule
    assert inst.n_tasks in (50, 100, 200)


def test_cyclic_flag_follows_path_back_rule():
    inst = tiny([(0, 1, .5), (1, 0, .5), (1, 2, .5)], [["X"], ["X"]])
    assert list(inst.is_cyclic) == [True, True, False]


def _broken_copy(tmp_path, sheet, change):
    import pandas as pd
    sheets = pd.read_excel(DATA / "main" / "small_low.xlsx", sheet_name=None)
    sheets[sheet] = change(sheets[sheet].copy())
    path = tmp_path / "broken.xlsx"
    with pd.ExcelWriter(path) as w:
        for k, v in sheets.items():
            v.to_excel(w, sheet_name=k, index=False)
    return path


def test_wrong_cyclic_flag_in_a_file_is_rejected(tmp_path):
    def flip(e):
        e.loc[0, "is_cyclic"] = not bool(e.loc[0, "is_cyclic"])
        return e
    with pytest.raises(ValueError, match="is_cyclic"):
        load_instance(_broken_copy(tmp_path, "dependencies", flip))


def test_duplicated_dependency_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicated"):
        load_instance(_broken_copy(tmp_path, "dependencies", lambda e: pd_concat(e)))


def pd_concat(e):
    import pandas as pd
    return pd.concat([e, e.iloc[[0]]], ignore_index=True)


def test_task_ids_out_of_order_are_rejected(tmp_path):
    def swap(t):
        t.loc[[0, 1], "task_id"] = [1, 0]
        return t
    with pytest.raises(ValueError, match="row index"):
        load_instance(_broken_copy(tmp_path, "tasks", swap))


def test_task_without_any_skilled_developer_is_rejected():
    with pytest.raises(ValueError, match="no skill-compatible"):
        tiny([(0, 1, .5)], [["Y"], ["Y"]])


def test_profiles_given_as_lists_are_accepted():
    from src.instance import parse_profile
    assert parse_profile(["DB", "API"]) == ["DB", "API"]
    assert parse_profile("[np.str_('DB'), np.str_('UI/UX')]") == ["DB", "UI/UX"]
