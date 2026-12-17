import argparse
import sys
import tempfile
from pathlib import Path
import config
from src.generator import SCALES, check_sheets, compare_files, generate_pair, write_instance, write_paper_set

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    for c in ("all", "check"):
        sub.add_parser(c).add_argument("--data", type=Path, default=config.DATA)
    new = sub.add_parser("new")
    new.add_argument("--scale", choices=SCALES, required=True)
    new.add_argument("--seed", type=int, required=True)
    new.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    if a.command == "all":
        logs = write_paper_set(a.data)
        n = sum(len(list((a.data / s).glob("*.xlsx"))) for s in ("main", "additional"))
        print(f"{n} instances written to {a.data / 'main'} and {a.data / 'additional'}")
        for sub, log in logs.items():
            print(sub, log[log.accepted].groupby("scale", sort=False).seed.apply(list).to_dict())
            for row in log[~log.accepted].itertuples():
                print(f"{sub} {row.scale} seed {row.seed} skipped: {row.reason}")
    elif a.command == "check":
        with tempfile.TemporaryDirectory() as tmp:
            write_paper_set(Path(tmp))
            different = 0
            generated = sorted(Path(tmp).glob("*/*.xlsx"))
            for new_file in generated:
                old = a.data / new_file.parent.name / new_file.name
                if not old.exists():
                    diff = "missing"
                else:
                    diff = compare_files(new_file, old)
                different += diff is not None
                print(f"{'MATCH' if diff is None else 'DIFFERENT'}  {new_file.parent.name}/{new_file.name}"
                      + ("" if diff is None else f"  ({diff})"))
            names = {(f.parent.name, f.name) for f in generated}
            for old in sorted(f for s in ("main", "additional") for f in (a.data / s).glob("*.xlsx")):
                if (old.parent.name, old.name) not in names:
                    different += 1
                    print(f"EXTRA  {old.parent.name}/{old.name}  (no generated counterpart)")
        sys.exit(1 if different else 0)
    else:
        pair = dict(zip(("low", "high"), generate_pair(a.scale, a.seed)))
        failed = {lv: r for lv, s in pair.items() if (r := check_sheets(s, f"{a.scale}_{lv}_seed{a.seed}"))}
        for lv, reasons in failed.items():
            print(f"{a.scale}_{lv}_seed{a.seed} fails: {'; '.join(reasons)}")
        if failed:
            sys.exit(1)
        for lv, sheets in pair.items():
            write_instance(sheets, a.out / f"{a.scale}_{lv}_seed{a.seed}.xlsx")
        print(f"written: {a.out / f'{a.scale}_low_seed{a.seed}.xlsx'}, {a.out / f'{a.scale}_high_seed{a.seed}.xlsx'}")
