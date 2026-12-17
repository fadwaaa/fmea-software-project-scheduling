import argparse
import sys
from pathlib import Path
import pandas as pd
import config
from src.statistics import StatisticsError, check_main, statistics_tables, paper_layout, summary, table1, figure


def main_statistics(results):
    results = Path(results)
    file = results / "main" / "metrics.csv"
    if not file.exists():
        print(f"ERROR {file} not found (run compute_metrics.py first)", file=sys.stderr)
        return 1
    rows = pd.read_csv(file)
    try:
        check_main(rows)
        tables = statistics_tables(rows)
    except StatisticsError as err:
        print(f"ERROR {err}; nothing written", file=sys.stderr)
        return 1
    out = results / "main" / "statistics"
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        paper_layout(table).to_csv(out / f"{name}.csv", encoding="utf-8")
    for name, metric, label in (("fig1_hv", "hv", "HV"), ("fig2_igd", "igd", "IGD")):
        fig = figure(summary(rows, metric), label)
        fig.savefig(out / f"{name}.png", dpi=300)
    table1(config.DATA / "main").to_csv(results / "main" / "table1.csv", encoding="utf-8")
    print(f"wrote {len(tables)} tables, fig1_hv.png and fig2_igd.png to {out}, and {results / 'main' / 'table1.csv'}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(config.RESULTS))
    args = ap.parse_args()
    sys.exit(main_statistics(args.results))
