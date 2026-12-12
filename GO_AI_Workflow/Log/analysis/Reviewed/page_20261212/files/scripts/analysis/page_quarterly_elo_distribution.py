"""Summarize each active-player cross section against one reference quarter."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/processed/go_pro/page_quarterly_activity_2010_2021.csv"
OUTPUT = ROOT / "tables/page_quarterly_elo_distribution_2010_2021.csv"
REFERENCE = "2015Q4"


def main():
    panel = pd.read_csv(SOURCE)
    active = panel.loc[panel.active]
    assert not active.duplicated(["quarter", "page_player"]).any()
    ratings = active.groupby("quarter").elo_end_quarter
    result = ratings.quantile([.10, .25, .50, .75, .90]).unstack()
    result.columns = ["p10", "p25", "p50", "p75", "p90"]
    result.insert(0, "active_players", ratings.count())
    result["gap_p90_p10"] = result.p90 - result.p10
    result["gap_p50_p10"] = result.p50 - result.p10
    result["gap_p90_p50"] = result.p90 - result.p50
    result["iqr"] = result.p75 - result.p25
    result["gap_change_vs_2015Q4"] = result.gap_p90_p10 - result.at[REFERENCE, "gap_p90_p10"]
    result.to_csv(OUTPUT, encoding="utf-8-sig", float_format="%.6f")


if __name__ == "__main__":
    main()
