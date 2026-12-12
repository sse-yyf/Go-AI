"""Build the fixed active PAGE cohort using only information through 2013."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/processed/go_pro/page_elo_player_game_2010_2021.csv"
OUTPUT = ROOT / "data/interim/go_pro/page_active_cohort_2013.csv"


def main():
    detail = pd.read_csv(SOURCE, usecols=["page_player", "year", "date", "gameid",
                                         "games_through_day", "elo_day_end"])
    window = detail.loc[detail.year.isin([2012, 2013])]
    games = window.groupby(["page_player", "year"]).size().unstack()
    base = (window.loc[window.year.eq(2013)].sort_values(["date", "gameid"])
            .drop_duplicates("page_player", keep="last").set_index("page_player"))
    cohort = pd.DataFrame({
        "games_2012": games[2012].fillna(0).astype(int),
        "games_2013": games[2013].fillna(0).astype(int),
        "games_through_2013": base.games_through_day,
        "elo_end_2013": base.elo_day_end,
    }).query("games_2012 >= 5 and games_2013 >= 5 and games_through_2013 >= 20").copy()
    cohort["games_through_2013"] = cohort.games_through_2013.astype(int)
    cohort["elo_quartile_2013"] = pd.qcut(cohort.elo_end_2013, 4, labels=[1, 2, 3, 4])
    cohort.sort_values("elo_end_2013").to_csv(OUTPUT, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
