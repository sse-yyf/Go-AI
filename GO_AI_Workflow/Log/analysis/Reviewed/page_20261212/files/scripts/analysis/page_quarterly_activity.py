"""Build an open player-quarter panel, with recent activity measured at quarter end."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/go_pro/PAGE/metadata.csv"
RATINGS = ROOT / "data/processed/go_pro/page_elo_player_game_2010_2021.csv"
OUTPUT = ROOT / "data/processed/go_pro/page_quarterly_activity_2010_2021.csv"


def main():
    raw = pd.read_csv(RAW, usecols=["gameid", "year", "month", "day", "black_player",
                                    "white_player", "black_age", "white_age"])
    raw = raw.sort_values(["year", "month", "day", "gameid"]).reset_index(drop=True)
    raw["quarter"] = pd.to_datetime(raw[["year", "month"]].assign(day=1)).dt.to_period("Q")
    players = pd.concat([
        raw[["gameid", "quarter", f"{side}_player", f"{side}_age"]].set_axis(
            ["gameid", "quarter", "page_player", "age"], axis=1)
        for side in ("black", "white")
    ]).sort_index(kind="stable")
    first = players.drop_duplicates("page_player")
    first = first.set_index("page_player")[["quarter", "age"]].rename(
        columns={"quarter": "first_page_quarter", "age": "first_page_age"})
    # Fill missing calendar quarters before rolling, including 2009 for warm-up.
    grid = players.groupby(["quarter", "page_player"]).size().unstack(fill_value=0)
    grid = grid.reindex(pd.period_range("2009Q2", "2021Q4", freq="Q"), fill_value=0)
    grid.index.name = "quarter"
    recent = grid.rolling(4, min_periods=4).sum().loc["2010Q1":]
    ratings = pd.read_csv(RATINGS, usecols=["page_player", "date", "gameid", "elo_day_end",
                                             "games_through_day"]).sort_values(["date", "gameid"])
    ratings["quarter"] = pd.PeriodIndex(ratings.date, freq="Q")
    panel = ratings.groupby(["quarter", "page_player"]).agg(
        games_this_quarter=("gameid", "size"), last_game_date=("date", "last"),
        elo_end_quarter=("elo_day_end", "last"), career_page_games=("games_through_day", "last"),
    )
    expected = grid.loc["2010Q1":].stack()
    pd.testing.assert_series_equal(panel.games_this_quarter, expected[expected > 0], check_names=False)
    panel["games_last_4_quarters"] = recent.stack().reindex(panel.index).astype(int)
    panel["active"] = panel.games_last_4_quarters.ge(5)
    panel = panel.join(first, on="page_player")
    panel.to_csv(OUTPUT, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
