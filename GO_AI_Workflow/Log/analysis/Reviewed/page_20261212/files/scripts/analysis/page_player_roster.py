"""List PAGE players active in 2010 through 2021 and trace their first recorded game."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/raw/go_pro/PAGE/metadata.csv"
OUTPUT = ROOT / "data/interim/go_pro/page_player_roster_2010_2021.csv"
START, END = 2010, 2021


def main():
    games = pd.read_csv(
        SOURCE, usecols=["gameid", "year", "month", "day", "black_player", "white_player"],
        keep_default_na=False,
    )
    assert games.gameid.is_unique
    assert games.black_player.ne(games.white_player).all()

    # PAGE can change the numeric ID after a player's first game. Its names
    # retain disambiguating suffixes, including those for players of the same name.
    players = games.melt(
        id_vars=["gameid", "year", "month", "day"], value_name="page_player",
        value_vars=["black_player", "white_player"],
    ).sort_values(["year", "month", "day", "gameid"])
    assert players.page_player.str.strip().ne("").all()
    first = players.drop_duplicates("page_player").set_index("page_player")
    first = first[["year", "gameid"]].rename(
        columns={"year": "first_page_year", "gameid": "first_page_gameid"}
    )
    window = players.loc[players.year.between(START, END)]
    roster = window.groupby("page_player").agg(
        first_window_year=("year", "min"),
        last_window_year=("year", "max"),
        games_in_window=("gameid", "size"),
    ).join(first)
    roster = roster[[
        "first_page_year", "first_page_gameid", "first_window_year",
        "last_window_year", "games_in_window",
    ]].reset_index().sort_values(["first_page_year", "page_player"])
    assert roster.first_page_year.le(roster.first_window_year).all()
    assert roster.games_in_window.sum() == 2 * games.year.between(START, END).sum()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    roster.to_csv(OUTPUT, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
