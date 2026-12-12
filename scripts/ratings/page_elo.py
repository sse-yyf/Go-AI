"""Rebuild forward Elo and extract the published PAGE WHR for the study roster."""

import csv
from collections import Counter
from itertools import groupby
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/raw/go_pro/PAGE/metadata.csv"
ROSTER = ROOT / "data/interim/go_pro/page_player_roster_2010_2021.csv"
OUT = ROOT / "data/processed/go_pro"
START, END = 2010, 2021
INITIAL, K, SCALE = 1500.0, 20.0, 400.0


def main():
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        games = list(csv.DictReader(stream))
    for game in games:
        game["date"] = tuple(int(game[key]) for key in ("year", "month", "day"))
    games.sort(key=lambda g: (g["date"], int(g["gameid"])))
    assert len({g["gameid"] for g in games}) == len(games)
    ratings = {}
    experience = Counter()
    appearances = []
    for (year, month, day), day_games in groupby(games, key=lambda g: g["date"]):
        if year > END:
            break
        delta = Counter()
        played = Counter()
        day_rows = []
        for game in day_games:
            black, white = game["black_player"], game["white_player"]
            assert black and white and black != white
            assert game["winner"] in ("0", "1")
            black_win = int(game["winner"] == "0")
            black_pre = ratings.get(black, INITIAL)
            white_pre = ratings.get(white, INITIAL)
            expected = 1 / (1 + 10 ** ((white_pre - black_pre) / SCALE))
            change = K * (black_win - expected)
            delta[black] += change
            delta[white] -= change
            played.update((black, white))
            if year >= START:
                for color, name, opponent, won, pre in (
                    ("black", black, white, black_win, black_pre),
                    ("white", white, black, 1 - black_win, white_pre),
                ):
                    day_rows.append({
                        "page_player": name, "year": year,
                        "date": f"{year:04d}-{month:02d}-{day:02d}",
                        "gameid": int(game["gameid"]), "color": color,
                        "opponent": opponent, "won": won,
                        "page_whr": game[f"{color}_whr"],
                        "games_before_day": experience[name], "elo_pre": pre,
                    })
        # With no reliable times of day, use the same opening rating for all
        # games on a date and apply their summed changes after play ends.
        for name, change in delta.items():
            ratings[name] = ratings.get(name, INITIAL) + change
        experience.update(played)
        for row in day_rows:
            name = row["page_player"]
            row["elo_day_end"] = ratings[name]
            row["games_through_day"] = experience[name]
        appearances.extend(day_rows)

    detail = pd.DataFrame(appearances)
    roster = pd.read_csv(ROSTER).set_index("page_player")
    counts = detail.groupby("page_player").size().sort_index()
    assert counts.equals(roster.games_in_window.sort_index())
    OUT.mkdir(parents=True, exist_ok=True)
    detail.to_csv(OUT / f"page_elo_player_game_{START}_{END}.csv", index=False,
                  encoding="utf-8-sig", float_format="%.6f")


if __name__ == "__main__":
    main()
