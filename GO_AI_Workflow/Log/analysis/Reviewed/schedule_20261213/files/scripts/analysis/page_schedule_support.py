"""Check design support from schedules alone, without reading ratings or results."""

import csv
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/raw/go_pro/PAGE/metadata.csv"
OUTPUT = ROOT / "tables/page_schedule_support.csv"
COLS = ["gameid", "year", "month", "day", "black_player", "white_player", "event", "komi", "rule"]
PAIR = ["first", "second"]
CELL = PAIR + ["black_player", "komi", "rule"]


def repeats(games, keys, days, distinct_events):
    eligible = set()
    for cell, group in games.groupby(keys):
        if len(group) < 2:
            continue
        matches = group[["date", "event"]].itertuples(index=False, name=None)
        for (start, event1), (end, event2) in combinations(matches, 2):
            if 0 < (end - start).days <= days and (not distinct_events or event1 != event2):
                eligible.add(cell)
                break
    return eligible


def annual_support(games):
    sides = pd.concat([games.black_player, games.white_player]).value_counts()
    active = set(sides[sides >= 5].index)
    graph = {name: set() for name in active}
    for a, b in games[PAIR].itertuples(index=False, name=None):
        if a in active and b in active:
            graph[a].add(b)
            graph[b].add(a)
    connected = 0
    while graph:
        todo = {next(iter(graph))}
        size = 0
        while todo:
            neighbors = graph.pop(todo.pop())
            size += 1
            todo.update(name for name in neighbors if name in graph)
        connected = max(size, connected)
    return len(active), connected


def main():
    print("Python", sys.version.split()[0], "pandas", pd.__version__, "columns", COLS)
    games = pd.read_csv(SOURCE, usecols=COLS).query("2010 <= year <= 2021").copy()
    assert games.gameid.is_unique and games.black_player.ne(games.white_player).all()
    assert not games[COLS].isna().any().any()
    games["date"] = pd.to_datetime(games[["year", "month", "day"]])
    games.sort_values(["date", "gameid"], inplace=True)
    games[PAIR] = [sorted(row) for row in zip(games.black_player, games.white_player)]
    rows = []
    for year, group in games.groupby("year"):
        active, connected = annual_support(group)
        rows.append(dict(period=str(year), screen="annual_active_5", games=len(group),
                         active=active, largest_component=connected))
    early = games.loc[games.year.between(2013, 2015)]
    late = games.loc[games.year.between(2019, 2021)]
    for label, keys, days, distinct in [
        ("pair_365", PAIR, 365, False),
        ("same_color_komi_rule_365", CELL, 365, False),
        ("same_color_komi_rule_distinct_event_365", CELL, 365, True),
        ("same_color_komi_rule_distinct_event_180", CELL, 180, True),
    ]:
        before = repeats(early, keys, days, distinct)
        after = repeats(late, keys, days, distinct)
        common = before & after
        for period, cells in [("2013-2015", before), ("2019-2021", after), ("both", common)]:
            pairs = {key[:2] for key in cells}
            rows.append(dict(period=period, screen=label, cells=len(cells), pairs=len(pairs),
                             players=len({name for pair in pairs for name in pair})))
        print(label, "common cells", len(common), "pairs", rows[-1]["pairs"], "players", rows[-1]["players"])
    with OUTPUT.open("x", encoding="utf-8", newline="") as stream:
        fields = ["period", "screen", "games", "active", "largest_component", "cells", "pairs", "players"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("PASS", len(games), "games", len(rows), "rows")


if __name__ == "__main__":
    main()
