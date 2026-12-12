"""Check the existing PAGE descriptive tables without rebuilding or editing them."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from file_review import ROOT, sha256


def main():
    if not __debug__:
        raise RuntimeError("Run checks with Python assertions enabled")
    print(f"Python {sys.version.split()[0]}, pandas {pd.__version__}, numpy {np.__version__}")
    raw = ROOT / "data/raw/go_pro/PAGE"
    panel = ROOT / "data/processed/go_pro"
    tables = ROOT / "tables"
    manifest = (ROOT / "data/metadata/page_sha256.txt").read_text().splitlines()
    hashes = {name: digest for digest, name in (line.split(maxsplit=1) for line in manifest)}
    for name in ("metadata.csv", "ingame_statistics.h5"):
        assert sha256(raw / name) == hashes[name], name
        print(f"PASS {name} matches page_sha256.txt")

    games = pd.read_csv(raw / "metadata.csv").query("2010 <= year <= 2021")
    assert games.gameid.is_unique
    games = games.sort_values(["year", "month", "day", "gameid"])
    sides = pd.concat([
        games[["year", f"{side}_player", f"{side}_whr", "gameid"]].set_axis(
            ["year", "page_player", "whr", "gameid"], axis=1)
        for side in ("black", "white")
    ])
    # Each player appears on only one side of a game. Recover date order across colors.
    order = pd.Series(np.arange(len(games)), index=games.gameid)
    sides = sides.sort_values("gameid", key=lambda ids: ids.map(order))
    print(f"Window: {len(games)} games, {sides.page_player.nunique()} players")
    years = sides.groupby(["year", "page_player"]).agg(n=("gameid", "size"), whr=("whr", "last"))
    yearly = years.query("n >= 5").groupby("year").whr
    annual = pd.read_csv(tables / "page_annual_whr_distribution_2010_2021.csv").set_index("year")
    assert annual.index.tolist() == list(range(2010, 2022))
    assert annual.active_players.equals(yearly.size())
    np.testing.assert_allclose(annual[["p10", "p50", "p90"]], yearly.quantile([.1, .5, .9]).unstack())
    print(f"PASS annual WHR: {len(annual)} years, {annual.active_players.sum()} player-years")

    active = pd.read_csv(panel / "page_quarterly_activity_2010_2021.csv").query("active")
    keys = ["quarter", "page_player"]
    assert not active.duplicated(keys).any()
    assert active.games_this_quarter.ge(1).all() and active.games_last_4_quarters.ge(5).all()
    counts = active.groupby("quarter").size()
    assert counts.index.tolist() == pd.period_range("2010Q1", "2021Q4", freq="Q").astype(str).tolist()
    print(f"Quarterly panel: {len(active)} active player-quarters, {active.page_player.nunique()} players")
    for suffix, groups in [
        ("elo_distribution_2010_2021", []),
        ("move_loss_distribution_2010_2021", ["stage"]),
        ("endgame_loss", ["first_move"]),
        ("full_game_loss", []),
    ]:
        table = pd.read_csv(tables / f"page_quarterly_{suffix}.csv")
        expected = {"stage": ["opening", "middle"], "first_move": [151, 181, 201]}
        index = pd.MultiIndex.from_product([counts.index] + [expected[k] for k in groups])
        actual = pd.MultiIndex.from_frame(table[["quarter", *groups]])
        assert actual.is_unique and actual.sort_values().equals(index.sort_values())
        assert table.active_players.eq(table.quarter.map(counts)).all()
        assert (table.p10.le(table.p50) & table.p50.le(table.p90)).all()
        np.testing.assert_allclose(table.p90 - table.p10, table.gap_p90_p10, atol=2e-6, rtol=0)
        print(f"PASS {suffix}: {len(table)} rows, periods, counts, quantile ordering and gaps")
    print("PASS existing table checks")


if __name__ == "__main__":
    main()
