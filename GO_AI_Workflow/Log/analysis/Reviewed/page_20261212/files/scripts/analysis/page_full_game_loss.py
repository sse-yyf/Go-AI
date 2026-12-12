"""Full-game mover-relative score loss for the rolling active PAGE sample."""

import numpy as np
import pandas as pd

from plot_page_quarterly_move_loss import COLORS, LABELS, OUT, ROOT, frame, line, plt, style_axis


RAW = ROOT / "data/raw/go_pro/PAGE"
PANEL = ROOT / "data/processed/go_pro"


def main():
    games = pd.read_csv(RAW / "metadata.csv", usecols=["gameid", "year", "length"])
    games = games.query("2010 <= year <= 2021").set_index("gameid")
    partial = []
    with pd.HDFStore(RAW / "ingame_statistics.h5", mode="r") as store:
        for chunk in store.select("data", columns=["gameid", "move", "lostscore"], chunksize=500_000):
            moves = chunk.loc[chunk.gameid.isin(games.index)].copy()
            if moves.empty:
                continue
            assert np.isfinite(moves.lostscore).all()
            moves["color"] = np.where(moves.move % 2, "black", "white")
            partial.append(moves.groupby(["gameid", "color"]).lostscore.agg(["sum", "count"]))
    sides = pd.concat(partial).groupby(level=["gameid", "color"]).sum()
    counts = sides["count"].unstack().reindex(games.index)
    assert counts.black.eq((games.length + 1) // 2).all() and counts.white.eq(games.length // 2).all()
    sides["game_mean_loss"] = -sides["sum"] / sides["count"]
    seats = pd.read_csv(PANEL / "page_elo_player_game_2010_2021.csv",
                        usecols=["gameid", "color", "page_player", "date"])
    seats["quarter"] = pd.PeriodIndex(seats.date, freq="Q").astype(str)
    keys = ["quarter", "page_player"]
    active = pd.read_csv(PANEL / "page_quarterly_activity_2010_2021.csv").query("active")
    seats = seats.merge(active[keys], on=keys, validate="many_to_one")
    scores = seats.join(sides, on=["gameid", "color"], validate="one_to_one")
    assert scores.game_mean_loss.notna().all()
    players = scores.groupby(keys).agg(
        valid_games=("gameid", "size"), valid_moves=("count", "sum"),
        mean_loss_per_move=("game_mean_loss", "mean"))
    assert players.valid_games.equals(active.set_index(keys).games_this_quarter.sort_index())
    grouped = players.groupby("quarter")
    table = grouped.mean_loss_per_move.quantile([.1, .5, .9]).unstack()
    table.columns = ["p10", "p50", "p90"]
    table["gap_p90_p10"] = table.p90 - table.p10
    table["gap_change_vs_2015Q4"] = table.gap_p90_p10 - table.at["2015Q4", "gap_p90_p10"]
    table["active_players"] = grouped.size()
    table["unique_games"] = scores.groupby("quarter").gameid.nunique()
    table["valid_moves"] = grouped.valid_moves.sum()
    table.to_csv(ROOT / "tables/page_quarterly_full_game_loss.csv", encoding="utf-8-sig", float_format="%.8f")
    players.to_csv(PANEL / "page_player_quarter_full_game_loss.csv", encoding="utf-8-sig", float_format="%.8f")

    quarters = pd.period_range("2010Q1", "2021Q4", freq="Q")
    assert quarters.astype(str).tolist() == table.index.tolist()
    dates = quarters.to_timestamp(how="end").normalize()
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]
    OUT.mkdir(parents=True, exist_ok=True)
    fig, (upper, lower) = plt.subplots(2, 1, figsize=(11.4, 7.6), sharex=True)
    fig.subplots_adjust(left=.085, right=.865, top=.80, bottom=.225, hspace=.36)
    frame(fig, "活跃棋手的全局每手目损", "第一手至实际终局。每位棋手先逐局计算自己的每手平均目损，再对当季各局等权平均。")
    upper.set_title("每季棋手分布", loc="left", fontsize=11, weight="bold")
    lower.set_title("目损差距（P90 减 P10）", loc="left", fontsize=11, weight="bold")
    for key in ["p10", "p50", "p90"]:
        line(upper, dates, table[key], LABELS[key], COLORS[key])
    line(lower, dates, table.gap_p90_p10, "差距", "#21637f")
    lower.axhline(table.at["2015Q4", "gap_p90_p10"], color="#777777", linestyle=":", linewidth=1)
    lower.set_title("目损差距（P90 减 P10） · 横虚线为 2015Q4 水平", loc="left", fontsize=11, weight="bold")
    for ax in [upper, lower]:
        style_axis(ax, dates, number_events=(ax is upper))
        ax.margins(y=.10)
    fig.savefig(OUT / "page_quarterly_full_game_loss.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
