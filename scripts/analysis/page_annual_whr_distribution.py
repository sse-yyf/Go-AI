"""Plot the annual cross section of active players using PAGE's published WHR."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def main():
    cols = ["year", "date", "page_player", "gameid", "page_whr"]
    detail = pd.read_csv(ROOT / "data/processed/go_pro/page_elo_player_game_2010_2021.csv",
                         usecols=cols).sort_values(["date", "gameid"])
    records = detail.groupby(["year", "page_player"])
    active = detail.loc[records.gameid.transform("size") >= 5]
    last = active.drop_duplicates(["year", "page_player"], keep="last")
    assert last.page_whr.notna().all()
    ratings = last.groupby("year").page_whr
    table = ratings.quantile([.1, .5, .9]).unstack()
    table.columns = ["p10", "p50", "p90"]
    table.insert(0, "active_players", ratings.size())
    table["gap_p90_p10"] = table.p90 - table.p10
    table["gap_p90_p50"] = table.p90 - table.p50
    table["gap_p50_p10"] = table.p50 - table.p10
    assert table.index.tolist() == list(range(2010, 2022))
    table.to_csv(ROOT / "tables/page_annual_whr_distribution_2010_2021.csv", float_format="%.1f")

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 6.8), sharex=True)
    fig.subplots_adjust(left=.09, right=.78, top=.80, bottom=.16, hspace=.30)
    fig.text(.055, .935, "活跃职业棋手的年度 WHR 分布", fontsize=19, weight="bold")
    fig.text(.055, .87, "每年纳入 PAGE 收录至少 5 局的棋手，每人取当年最后一局记录的 WHR，各人等权。", fontsize=10)
    panels = [
        [("p90", "P90", "#21637f"), ("p50", "中位数", "#785278"), ("p10", "P10", "#a45524")],
        [("gap_p90_p10", "P90 减 P10", "#21637f"), ("gap_p90_p50", "P90 减 P50", "#785278")],
    ]
    for ax, series, unit in zip(axes, panels, ["WHR 分数", "WHR 分差"]):
        ax.axvspan(2015.5, 2018.5, color="#f4ecdf", zorder=0)
        for key, label, color in series:
            ax.plot(table.index, table[key], color=color, marker="o", ms=4, lw=2)
            end = table.at[2021, key]
            ax.annotate(f"{label}   {end:,.1f}", (2021, end), xytext=(8, 0),
                        textcoords="offset points", va="center", color=color, weight="bold")
        ax.set_ylabel(unit)
        ax.set_xlim(2009.8, 2021.15)
        ax.set_xticks(table.index)
        ax.margins(y=.15)
        ax.grid(axis="y", color="#dce4e9", lw=.65)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(length=0, pad=5)
    fig.text(.055, .045, "阴影标出 2016 至 2018 年，依次为 AlphaGo 对李世石、乌镇对局与棋谱公开、ELF OpenGo 发布。", fontsize=9)
    fig.savefig(ROOT / "Figures/checks/page_annual_whr_distribution.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
