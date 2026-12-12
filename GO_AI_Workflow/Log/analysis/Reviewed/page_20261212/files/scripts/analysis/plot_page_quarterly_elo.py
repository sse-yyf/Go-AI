"""Plot the quarterly Elo distribution and its 90th-to-10th percentile gap."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "tables/page_quarterly_elo_distribution_2010_2021.csv"
OUT = ROOT / "Figures/checks"
# Milestones from the project design. For matches, mark the opening game.
EVENTS = [
    ("2016-03-09", "AlphaGo 对李世石首局"),
    ("2016-12-29", "Master 网络 60 局开赛"),
    ("2017-02-18", "Leela 0.9.0 发布"),
    ("2017-05-27", "乌镇决赛、首批自战棋谱公开"),
    ("2018-05-02", "ELF OpenGo 公开"),
]


def draw(table, dates, title, series, filename):
    fig, ax = plt.subplots(figsize=(11.4, 5.85))
    fig.subplots_adjust(left=.085, right=.865, top=.785, bottom=.31)
    fig.text(.055, .92, title, fontsize=18, weight="bold", color="#182e40")
    fig.text(.055, .855, "PAGE 活跃职业棋手   ·   2010Q1 至 2021Q4   ·   每个点代表一个季度",
             fontsize=10, color="#465b6b")
    for key, label, color in series:
        ax.plot(dates, table[key], color=color, lw=2, marker="o", ms=3, zorder=3)
        ax.annotate(f"{label}  {table[key].iloc[-1]:.1f}", (dates[-1], table[key].iloc[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center",
                    color=color, weight="bold", fontsize=9, annotation_clip=False)
    for n, (date, _) in enumerate(EVENTS, 1):
        x = pd.Timestamp(date)
        ax.axvline(x, color="#8c7c69", lw=.85, ls=(0, (3, 3)), zorder=1)
        # Alternate labels in the closely spaced 2016/2017 cluster.
        height = 1.075 if n == 3 else 1.015
        ax.annotate(str(n), (x, 1), xycoords=("data", "axes fraction"),
                    xytext=(x, height), textcoords=("data", "axes fraction"), ha="center",
                    va="bottom", fontsize=8, color="#644f39", clip_on=False,
                    arrowprops=dict(arrowstyle="-", lw=.65, color="#9b8973"))
    ax.set_xlim(pd.Timestamp("2010-01-01"), dates[-1] + pd.Timedelta(days=15))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xticks([pd.Timestamp(year=y, month=1, day=1) for y in range(2010, 2022)])
    ax.margins(y=.10)
    ax.set_ylabel("Elo 分", fontsize=10)
    ax.grid(axis="y", color="#dce4e9", lw=.7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bac8d0")
    ax.tick_params(length=0, pad=5, labelsize=9)
    for i, (date, label) in enumerate(EVENTS):
        col, row = i % 3, i // 3
        fig.text(.055 + col * .32, .195 - row * .058,
                 f"{i+1}   {date.replace('-', '.')}   {label}", fontsize=9, color="#594a3b")
    fig.text(.055, .055, "当季有对局且最近四个季度合计至少五局。每人每季取最后一个比赛日的 Elo，各人等权。",
             fontsize=9, color="#526571")
    fig.savefig(OUT / filename, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    table = pd.read_csv(SOURCE)
    quarters = pd.PeriodIndex(table.quarter, freq="Q")
    assert quarters.equals(pd.period_range("2010Q1", "2021Q4", freq="Q"))
    assert np.allclose(table.gap_p90_p10, table.p90 - table.p10, rtol=0, atol=2e-6)
    dates = quarters.to_timestamp(how="end").normalize()
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]
    OUT.mkdir(parents=True, exist_ok=True)
    draw(table, dates, "活跃棋手的季度 Elo 分布",
         [("p90", "P90", "#21637f"), ("p50", "中位数", "#785278"), ("p10", "P10", "#a45524")],
         "page_quarterly_elo_percentiles.png")
    draw(table, dates, "季度 Elo 差距（P90 减 P10）",
         [("gap_p90_p10", "差距", "#21637f")], "page_quarterly_elo_gap.png")


if __name__ == "__main__":
    main()
