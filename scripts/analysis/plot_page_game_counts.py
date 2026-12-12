"""Plot the number of PAGE games per active player, counting both colors."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ROSTER = ROOT / "data/interim/go_pro/page_player_roster_2010_2021.csv"
OUTPUT = ROOT / "Figures/checks/page_player_game_counts_2010_2021.png"


def main():
    games = pd.read_csv(ROSTER)["games_in_window"]
    labels = ["1", "2 至 4", "5 至 9", "10 至 19", "20 至 49", "50 至 99",
              "100 至 199", "200 至 499", "500 及以上"]
    bins = [0, 1, 4, 9, 19, 49, 99, 199, 499, np.inf]
    counts = pd.cut(games, bins, labels=labels).value_counts(sort=False)
    assert counts.sum() == len(games)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    fig.subplots_adjust(left=.18, right=.95, top=.80, bottom=.14)
    fig.text(.05, .93, "每位职业棋手在 PAGE 中有多少盘对局？", fontsize=18, weight="bold")
    fig.text(.05, .85, f"2010 至 2021 年   ·   {len(games):,} 名棋手   ·   每条横柱标注人数和占比",
             fontsize=10, color="#475569")
    bars = ax.barh(labels, counts, height=.64, color="#32778a")
    ax.invert_yaxis()
    ax.bar_label(bars, labels=[f"{n} 人  ({n/len(games):.1%})" for n in counts],
                 padding=5, fontsize=9)
    ax.set_xlim(0, counts.max() * 1.36)
    ax.set_xlabel("棋手人数")
    ax.text(-.015, 1.025, "窗口内局数", transform=ax.transAxes, ha="right", fontsize=9)
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
