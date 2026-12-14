"""Run the two local PAGE checks in sections four and five of the Go design.

From project root, run python -B scripts/analysis/page_phase3.py for new results.
Add --check-only to rerun all estimates without publishing any files. Existing
tables, if present, are compared with the new results in that mode.
"""

import argparse
import os
from pathlib import Path
import sys
import tempfile

for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import matplotlib
import numpy as np
import pandas as pd
import scipy
from PIL import Image

if __package__:
    from . import page_phase3_catchup as catchup, page_phase3_headtohead as direct
    from . import page_phase3_repeat as repeat, plot_page_phase3 as plots
else:
    import page_phase3_catchup as catchup
    import page_phase3_headtohead as direct
    import page_phase3_repeat as repeat
    import plot_page_phase3 as plots

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "tables"
FIGURES = ROOT / "Figures/checks"
PATH = ROOT / "data/processed/go_pro"
PREFIX = "page_phase3_"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inputs():
    master, decisions, elo = [pd.read_csv(PATH / f"page_{name}_2010_2021.csv")
                              for name in ("game_master", "player_game_decisions", "elo_player_game")]
    cohort = pd.read_csv(ROOT / "data/interim/go_pro/page_active_cohort_2013.csv")
    require(master.clean_game.eq(1).all() and len(master) == 54431, "Unexpected master sample")
    q = pd.to_datetime(master.date).dt.to_period("Q").astype(str)
    require(q.eq(master.quarter).all(), "Quarter does not match date")
    idx = master.set_index("gameid", verify_integrity=True)
    for table in (decisions, elo):
        require(len(table) == 2*len(master) and not table.duplicated(["gameid", "color"]).any(),
                "Expected one observation per game and color")
        ref = idx.loc[table.gameid]
        black = table.color.eq("black")
        require(table.color.isin(["black", "white"]).all(), "Invalid color")
        for field in ("year", "date", "quarter", "event", "length", "clean_game"):
            if field in table.columns:
                np.testing.assert_array_equal(table[field], ref[field])
        for name, flag in [("page_player", black), ("opponent", ~black)]:
            np.testing.assert_array_equal(table[name], np.where(flag, ref.black_player, ref.white_player))
        if "won" in table:
            np.testing.assert_array_equal(table.won, np.where(black, ref.black_won, 1 - ref.black_won))
    require(decisions.reached_120.eq(decisions.length.ge(120)).all(), "Invalid move 120 flag")
    for stage, start, end in zip(catchup.STAGES, (1, 1, 61, 151, 181, 201),
                                 (None, 60, 120, None, None, None)):
        # Every interval starts with Black. Only later stages may be missing.
        available = (decisions.length.clip(upper=end) - start + 1).clip(lower=0)
        moves = (available + decisions.color.eq("black").astype(int)) // 2
        np.testing.assert_array_equal(moves, decisions[stage + "_moves"])
        for suffix in ("mean_loss", "mean_wr_loss", "blunder5_rate"):
            values = decisions[f"{stage}_{suffix}"]
            require(values.isna().eq(moves.eq(0)).all() and np.isfinite(values.dropna()).all(),
                    f"Invalid {stage} {suffix}")
        require(decisions[stage + "_blunder5_rate"].dropna().between(0, 1).all(), "Blunder units")
    print("Validated colors, winners, stages, dates and coverage", len(master), len(decisions), len(cohort))
    return master, decisions, elo, cohort


def validate(folder):
    def read(name, key):
        data = pd.read_csv(folder / f"{PREFIX}{name}.csv")
        require(len(data) and not data.duplicated(key).any(), f"Empty or duplicate keys in {name}")
        return data

    tags = ["spec", "period_a", "period_b"]
    summary = read("repeat", tags)
    pairs = read("repeat_cells", tags + repeat.CELL)
    matches = read("repeat_matches", ["gameid_g", "gameid_h"])
    loo = read("repeat_loo", tags + ["omitted"])
    require(matches.winner_g.eq(matches.winner_h).eq(matches.repeat).all()
            and matches.gap_days.between(1, 365).all()
            and matches.event_g.ne(matches.event_h).all(), "Game combination rules")
    observed = summary.query("period_a == '2013-2015' and period_b == '2019-2021'").set_index("spec")
    for name, size in {"pair_only": 313, "same_conditions": 113, "main": 98, "days180": 60}.items():
        require(observed.at[name, "n_pairs"] == size, f"Unexpected schedule support for {name}")
    require(observed.at["main", "n_cells"] == 118 and observed.at["main", "n_players"] == 78,
            "Unexpected common cells")
    # Recover equal pair weights from the main match list alone.
    cells = matches.groupby(repeat.CELL + ["period"]).repeat.mean().unstack()
    common = cells[["2013-2015", "2019-2021"]].dropna().groupby(level=[0, 1]).mean()
    np.testing.assert_allclose(common.mean(), observed.loc["main", ["rate_a", "rate_b"]].astype(float))
    np.testing.assert_allclose(pairs.groupby(tags).weight.sum(), 1)
    print("Read back", len(pairs), "common cells and", len(loo), "leave-one-player-out estimates")
    print(observed.loc[["main", "days180", "days181_365", "league"]].to_string())
    keys = ["spec", "outcome"]
    estimates = read("catchup", keys + ["quarter"])
    tests = read("catchup_tests", keys)
    contrast = read("catchup_contrasts", keys + ["contrast"])
    levels = read("levels", ["outcome", "group", "quarter"])
    selection = read("selection", ["outcome", "quarter"])
    require(selection.standardized_change.notna().all(), "Nonestimable standardization")
    require((levels.observed <= levels.active).all() and (levels.active <= levels["size"]).all(),
            "Invalid stage support")
    require(len(tests)*2 == len(contrast) and tests.pre_p.between(0, 1).all(), "Incomplete tests")
    h = read("headtohead", ["spec", "quarter"])
    read("headtohead_support", ["spec"])
    changes = read("headtohead_contrasts", ["spec"])
    for frame, cols, field, delta, group_keys in [
        (estimates, "effect", "se", contrast.query("contrast == 'late_minus_pre'"), keys),
        (h, "effect_pp", "se_pp", changes, ["spec"]),
    ]:
        for index, block in frame.groupby(group_keys):
            b = block.sort_values("quarter")
            require(b.quarter.tolist() == catchup.QUARTERS, f"Incomplete calendar for {index}")
            require(b[cols].iloc[7] == 0 and b[field].dropna().gt(0).all(), "Invalid reference or SE")
            if b[cols].notna().all():
                target = delta.set_index(group_keys).loc[index, cols]
                np.testing.assert_allclose(b[cols].iloc[20:].mean() - b[cols].iloc[:8].mean(),
                                           target, atol=1e-9)
    main = estimates.loc[estimates.spec.eq("main")].pivot(index="quarter", columns="outcome", values="effect")
    for name in main.columns:
        if name.endswith("_difference"):
            prefix = name.removesuffix("_difference")
            np.testing.assert_allclose(main[name], main[prefix + "_middle"] - main[prefix + "_opening"],
                                       atol=1e-9)
    act = levels.query("outcome == 'full'").assign(rate=lambda d: 100*d.active/d["size"])
    act = act.pivot(index="quarter", columns="group", values="rate")
    gap = act[1] - act[4]
    np.testing.assert_allclose(main.active, gap - gap.loc["2015Q4"], atol=1e-9)
    require(h.groupby("spec").games.sum().eq(794).all()
            and h.groupby("spec").low_wins.sum().eq(236).all(), "Unexpected head-to-head counts")
    print("Head-to-head contrasts\n", changes.to_string(index=False))
    print("Checked all quarterly contrasts, appearance grid and within-game differences")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Run in isolation and compare existing tables")
    args = parser.parse_args()
    print(sys.executable, sys.version, "numpy", np.__version__, "pandas", pd.__version__,
          "scipy", scipy.__version__, "matplotlib", matplotlib.__version__, "font", plots.FONT)
    print("Bootstrap seed", catchup.SEED, "draws", catchup.DRAWS, "one BLAS thread")
    master, decisions, elo, cohort = inputs()
    with tempfile.TemporaryDirectory(dir=ROOT / "explorations", prefix="page_phase3_") as tmp:
        tmp = Path(tmp)
        repeat.run(master, tmp)
        direct.run(master, cohort, tmp)
        catchup.run(master, cohort, elo, decisions, tmp)
        validate(tmp)
        plots.run(tmp, tmp)
        files = sorted(tmp.iterdir())
        require(len(files) == 15, "Expected 12 tables and 3 plots")
        destinations = {}
        for path in files:
            figure = path.suffix == ".png"
            target = (FIGURES if figure else TABLES) / path.name
            if figure:
                with Image.open(path) as image:
                    image.verify()
            if target.exists():
                if not args.check_only:
                    raise FileExistsError(f"Archive existing output before replacement: {target}")
                if not figure:
                    pd.testing.assert_frame_equal(pd.read_csv(path), pd.read_csv(target),
                                                  atol=1e-9, rtol=1e-9)
            destinations[path] = target
        if not args.check_only:
            for path, target in destinations.items():
                target.parent.mkdir(exist_ok=True, parents=True)
                path.rename(target)
        print("Validated" if args.check_only else "Published", len(files), "files")


if __name__ == "__main__":
    main()
