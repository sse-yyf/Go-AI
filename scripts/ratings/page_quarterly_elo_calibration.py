"""Check the win-probability scale of pregame Elo within each PAGE quarter."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/go_pro"


def main():
    rows = pd.read_csv(DATA / "page_elo_player_game_2010_2021.csv")
    rows["quarter"] = pd.PeriodIndex(rows.date, freq="Q").astype(str)
    active = pd.read_csv(DATA / "page_quarterly_activity_2010_2021.csv").query("active")
    keys = ["quarter", "page_player"]
    seats = rows.merge(active[keys], on=keys, validate="many_to_one")
    black = seats.loc[seats.color.eq("black"), ["gameid", "quarter", "won", "elo_pre"]]
    white = seats.loc[seats.color.eq("white"), ["gameid", "elo_pre"]]
    games = black.merge(white, on="gameid", validate="one_to_one", suffixes=("_black", "_white"))
    games["gap"] = games.elo_pre_black - games.elo_pre_white
    results = []
    for quarter, group in games.groupby("quarter"):
        y = group.won.to_numpy()
        log_odds = group.gap.to_numpy() * np.log(10) / 400
        x = np.column_stack([np.ones(len(group)), log_odds])

        def loss_and_gradient(coefficients):
            scores = x @ coefficients
            return (np.logaddexp(0, scores) - y * scores).sum(), x.T @ (expit(scores) - y)

        fit = minimize(loss_and_gradient, [0., 1.], jac=True, method="BFGS")
        if np.max(np.abs(fit.jac)) > 1e-4:
            raise RuntimeError(f"Calibration fit failed for {quarter}")
        band = group.gap.abs().between(150, 250)
        favorite_wins = np.where(group.gap[band] > 0, y[band], 1 - y[band])
        results.append({
            "quarter": quarter, "games": len(group), "black_intercept": fit.x[0],
            "calibration_slope": fit.x[1], "games_gap_150_to_250": int(band.sum()),
            "favorite_wins_in_band": int(favorite_wins.sum()),
            "observed_win_rate_in_band": favorite_wins.mean(),
            "predicted_win_rate_in_band": expit(np.abs(log_odds[band])).mean(),
        })
    pd.DataFrame(results).to_csv(ROOT / "tables/page_quarterly_elo_calibration.csv",
                                 index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
