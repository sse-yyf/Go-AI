"""Phase 1A: PAGE sample audit, network/bridge checks, split-sample support, and master panels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
YEARS = list(range(2010, 2022))
C_STAR_RULE = 0
C_STAR_KOMI = 6.5
C_STAR_LABEL = "rule0_komi6.5"
NATIONS = ("cn", "kr", "jp", "tw", "other")
STAGES = (
    ("full", 1, None),
    ("opening", 1, 60),
    ("middle", 61, 120),
    ("endgame_151", 151, None),
    ("endgame_181", 181, None),
    ("endgame_201", 201, None),
)
TOUR_FLAGS = (
    "world_toptier",
    "national_toptier",
    "international",
    "national",
    "championship",
    "league",
    "arena",
    "team",
    "friendly",
    "female",
)


def largest_connected_component(players: set[str], edges: list[tuple[str, str]]) -> set[str]:
    """Return the vertex set of the largest connected component on an undirected graph."""
    if not players:
        return set()
    adj: dict[str, set[str]] = {p: set() for p in players}
    for a, b in edges:
        if a in adj and b in adj and a != b:
            adj[a].add(b)
            adj[b].add(a)
    visited: set[str] = set()
    best: set[str] = set()
    for start in adj:
        if start in visited:
            continue
        comp: set[str] = set()
        stack = [start]
        visited.add(start)
        while stack:
            node = stack.pop()
            comp.add(node)
            for nb in adj[node]:
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        if len(comp) > len(best):
            best = comp
    return best


def compute_year_lcc(games_df: pd.DataFrame, min_games: int) -> tuple[set[str], set[str], pd.Series]:
    """Return (active_players, lcc_players, game_in_lcc_mask) for a year's clean games."""
    counts = pd.concat([games_df["black_player"], games_df["white_player"]]).value_counts()
    active = set(counts[counts >= min_games].index)
    both_active = games_df["black_player"].isin(active) & games_df["white_player"].isin(active)
    sub = games_df.loc[both_active]
    edges = list(zip(sub["black_player"], sub["white_player"]))
    lcc = largest_connected_component(active, edges)
    in_lcc = games_df["black_player"].isin(lcc) & games_df["white_player"].isin(lcc)
    return active, lcc, in_lcc


def load_and_audit_metadata(
    raw_dir: Path, interim_dir: Path, tables_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load PAGE metadata + tournament annotations, audit exclusions, networks, and composition."""
    meta = pd.read_csv(raw_dir / "metadata.csv", keep_default_na=False, low_memory=False)
    tour = pd.read_csv(raw_dir / "tournament_annotation_v5.csv", keep_default_na=False, low_memory=False)
    assert len(meta) == len(tour), f"Row mismatch: metadata={len(meta)} vs tournament={len(tour)}"
    assert (meta["event"].str.strip() == tour["event"].str.strip()).all(), "Event misalignment"
    assert (meta["round"].str.strip() == tour["round"].str.strip()).all(), "Round misalignment"

    for col in ("year", "month", "day", "gameid", "length", "rule", "is_resign", "winner"):
        meta[col] = pd.to_numeric(meta[col], errors="coerce")
    for col in ("komi", "score", "black_age", "white_age", "black_gender", "white_gender"):
        meta[col] = pd.to_numeric(meta[col], errors="coerce")
    for col in TOUR_FLAGS:
        tour[col] = pd.to_numeric(tour[col], errors="coerce").fillna(0).astype(int)

    in_window = meta["year"].between(2010, 2021)
    games = meta.loc[in_window].copy().reset_index(drop=True)
    tw = tour.loc[in_window].copy().reset_index(drop=True)
    assert len(games) == 54431, f"Expected 54,431 games in 2010-2021, got {len(games)}"
    assert games["gameid"].is_unique, "Duplicate gameid in 2010-2021"
    assert games["black_player"].ne(games["white_player"]).all(), "Self-play row found"

    games["event_category"] = tw["event_category"]
    for col in TOUR_FLAGS:
        games[col] = tw[col]

    games["date"] = pd.to_datetime(games[["year", "month", "day"]]).dt.strftime("%Y-%m-%d")
    games["quarter"] = pd.PeriodIndex(games["date"], freq="Q").astype(str)
    games["rule_komi"] = [
        f"rule{int(r)}_komi{float(k):g}" if pd.notna(r) and pd.notna(k) else "missing"
        for r, k in zip(games["rule"], games["komi"])
    ]
    games["same_nation"] = (games["black_nation"] == games["white_nation"]).astype(int)

    # Explicit exclusion flags
    games["flag_missing_winner"] = ~games["winner"].isin([0, 1])
    games["flag_handicap"] = games["komi"].le(0).fillna(True)
    games["flag_abnormal_ending"] = games["length"].lt(10).fillna(True) | (
        games["is_resign"].eq(0) & games["score"].isna()
    )
    games["flag_missing_komi_rule"] = games["komi"].isna() | games["rule"].isna()
    games["flag_exact_duplicate"] = games.duplicated(
        subset=["year", "month", "day", "black_player", "white_player", "length", "winner", "score"],
        keep="first",
    )
    games["flag_same_day_rematch"] = games.duplicated(
        subset=["year", "month", "day", "black_player", "white_player"],
        keep=False,
    )
    games["clean_game"] = ~(
        games["flag_missing_winner"]
        | games["flag_handicap"]
        | games["flag_abnormal_ending"]
        | games["flag_missing_komi_rule"]
        | games["flag_exact_duplicate"]
    )
    games["black_won"] = np.where(games["winner"].isin([0, 1]), (games["winner"] == 0).astype(int), -1)
    assert games.loc[games["clean_game"], "black_won"].isin([0, 1]).all()

    # Sample audit table (yearly + ALL)
    audit_rows: list[dict] = []
    for label, sub in [(str(y), games.loc[games["year"] == y]) for y in YEARS] + [("ALL", games)]:
        clean_sub = sub.loc[sub["clean_game"]]
        c_star_mask = clean_sub["rule"].eq(C_STAR_RULE) & clean_sub["komi"].eq(C_STAR_KOMI)
        r1_k75 = clean_sub["rule"].eq(1) & clean_sub["komi"].eq(7.5)
        r1_k80 = clean_sub["rule"].eq(1) & clean_sub["komi"].eq(8.0)
        audit_rows.append(
            {
                "period": label,
                "raw_games": int(len(sub)),
                "flag_missing_winner": int(sub["flag_missing_winner"].sum()),
                "flag_handicap": int(sub["flag_handicap"].sum()),
                "flag_abnormal_ending": int(sub["flag_abnormal_ending"].sum()),
                "flag_missing_komi_rule": int(sub["flag_missing_komi_rule"].sum()),
                "flag_exact_duplicate": int(sub["flag_exact_duplicate"].sum()),
                "flag_same_day_rematch": int(sub["flag_same_day_rematch"].sum()),
                "clean_games": int(len(clean_sub)),
                "excluded_games": int(len(sub) - len(clean_sub)),
                "c_star_games": int(c_star_mask.sum()),
                "c_star_share": float(c_star_mask.mean()) if len(clean_sub) else np.nan,
                "rule1_komi75_games": int(r1_k75.sum()),
                "rule1_komi80_games": int(r1_k80.sum()),
                "other_rule_komi_games": int((~c_star_mask & ~r1_k75 & ~r1_k80).sum()),
            }
        )
    audit_df = pd.DataFrame(audit_rows)

    # Network & bridge audit across k in {5, 3, 10}
    net_rows: list[dict] = []
    lcc_sets: dict[tuple[int, int], set[str]] = {}
    for k in (5, 3, 10):
        in_bt_col = np.zeros(len(games), dtype=bool)
        for y in YEARS:
            mask_y = games["year"].eq(y) & games["clean_game"]
            sub_y = games.loc[mask_y]
            active, lcc, in_lcc = compute_year_lcc(sub_y, k)
            lcc_sets[(k, y)] = lcc
            in_bt_col[sub_y.index[in_lcc]] = True

            lcc_games = sub_y.loc[in_lcc]
            c_star_lcc = lcc_games["rule"].eq(C_STAR_RULE) & lcc_games["komi"].eq(C_STAR_KOMI)
            row = {
                "year": y,
                "min_games": k,
                "clean_games": int(len(sub_y)),
                "active_players": int(len(active)),
                "lcc_players": int(len(lcc)),
                "non_lcc_active_players": int(len(active) - len(lcc)),
                "lcc_games": int(len(lcc_games)),
                "c_star_share_in_lcc": float(c_star_lcc.mean()) if len(lcc_games) else np.nan,
                "cross_nation_games_lcc": np.nan,
                "cross_nation_share_lcc": np.nan,
                "bridge_players_lcc": np.nan,
                "intl_games_lcc": np.nan,
                "lcc_players_no_intl": np.nan,
            }
            if k == 5:
                cross = lcc_games["black_nation"] != lcc_games["white_nation"]
                cross_df = lcc_games.loc[cross]
                bridge_players = set(cross_df["black_player"]).union(cross_df["white_player"])
                non_intl = lcc_games.loc[lcc_games["international"] == 0]
                no_intl_lcc = largest_connected_component(
                    lcc, list(zip(non_intl["black_player"], non_intl["white_player"]))
                )
                row.update(
                    {
                        "cross_nation_games_lcc": int(cross.sum()),
                        "cross_nation_share_lcc": float(cross.mean()) if len(lcc_games) else np.nan,
                        "bridge_players_lcc": int(len(bridge_players)),
                        "intl_games_lcc": int(lcc_games["international"].sum()),
                        "lcc_players_no_intl": int(len(no_intl_lcc)),
                    }
                )
                for nat in NATIONS:
                    nat_active = set(
                        sub_y.loc[sub_y["black_nation"] == nat, "black_player"]
                    ).union(sub_y.loc[sub_y["white_nation"] == nat, "white_player"])
                    nat_active = nat_active & active
                    nat_games = lcc_games.loc[
                        (lcc_games["black_nation"] == nat) & (lcc_games["white_nation"] == nat)
                    ]
                    nat_lcc = largest_connected_component(
                        nat_active, list(zip(nat_games["black_player"], nat_games["white_player"]))
                    )
                    row[f"{nat}_active"] = int(len(nat_active))
                    row[f"{nat}_within_lcc"] = int(len(nat_lcc))
            else:
                for nat in NATIONS:
                    row[f"{nat}_active"] = np.nan
                    row[f"{nat}_within_lcc"] = np.nan
            net_rows.append(row)

        col_name = "in_bt_main_5" if k == 5 else f"in_bt_{k}"
        games[col_name] = in_bt_col.astype(int)

    net_df = pd.DataFrame(net_rows)

    # Annual player & game composition table (k=5 active and LCC)
    roster = pd.read_csv(interim_dir / "page_player_roster_2010_2021.csv").set_index("page_player")
    comp_rows: list[dict] = []
    for y in YEARS:
        sub_y = games.loc[games["year"].eq(y) & games["clean_game"]]
        sides_y = pd.concat(
            [
                sub_y[["gameid", "black_player", "black_age", "black_nation"]].rename(
                    columns={"black_player": "page_player", "black_age": "age", "black_nation": "nation"}
                ),
                sub_y[["gameid", "white_player", "white_age", "white_nation"]].rename(
                    columns={"white_player": "page_player", "white_age": "age", "white_nation": "nation"}
                ),
            ],
            ignore_index=True,
        )
        p_stats = sides_y.groupby("page_player").agg(
            games=("gameid", "size"),
            age=("age", "mean"),
            nation=("nation", "first"),
        )
        p_stats = p_stats.loc[p_stats["games"] >= 5].join(roster[["first_page_year"]], how="left")
        assert p_stats["first_page_year"].notna().all(), f"Missing roster entry in {y}"
        lcc_set = lcc_sets[(5, y)]
        p_lcc = p_stats.loc[p_stats.index.isin(lcc_set)]
        lcc_games = sub_y.loc[sub_y["in_bt_main_5"] == 1]

        comp_row = {
            "year": y,
            "active_players_5": int(len(p_stats)),
            "lcc_players_5": int(len(p_lcc)),
            "lcc_games_5": int(len(lcc_games)),
            "games_mean_lcc": float(p_lcc["games"].mean()),
            "games_p25_lcc": float(p_lcc["games"].quantile(0.25)),
            "games_median_lcc": float(p_lcc["games"].median()),
            "games_p75_lcc": float(p_lcc["games"].quantile(0.75)),
            "games_p90_lcc": float(p_lcc["games"].quantile(0.90)),
            "age_mean_lcc": float(p_lcc["age"].mean()),
            "age_median_lcc": float(p_lcc["age"].median()),
            "age_missing_rate_lcc": float(p_lcc["age"].isna().mean()),
            "share_first_page_ge_2014": float((p_lcc["first_page_year"] >= 2014).mean()),
            "share_first_page_ge_2017": float((p_lcc["first_page_year"] >= 2017).mean()),
            "share_international_games": float(lcc_games["international"].mean()),
            "share_league_games": float(lcc_games["league"].mean()),
            "share_championship_games": float(lcc_games["championship"].mean()),
            "share_world_toptier_games": float(lcc_games["world_toptier"].mean()),
        }
        for nat in NATIONS:
            comp_row[f"share_players_{nat}"] = float((p_lcc["nation"] == nat).mean())
        comp_rows.append(comp_row)
    comp_df = pd.DataFrame(comp_rows)

    tables_dir.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(tables_dir / "page_sample_audit_2010_2021.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    net_df.to_csv(tables_dir / "page_annual_network_audit_2010_2021.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    comp_df.to_csv(tables_dir / "page_annual_composition_2010_2021.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    return games, audit_df, net_df


def detect_winrate_mode(store: pd.HDFStore) -> tuple[str | None, str | None, float]:
    """Inspect ingame_statistics.h5 schema and detect whether a winrate loss column is available."""
    sample = store.select("data", stop=20)
    print("HDF5 'data' columns and dtypes:")
    for col, dtype in sample.dtypes.items():
        print(f"  - {col}: {dtype}")
    for cand in ("lostwinrate", "lost_winrate", "winrate_loss"):
        if cand in sample.columns:
            # Verify sign convention against lostscore: positive lostscore means mover gained.
            corr = sample[cand].corr(sample["lostscore"])
            print(f"Detected winrate loss column '{cand}' (sample corr with lostscore = {corr:.4f})")
            scale = 100.0 if sample[cand].abs().max() <= 1.0 else 1.0
            return "loss_col", cand, scale
    if "winrate" in sample.columns:
        wr = sample["winrate"]
        print(f"Detected 'winrate' column (min={wr.min():.4f}, max={wr.max():.4f}); skipping derived diff without explicit spec.")
    return None, None, 1.0


def build_player_game_decisions(
    games: pd.DataFrame,
    raw_dir: Path,
    processed_dir: Path,
    tables_dir: Path,
) -> pd.DataFrame:
    """Aggregate move-level KataGo score loss across 6 stages and verify split-sample support."""
    games_idx = games.set_index("gameid").sort_index()
    max_gid = int(games_idx.index.max())
    game_id_set = set(games_idx.index.tolist())

    # Vectorized accumulators indexed by [gameid, color] where color: 0=black, 1=white
    stage_moves = {name: np.zeros((max_gid + 1, 2), dtype=np.int64) for name, _, _ in STAGES}
    stage_loss_sum = {name: np.zeros((max_gid + 1, 2), dtype=np.float64) for name, _, _ in STAGES}
    stage_blunder5 = {name: np.zeros((max_gid + 1, 2), dtype=np.int64) for name, _, _ in STAGES}

    with pd.HDFStore(raw_dir / "ingame_statistics.h5", mode="r") as store:
        wr_mode, wr_col, wr_scale = detect_winrate_mode(store)
        cols = ["gameid", "move", "lostscore"] + ([wr_col] if wr_mode == "loss_col" and wr_col else [])
        stage_wr_sum = (
            {name: np.zeros((max_gid + 1, 2), dtype=np.float64) for name, _, _ in STAGES}
            if wr_mode == "loss_col"
            else None
        )
        for chunk in store.select("data", columns=cols, chunksize=500_000):
            use = chunk["gameid"].isin(game_id_set)
            if not use.any():
                continue
            sub = chunk.loc[use]
            gids = sub["gameid"].to_numpy(dtype=np.int64)
            mv = sub["move"].to_numpy(dtype=np.int64)
            loss = -sub["lostscore"].to_numpy(dtype=np.float64)
            assert np.isfinite(loss).all(), "Non-finite lostscore encountered"
            color = (mv + 1) % 2  # Odd move -> black (0); even move -> white (1)
            blunder = (loss >= 5.0).astype(np.int64)
            wr_loss = (-sub[wr_col].to_numpy(dtype=np.float64) * wr_scale) if stage_wr_sum is not None else None

            for name, lo, hi in STAGES:
                mask = mv >= lo if hi is None else (mv >= lo) & (mv <= hi)
                if not mask.any():
                    continue
                idx = (gids[mask], color[mask])
                np.add.at(stage_moves[name], idx, 1)
                np.add.at(stage_loss_sum[name], idx, loss[mask])
                np.add.at(stage_blunder5[name], idx, blunder[mask])
                if stage_wr_sum is not None and wr_loss is not None:
                    np.add.at(stage_wr_sum[name], idx, wr_loss[mask])

    # Exact move-count identities for every game in 2010-2021
    gids_sorted = games_idx.index.to_numpy()
    lengths = games_idx["length"].to_numpy()
    for name, lo, hi in STAGES:
        if hi is None:
            avail = np.clip(lengths - lo + 1, 0, None)
        else:
            avail = np.clip(lengths - (lo - 1), 0, hi - lo + 1)
        if lo % 2 == 1:
            exp_black = (avail + 1) // 2
            exp_white = avail // 2
        else:
            exp_black = avail // 2
            exp_white = (avail + 1) // 2
        actual = stage_moves[name][gids_sorted]
        assert np.array_equal(actual[:, 0], exp_black), f"Black move count mismatch in stage {name}"
        assert np.array_equal(actual[:, 1], exp_white), f"White move count mismatch in stage {name}"
    print("PASS exact move-count identities across all 6 stages and 54,431 games")

    # Build 2-row-per-game player-game table
    base_cols = [
        "gameid", "year", "month", "date", "quarter", "length",
        "event", "event_category", "league", "international", "clean_game", "in_bt_main_5",
    ]
    black_df = games[base_cols].copy()
    black_df["page_player"] = games["black_player"]
    black_df["opponent"] = games["white_player"]
    black_df["color"] = "black"
    black_df["color_idx"] = 0

    white_df = games[base_cols].copy()
    white_df["page_player"] = games["white_player"]
    white_df["opponent"] = games["black_player"]
    white_df["color"] = "white"
    white_df["color_idx"] = 1

    pg = pd.concat([black_df, white_df], ignore_index=True).sort_values(["date", "gameid", "color_idx"]).reset_index(drop=True)
    pg["reached_120"] = (pg["length"] >= 120).astype(int)

    pg_gids = pg["gameid"].to_numpy()
    pg_cidx = pg["color_idx"].to_numpy()
    for name, _, _ in STAGES:
        mv_cnt = stage_moves[name][pg_gids, pg_cidx]
        ls_sum = stage_loss_sum[name][pg_gids, pg_cidx]
        bl_cnt = stage_blunder5[name][pg_gids, pg_cidx]
        pg[f"{name}_moves"] = mv_cnt
        pg[f"{name}_mean_loss"] = np.divide(ls_sum, mv_cnt, out=np.full(len(pg), np.nan), where=mv_cnt > 0)
        pg[f"{name}_blunder5_rate"] = np.divide(bl_cnt, mv_cnt, out=np.full(len(pg), np.nan), where=mv_cnt > 0)
        if stage_wr_sum is not None:
            wr_s = stage_wr_sum[name][pg_gids, pg_cidx]
            pg[f"{name}_mean_wr_loss"] = np.divide(wr_s, mv_cnt, out=np.full(len(pg), np.nan), where=mv_cnt > 0)

    pg = pg.drop(columns=["color_idx"])

    # Consistency check against existing processed quarterly tables
    active_q = pd.read_csv(processed_dir / "page_quarterly_activity_2010_2021.csv").query("active")
    keys_q = ["quarter", "page_player"]
    pg_active = pg.merge(active_q[keys_q], on=keys_q, validate="many_to_one")

    full_q = pd.read_csv(processed_dir / "page_player_quarter_full_game_loss.csv")
    rebuilt_full = (
        pg_active.groupby(keys_q, as_index=False)
        .agg(valid_games=("gameid", "size"), valid_moves=("full_moves", "sum"), mean_loss_per_move=("full_mean_loss", "mean"))
        .sort_values(keys_q)
        .reset_index(drop=True)
    )
    full_q_sorted = full_q.sort_values(keys_q).reset_index(drop=True)
    assert rebuilt_full[keys_q].equals(full_q_sorted[keys_q])
    assert rebuilt_full["valid_games"].astype(np.int64).equals(full_q_sorted["valid_games"].astype(np.int64))
    assert rebuilt_full["valid_moves"].astype(np.int64).equals(full_q_sorted["valid_moves"].astype(np.int64))
    np.testing.assert_allclose(rebuilt_full["mean_loss_per_move"], full_q_sorted["mean_loss_per_move"], atol=1e-6, rtol=0)
    print("PASS consistency check vs page_player_quarter_full_game_loss.csv")

    om_q = pd.read_csv(processed_dir / "page_player_quarter_move_loss_2010_2021.csv")
    for stage in ("opening", "middle"):
        sub_om = om_q.loc[om_q["stage"] == stage].sort_values(keys_q).reset_index(drop=True)
        valid_pg = pg_active.loc[pg_active[f"{stage}_moves"] > 0]
        agg_om = valid_pg.groupby(keys_q, as_index=False).agg(
            valid_games=("gameid", "size"),
            valid_moves=(f"{stage}_moves", "sum"),
            mean_loss_per_move=(f"{stage}_mean_loss", "mean"),
        )
        merged = sub_om[keys_q].merge(agg_om, on=keys_q, how="left")
        merged["valid_games"] = merged["valid_games"].fillna(0).astype(np.int64)
        merged["valid_moves"] = merged["valid_moves"].fillna(0).astype(np.int64)
        assert merged["valid_games"].astype(np.int64).equals(sub_om["valid_games"].astype(np.int64))
        assert merged["valid_moves"].astype(np.int64).equals(sub_om["valid_moves"].astype(np.int64))
        np.testing.assert_allclose(
            merged["mean_loss_per_move"].to_numpy(),
            sub_om["mean_loss_per_move"].to_numpy(),
            atol=1e-6,
            rtol=0,
            equal_nan=True,
        )
    print("PASS consistency check vs page_player_quarter_move_loss_2010_2021.csv")

    # Split-sample support table (12 years x 6 stages)
    support_rows: list[dict] = []
    clean_pg = pg.loc[pg["clean_game"] == 1].copy()
    clean_pg["half_year"] = np.where(clean_pg["month"] <= 6, "H1", "H2")
    for y in YEARS:
        py = clean_pg.loc[clean_pg["year"] == y]
        counts_y = py.groupby("page_player").size()
        active_set = set(counts_y[counts_y >= 5].index)
        bt_lcc_set = set(py.loc[py["in_bt_main_5"] == 1, "page_player"].unique())
        py_act = py.loc[py["page_player"].isin(active_set)]
        n_active = len(active_set)
        n_bt_lcc = len(bt_lcc_set)

        for name, lo, _ in STAGES:
            valid_sub = py_act.loc[py_act[f"{name}_moves"] > 0]
            p_counts = valid_sub.groupby("page_player").agg(
                valid_games=("gameid", "size"),
                valid_moves=(f"{name}_moves", "sum"),
                distinct_events=("event", "nunique"),
                n_halves=("half_year", "nunique"),
            )
            ge1 = set(p_counts.index)
            ge2 = set(p_counts.index[p_counts["valid_games"] >= 2])
            ge2_events = int((p_counts["distinct_events"] >= 2).sum())
            ge2_halves = int(((p_counts["valid_games"] >= 2) & (p_counts["n_halves"] == 2)).sum())
            stage_reach_rate = float(
                (py_act.drop_duplicates("gameid")["length"] >= lo).mean()
            ) if len(py_act) else np.nan
            support_rows.append(
                {
                    "year": y,
                    "stage": name,
                    "active_players_5": n_active,
                    "bt_lcc_players_5": n_bt_lcc,
                    "players_ge1_valid": int(len(ge1)),
                    "players_ge2_valid": int(len(ge2)),
                    "share_active_ge2_valid": float(len(ge2) / n_active) if n_active else np.nan,
                    "overlap_bt_lcc_and_ge2": int(len(bt_lcc_set & ge2)),
                    "players_ge2_distinct_events": ge2_events,
                    "players_ge2_h1_and_h2": ge2_halves,
                    "stage_game_reach_rate": stage_reach_rate,
                    "mean_valid_games_active": float(p_counts["valid_games"].reindex(active_set, fill_value=0).mean()),
                    "median_valid_games_active": float(p_counts["valid_games"].reindex(active_set, fill_value=0).median()),
                    "total_valid_player_games": int(p_counts["valid_games"].sum()),
                    "total_valid_moves": int(p_counts["valid_moves"].sum()),
                }
            )
    support_df = pd.DataFrame(support_rows)
    support_df.to_csv(tables_dir / "page_split_sample_support_2010_2021.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    return pg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw/go_pro/PAGE")
    parser.add_argument("--interim-dir", type=Path, default=ROOT / "data/interim/go_pro")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed/go_pro")
    parser.add_argument("--tables-dir", type=Path, default=ROOT / "tables")
    parser.add_argument("--metadata-only", action="store_true", help="Skip ingame_statistics.h5 for dry-run checks")
    args = parser.parse_args()

    games, audit_df, net_df = load_and_audit_metadata(args.raw_dir, args.interim_dir, args.tables_dir)

    master_cols = [
        "gameid", "year", "month", "day", "date", "quarter",
        "black_player", "white_player", "black_won", "komi", "rule", "rule_komi",
        "is_resign", "score", "length",
        "black_age", "white_age", "black_gender", "white_gender",
        "black_nation", "white_nation", "same_nation",
        "event", "event_category", "round", *TOUR_FLAGS,
        "flag_same_day_rematch", "clean_game", "in_bt_main_5", "in_bt_3", "in_bt_10",
    ]
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    games_out = games[master_cols].copy()
    games_out["clean_game"] = games_out["clean_game"].astype(int)
    games_out["flag_same_day_rematch"] = games_out["flag_same_day_rematch"].astype(int)
    games_out.to_csv(args.processed_dir / "page_game_master_2010_2021.csv", index=False, encoding="utf-8-sig")

    all_row = audit_df.loc[audit_df["period"] == "ALL"].iloc[0]
    print(
        f"Audit complete: raw={all_row['raw_games']}, clean={all_row['clean_games']}, "
        f"excluded={all_row['excluded_games']}, c_star_share={all_row['c_star_share']:.4f}"
    )
    k5 = net_df.loc[net_df["min_games"] == 5]
    print(f"Network k=5 LCC coverage min/max: {k5['lcc_players'].min()}/{k5['active_players'].min()} to {k5['lcc_players'].max()}/{k5['active_players'].max()}")

    if args.metadata_only:
        print("Skipped ingame_statistics.h5 (--metadata-only)")
        return 0

    pg = build_player_game_decisions(games_out, args.raw_dir, args.processed_dir, args.tables_dir)
    pg.to_csv(args.processed_dir / "page_player_game_decisions_2010_2021.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    print(f"PASS Phase 1A complete: {len(games_out)} games, {len(pg)} player-game rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
