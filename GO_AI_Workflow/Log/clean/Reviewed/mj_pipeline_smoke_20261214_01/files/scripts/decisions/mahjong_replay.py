"""Stage 3. Sample whole games, replay in bounded workers and audit the observation set."""
from __future__ import annotations

from collections import Counter
import concurrent.futures
import contextlib
import multiprocessing
import sqlite3

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.decisions import mj_replay
from scripts.workflow import mj_runtime as rt

BASE = [("platform", pa.string()), ("year", pa.int16()), ("game_id", pa.string()),
        ("player_id", pa.string()), ("inclusion_probability", pa.float64())]
FAIL = pa.schema([("game_id", pa.string()), ("problem", pa.string())])
SAMPLE = pa.schema([("game_id", pa.string()), ("players", pa.list_(pa.string(), 4)),
                    ("selected_by", pa.int8()), ("inclusion_probability", pa.float64()),
                    ("prefix_test", pa.bool_())])


def draw(panel_path, name, year, args):
    data = rt.read_games(panel_path)
    ids = data["game_id"][:, 0]
    players = data["player_id"]
    n = len(ids)
    if name == "mleague":
        hits, prob = np.full(n, 4), np.ones(n)
    else:
        rng = np.random.default_rng(rt.seed_for(args.seed, "games", year))
        hits = np.zeros(n, dtype=int)
        # Each account draws an independent uniform sample without replacement.
        # Keep the union including all four seats, use the probability of that union.
        order = np.argsort(players.ravel(), kind="stable")
        names = players.ravel()[order]
        cuts = np.flatnonzero(names[1:] != names[:-1])+1
        miss = np.ones(n, dtype=float)
        for group in np.split(order, cuts):
            idx = group//4
            k = min(args.per_player, len(idx))
            hits[rng.choice(idx, size=k, replace=False)] += 1
            miss[idx] *= 1-k/len(idx)
        prob = 1-miss
    chosen = np.flatnonzero(hits)
    rng = np.random.default_rng(rt.seed_for(args.seed, "prefix", name, year))
    # At least one check per annual sample even in the smallest pilot.
    tests = set(rng.choice(chosen, size=max(1, int(np.ceil(len(chosen)/args.prefix_every))), replace=False))
    return sorted([dict(game_id=ids[i], players=players[i].tolist(), selected_by=int(hits[i]),
                        inclusion_probability=float(prob[i]), prefix_test=i in tests)
                   for i in chosen], key=lambda x: x["game_id"])


def payloads(local, name, year, entries):
    if name == "mleague":
        yield from mj_replay.iter_mleague(local, year, {s["game_id"] for s in entries})
        return
    with contextlib.closing(sqlite3.connect(local.as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        for s in entries:
            gid = s["game_id"]
            row = db.execute("SELECT log FROM logs WHERE id=?", (gid,)).fetchone()
            if row is None:
                raise KeyError(gid)
            yield gid, row[0]


def replay(job):
    name, gid, payload, test = job
    fn = mj_replay.replay_tenhou if name == "tenhou" else mj_replay.replay_mleague
    try:
        rows = fn(payload, test)
    except ValueError as exc:
        # A failed prefix check is a pipeline failure, never an ordinary exclusion.
        if "prefix" in str(exc).lower() or "leak" in str(exc).lower():
            raise
        return gid, [], str(exc)[:240]
    return gid, rows, "" if rows else "empty_replay"


def chunk(folder, inputs, entries, local, name, year, pool):
    selected = {s["game_id"]: s for s in entries}
    requests = ((name, gid, payload, selected[gid]["prefix_test"])
                for gid, payload in payloads(local, name, year, entries))
    results = pool.map(replay, requests, chunksize=1) if pool else map(replay, requests)
    counts, seen = Counter(), set()
    schema = pa.schema(BASE + list(mj_replay.SCHEMA))
    tags = [c for c in schema.names if c.startswith("opp_")]
    with rt.Sink(folder/"decisions.parquet", schema) as out, rt.Sink(folder/"issues.parquet", FAIL) as bad:
        for gid, rows, issue in results:
            if gid in seen:
                raise ValueError(f"Duplicated replay {gid}")
            seen.add(gid)
            s = selected[gid]
            if issue:
                bad.extend([dict(game_id=gid, problem=issue)])
                counts["excluded"] += 1
                continue
            if s["prefix_test"] and not any(r["prefix_checked"] for r in rows):
                raise ValueError(f"Missing prefix audit for {gid}")
            counts["checked_games"] += int(s["prefix_test"])
            counts["replayed"] += 1
            for r in rows:
                if r["seat"] not in range(4):
                    raise ValueError(f"Seat out of range {gid}")
                r.update(platform=name, year=year, game_id=gid, player_id=s["players"][r["seat"]],
                         inclusion_probability=s["inclusion_probability"])
                counts.update(t for t in tags if r[t])
                counts["verified_hands"] += int(bool(r.get("hand_verified")))
            out.extend(rows)
    if seen != set(selected):
        raise ValueError(f"Missing games in raw source ({len(selected)-len(seen)})")
    counts.update(selected=len(seen), decision_rows=out.count)
    rt.complete(folder, inputs, ["decisions.parquet", "issues.parquet"], **counts)
    return counts


def annual(args, name, year, build, pool):
    path, upstream = rt.panel(args.run_dir, name, year)
    source, raw = rt.entry(args, name, year)
    if raw != upstream["inputs"]["raw"]:
        raise ValueError("Stage 1 and stage 3 source mismatch")
    root = args.run_dir/"data/processed"/rt.SAMPLES[name]/"replay"/str(year)
    common = dict(platform=name, year=year, build=build, panel=rt.digest(upstream))
    cached = rt.check(root/"sample", common)
    if cached:
        entries = pq.ParquetFile(root/"sample/games.parquet").read().to_pylist()
    else:
        entries = draw(path, name, year, args)
        with rt.Sink(root/"sample/games.parquet", SAMPLE) as out:
            out.extend(entries)
        rt.complete(root/"sample", common, ["games.parquet"], games=len(entries))
    print(name, year, "whole games selected", len(entries))
    counts = Counter()
    with contextlib.ExitStack() as stack:
        local = None
        for start in range(0, len(entries), args.chunk):
            batch = entries[start:start+args.chunk]
            folder = root/f"part_{start:07d}"
            inputs = dict(**common, sample=rt.digest(batch))
            done = rt.check(folder, inputs)
            if done:
                counts.update(done["stats"])
            else:
                if local is None:
                    local = stack.enter_context(rt.database(args, source, raw))
                counts.update(chunk(folder, inputs, batch, local, name, year, pool))
            print(name, year, "progress", counts["selected"], "/", len(entries), "issues", counts["excluded"])
    return dict(platform=name, year=year, source_games=upstream["stats"]["kept"],
                excluded=counts["excluded"], **{k: v for k, v in counts.items() if k != "excluded"})


def main(args):
    if not 0 <= args.max_loss <= 1:
        raise ValueError("--max-loss must be a fraction in [0,1]")
    build = rt.stamp([__file__, *sorted(rt.Path(__file__).parent.glob("mj_*.py"))],
                     ["duckdb", "numpy"], seed=args.seed, per_player=args.per_player,
                     chunk=args.chunk, prefix_every=args.prefix_every)
    with contextlib.ExitStack() as stack:
        pool = None
        if args.workers > 1:
            pool = stack.enter_context(concurrent.futures.ProcessPoolExecutor(
                max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")))
        report = [annual(args, name, year, build, pool)
                  for name, years in rt.windows(args) for year in years]
    rt.csv_table(args.run_dir/"tables"/f"replay_{rt.selection(args)}.csv", report)
    if any(not x.get("checked_games") or (x["platform"] == "mleague" and not x.get("verified_hands"))
           or x["excluded"]/x["selected"] > args.max_loss for x in report):
        raise RuntimeError("Inspect replay issues and verification counts before accepting outputs")


if __name__ == "__main__":
    p = rt.parser(__doc__, raw=True)
    p.add_argument("--workers", type=rt.pos, default=2)
    p.add_argument("--per-player", type=rt.pos, default=5, help="Draws per Tenhou account and year")
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--prefix-every", type=rt.pos, default=100, help="Check about one in N sampled games")
    p.add_argument("--chunk", type=rt.pos, default=128)
    p.add_argument("--max-loss", type=float, default=0, help="Stop after reporting any replay exclusions by default")
    rt.launch(main, p.parse_args())
