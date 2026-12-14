"""Stage 1. Build verified four-seat panels, game audits and sample-flow tables."""
from collections import Counter
import itertools
import json

import pyarrow as pa

from scripts.clean import mj_panel
from scripts.workflow import mj_runtime as rt

AUDIT = pa.schema([("game_id", pa.string()), ("reason", pa.string()), ("flags", pa.list_(pa.string()))])


def build(args, name, year, versions):
    source, raw = rt.entry(args, name, year)
    where = rt.panel_dir(args.run_dir, name, year)
    inputs = dict(platform=name, year=year, raw=raw, build=versions, limit=args.limit)
    cached = rt.check(where, inputs)
    if cached:
        print("Verified, skipping", name, year)
        return cached["stats"]
    reasons, warnings, ids = Counter(), Counter(), set()
    with rt.database(args, source, raw) as local, \
            rt.Sink(where/"panel.parquet", mj_panel.SCHEMA) as panel, \
            rt.Sink(where/"audit.parquet", AUDIT) as audit:
        stream = mj_panel.games(name, local, year)
        try:
            for gid, rows, reason, flags in itertools.islice(stream, args.limit):
                if (rows and gid in ids) or (reason == "ok") != bool(rows):
                    raise ValueError(f"Bad game key or status: {gid}")
                if rows:
                    ids.add(gid)
                    rows = sorted(rows, key=lambda x: x["seat"])
                    if [r["seat"] for r in rows] != [0, 1, 2, 3] or len({r["player_id"] for r in rows}) != 4:
                        raise ValueError(f"Invalid panel seats: {gid}")
                    if any(r["game_id"] != gid or r["platform"] != name or r["year"] != year for r in rows):
                        raise ValueError(f"Game key mismatch: {gid}")
                    panel.extend(rows)
                audit.extend([dict(game_id=gid, reason=reason, flags=list(flags))])
                reasons[reason] += 1
                warnings.update(set(flags))
                scanned = sum(reasons.values())
                if scanned % 5000 == 0:
                    print(name, year, "scanned", scanned, "kept", reasons["ok"])
        finally:
            stream.close()
    if not ids or len(ids) != reasons["ok"] or panel.count != 4*reasons["ok"] or audit.count != sum(reasons.values()):
        raise ValueError(f"Empty/inconsistent annual panel: {name} {year} {reasons}")
    stats = dict(scanned=audit.count, kept=reasons["ok"], reasons=dict(reasons), warnings=dict(warnings))
    print(name, year, stats)
    rt.complete(where, inputs, ["panel.parquet", "audit.parquet"], **stats)
    return stats


def main(args):
    coverage = rt.ROOT/"explorations/mahjong_sample_frame/frame.json"
    frame = json.loads(coverage.read_text(encoding="utf-8"))
    expected = {("tenhou", r["year"]): r["games"] for r in frame["phoenix"]}
    expected.update({("mleague",r["y"]):r["games"] for r in frame["regular"]})
    build_info = rt.stamp([__file__, mj_panel.__file__, coverage], ["duckdb", "lxml"])
    summary = []
    for name, years in rt.windows(args):
        for year in years:
            s = build(args, name, year, build_info)
            target = expected[name, year]
            gap = s["kept"]-target
            if gap and not args.limit:
                print("Check coverage versus prior schedule", name, year, "kept minus reference", gap)
            for key, tag in [("reasons", "exclusive"), ("warnings", "nonexclusive")]:
                for reason, count in sorted(s[key].items()):
                    summary.append(dict(platform=name, year=year, scanned=s["scanned"],
                                        schedule_games=target, difference_from_schedule=gap,
                                        limit=args.limit,
                                        kept=s["kept"], excluded=s["scanned"]-s["kept"],
                                        category=tag, reason=reason, games=count))
    rt.csv_table(args.run_dir/"tables"/f"sample_flow_{rt.selection(args)}.csv", summary)


if __name__ == "__main__":
    cli = rt.parser(__doc__, raw=True)
    cli.add_argument("--limit", type=rt.pos, help="Smoke test only. Use a separate run directory.")
    rt.launch(main, cli.parse_args())
