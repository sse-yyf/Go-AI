"""Read schedules and identifiers only. No ranks, scores, decisions or model outputs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import duckdb


folder = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("data", type=Path)
parser.add_argument("--freeze", action="store_true")
args = parser.parse_args()
source = args.data.resolve()
league = source / "raw/mleague/database.duckdb"
census = source / "derived/tenhou_census"
annual = [census / f"games_{y}.parquet" for y in range(2009, 2026)]
seats = [p.with_name("player_" + p.name) for p in annual]


def hashes():
    files = {}
    for path in [league, *annual, *seats]:
        with path.open("rb") as f:
            files[path.relative_to(source).as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    return files


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


manifest = folder / "sources.json"
print(sys.version, "duckdb", duckdb.__version__)
if args.freeze:
    save(manifest, hashes())
    sys.exit(0)
expected = json.loads(manifest.read_text())
if hashes() != expected:
    raise ValueError("Source file changed")


def query(db, sql):
    cursor = db.execute(sql)
    names = [col[0] for col in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


with duckdb.connect(str(league), read_only=True, config={"enable_external_access": "false"}) as db:
    schedule = """
        WITH entries AS (
          SELECT l.start_year AS y, CAST(g.date AS DATE) AS d, g.id AS game, p.player_id AS i
          FROM game g JOIN season_stage s ON s.id=g.season_stage_id
          JOIN league_season l ON l.id=s.league_season_id
          LEFT JOIN game_player_result p ON p.game_id=g.id
          WHERE s.stage='regular'
        ) """
    assert not query(db, schedule + """
        SELECT game FROM entries GROUP BY game HAVING count(*)<>4 OR count(DISTINCT i)<>4""")
    seasons = query(db, schedule + """
        SELECT y, min(d)::VARCHAR AS first_day, max(d)::VARCHAR AS last_day,
               count(DISTINCT game) AS games, count(DISTINCT i) AS players
        FROM entries GROUP BY y ORDER BY y""")
    common = query(db, schedule + """, people AS (
        SELECT i, count(DISTINCT y) AS n FROM entries WHERE y BETWEEN 2018 AND 2025 GROUP BY i)
        SELECT count(*) AS players, count(*) FILTER (WHERE n=8) AS all_eight FROM people""")[0]

with duckdb.connect(config={"threads": 2, "memory_limit": "1GB"}) as db:
    db.read_parquet([str(p) for p in annual]).project(
        "log_id, year, start_time, num_players, is_tonpu, is_phoenix"
    ).create_view("games")
    db.read_parquet([str(p) for p in seats]).project(
        "log_id, year, start_time, seat, player_name"
    ).create_view("appearances")
    years = query(db, """
        SELECT year, min(start_time) AS first_time, max(start_time) AS last_time,
               count(*) AS games, count(DISTINCT log_id) AS distinct_logs,
               count(*) FILTER (WHERE num_players=4 AND NOT is_tonpu AND is_phoenix) AS target
        FROM games GROUP BY year ORDER BY year""")
    assert all(r["games"] == r["distinct_logs"] == r["target"] for r in years)
    for yr in range(2009, 2026):
        mismatches = query(db, f"""
            WITH a AS (
                SELECT log_id, start_time, count(*) AS n, count(DISTINCT seat) AS k
                FROM appearances WHERE year={yr} GROUP BY log_id, start_time
            ), b AS (SELECT log_id, start_time FROM games WHERE year={yr})
            SELECT count(*) AS bad FROM a FULL JOIN b USING(log_id,start_time)
            WHERE a.log_id IS NULL OR b.log_id IS NULL OR n<>4 OR k<>4""")
        if mismatches[0]["bad"]:
            raise ValueError((yr, mismatches))
    # This is a feasibility illustration, not an inclusion rule for the study.
    db.execute("""
        CREATE TEMP VIEW named AS SELECT year, player_name AS i, start_time AS d
        FROM appearances WHERE length(trim(player_name))>0 AND lower(trim(player_name))<>'noname'""")
    db.execute("""
        CREATE TEMP TABLE early AS SELECT i FROM named
        WHERE d>='2018-07-01' AND d<'2019-07-01' GROUP BY i HAVING count(*)>=100""")
    initial = db.execute("SELECT count(*) FROM early").fetchone()[0]
    counts = query(db, """
        WITH a AS (SELECT year, i, count(*) AS n FROM named GROUP BY year,i)
        SELECT year, count(*) AS names, count(*) FILTER(WHERE n>=50) AS at_least_50,
               count(early.i) AS early_seen, count(early.i) FILTER(WHERE n>=50) AS early_50
        FROM a LEFT JOIN early USING(i) WHERE year BETWEEN 2020 AND 2024 GROUP BY year ORDER BY year""")

if hashes() != expected:
    raise ValueError("Source file changed during checks")
print("Verified 35 source hashes, regular-season entries and annual log and seat keys")
report = dict(regular=seasons, league_2018_to_2025=common, phoenix=years,
              names_100_games_2018Q3_to_2019Q2=initial, illustration=counts)
save(folder / "frame.json", report)
print(common, initial, counts)
