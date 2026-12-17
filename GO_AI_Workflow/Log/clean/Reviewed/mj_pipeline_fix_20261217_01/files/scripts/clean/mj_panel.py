"""Read one immutable annual database or league season, one table at a time.

Scores are in points. Seats run clockwise from the opening dealer, indexed from
zero. Tenhou source_seat retains the XML index. League games have a date and
day_game_number, with no imputed clock time. Rank ties remain in league data.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime
import gzip
from itertools import groupby
import math
from pathlib import Path
import sqlite3
from urllib.parse import unquote
import zlib

import duckdb
from lxml import etree
import pyarrow as pa


SCHEMA = pa.schema([
    ("platform", pa.string()), ("year", pa.int16()), ("game_id", pa.string()),
    ("start_time", pa.string()), ("day_game_number", pa.int32()),
    ("player_id", pa.string()), ("seat", pa.int8()), ("source_seat", pa.int8()),
    ("rank", pa.int8()), ("final_score", pa.int32()), ("score_tied", pa.bool_()),
    ("dan", pa.int32()), ("rate", pa.float64()), ("go_type", pa.int32()),
    ("owari_points", pa.float64()), ("team_id", pa.string()),
    ("league_points", pa.float64()), ("penalty_league_points", pa.float64()),
    ("joined_season_year", pa.int32()),
])
SEATS = range(4)


class Exclude(Exception):
    """A classified input problem, collected for the sample loss table."""


def _ints(event, key, size):
    fields = event.get(key, "").split(",")
    if len(fields) != size:
        raise Exclude("invalid_" + key)
    try:
        return list(map(int, fields))
    except ValueError as exc:
        raise Exclude("invalid_" + key) from exc


def _seat(event, key):
    raw = event.get(key)
    if raw not in ("0", "1", "2", "3"):
        raise Exclude("invalid_" + key)
    return int(raw)


def _covariates(un, key, flags):
    # Missing pregame covariates do not invalidate the other seats or results.
    fields = un.get(key, "").split(",")
    result = [None] * 4
    if len(fields) == 4:
        for i, raw in enumerate(fields):
            try:
                val = int(raw) if key == "dan" else float(raw)
            except ValueError:
                continue
            if (0 <= val < 2**31 if key == "dan" else math.isfinite(val)):
                result[i] = val
    if None in result:
        flags.add("missing_or_invalid_" + key)
    return result


def _settlement(tree, flags):
    """Replay score changes in hundreds. A second ron can reuse the first base."""
    first = None
    current = base = first_payer = None
    draw = False
    winners = set()
    declared = set()
    owari = None
    for event in tree.iter("INIT", "REACH", "AGARI", "RYUUKYOKU", "BYE"):
        tag = event.tag
        if tag == "BYE":
            flags.add("disconnect")
            continue
        if tag == "INIT":
            if owari is not None:
                raise Exclude("init_after_owari")
            initial = _ints(event, "ten", 4)
            seed = _ints(event, "seed", 6)
            if first is None:
                first = _seat(event, "oya")
                start = tree.find("TAIKYOKU")
                if start is not None and _seat(start, "oya") != first:
                    raise Exclude("opening_dealer_mismatch")
                if seed[:3] != [0, 0, 0] or initial != [250] * 4:
                    raise Exclude("invalid_opening")
            elif not (draw or winners):
                raise Exclude("unfinished_round")
            elif current != initial:
                raise Exclude("score_discontinuity")
            if seed[2] < 0 or sum(initial) + seed[2] * 10 != 1000:
                raise Exclude("deposit_mismatch")
            base = initial.copy()
            current = base
            draw = False
            winners.clear()
            declared.clear()
            continue
        if first is None:
            raise Exclude("missing_init")
        if tag == "REACH":
            if draw or winners or event.get("step") not in ("1", "2"):
                raise Exclude("invalid_reach")
            i = _seat(event, "who")
            if event.get("step") == "2":
                if i in declared:
                    raise Exclude("duplicate_reach_deposit")
                declared.add(i)
                base[i] -= 10
                if "ten" in event.attrib and _ints(event, "ten", 4) != base:
                    raise Exclude("reach_score_mismatch")
            continue
        if draw or (tag == "RYUUKYOKU" and winners):
            raise Exclude("conflicting_outcomes")
        if tag == "AGARI":
            winner = _seat(event, "who")
            payer = _seat(event, "fromWho")
            if winner in winners or len(winners) >= 2:
                raise Exclude("invalid_winners")
            if winners:
                if payer != first_payer or payer == winner or payer in winners:
                    raise Exclude("conflicting_outcomes")
                flags.add("double_ron")
            else:
                first_payer = payer
            winners.add(winner)
        else:
            draw = True
        sc = _ints(event, "sc", 8)
        if sc[::2] != current and sc[::2] != base:
            raise Exclude("sc_base_mismatch")
        if tag == "AGARI" and sc[2 * winner + 1] <= 0:
            raise Exclude("winner_not_credited")
        current = [v + delta for v, delta in zip(current, sc[1::2])]
        if "owari" in event.attrib:
            if owari is not None and owari != event.get("owari"):
                raise Exclude("conflicting_owari")
            owari = event.get("owari")
    if first is None or not (draw or winners):
        raise Exclude("unfinished_game")
    if not owari:
        raise Exclude("missing_owari")
    fields = owari.split(",")
    if len(fields) != 8:
        raise Exclude("invalid_owari")
    try:
        final = list(map(int, fields[::2]))
        points = list(map(float, fields[1::2]))
    except ValueError as exc:
        raise Exclude("invalid_owari") from exc
    if not all(map(math.isfinite, points)):
        raise Exclude("invalid_owari")
    if sum(final) != 1000 or any(not -(2**31) <= v * 100 < 2**31 for v in final):
        raise Exclude("invalid_score_total")
    # The leader receives any remaining riichi sticks after the final draw.
    order = sorted(SEATS, key=lambda i: (-current[i], (i - first) % 4))
    remainder = 1000 - sum(current)
    if draw and remainder > 0 and remainder == 1000 - sum(base):
        current[order[0]] += remainder
        flags.add("terminal_deposit")
    if current != final:
        raise Exclude("sc_owari_mismatch")
    if any(points[i] <= points[j] for i, j in zip(order, order[1:])):
        raise Exclude("owari_rank_mismatch")
    if not math.isclose(sum(points), 0, abs_tol=1e-6):
        flags.add("owari_points_nonzero_sum")
    if min(final) < 0:
        flags.add("negative_score")
    if len(set(final)) < 4:
        flags.add("score_tie")
    return first, order, final, points


def _tenhou_rows(record, year, duplicates, flags):
    log_id, timestamp, n_players, tonpu, processed, error, blob = record
    if processed != 1:
        flags.add("not_processed")
    if error != 0:
        flags.add("source_error_flag")
    if not isinstance(log_id, str) or not log_id.strip():
        raise Exclude("missing_game_id")
    if log_id in duplicates:
        raise Exclude("duplicate_game_id")
    if log_id.startswith("20090201"):
        raise Exclude("documented_sample_date")
    if not blob:
        raise Exclude("missing_blob")
    if processed != 1 or error != 0:
        raise Exclude("source_error_or_unprocessed")
    if n_players != 4 or tonpu != 0:
        raise Exclude("not_four_player_hanchan")
    try:
        start = datetime.fromisoformat(timestamp)
        if len(timestamp) < 16 or start.year != year or log_id[:4] != str(year):
            raise Exclude("invalid_game_time")
    except (TypeError, ValueError) as exc:
        raise Exclude("invalid_game_time") from exc
    if log_id[:8] != start.strftime("%Y%m%d"):
        flags.add("log_date_mismatch")
    try:
        xml = gzip.decompress(blob)
    except (OSError, EOFError, zlib.error, TypeError) as exc:
        raise Exclude("invalid_gzip") from exc
    try:
        tree = etree.fromstring(xml, parser=etree.XMLParser(
            no_network=True, resolve_entities=False, recover=False))
    except etree.XMLSyntaxError as exc:
        raise Exclude("invalid_xml") from exc
    if tree.tag != "mjloggm" or tree.getroottree().docinfo.doctype:
        raise Exclude("invalid_xml")
    go, un = tree.find("GO"), tree.find("UN")
    if (go is None or un is None or len(tree.findall("GO")) != 1
            or next(tree.iter("UN", "INIT")) is not un):
        raise Exclude("invalid_header")
    go_type = _ints(go, "type", 1)[0]
    if not 0 <= go_type < 2**31 or go_type & 0x10 or not go_type & 8:
        raise Exclude("game_type_mismatch")
    if go_type & 0xA0 != 0xA0:
        raise Exclude("not_phoenix")
    try:
        names = [unquote(un.get(f"n{i}", ""), errors="strict") for i in SEATS]
    except UnicodeError as exc:
        raise Exclude("invalid_name_encoding") from exc
    if any(name.strip().casefold() in ("", "noname", "no name") for name in names):
        raise Exclude("unidentified_player")
    if len(set(names)) != 4:
        raise Exclude("duplicate_player")
    dan = _covariates(un, "dan", flags)
    rate = _covariates(un, "rate", flags)
    first, order, scores, points = _settlement(tree, flags)
    return [
        dict(platform="tenhou", year=year, game_id=log_id, start_time=start.isoformat(),
             day_game_number=None, player_id=names[i], seat=(i - first) % 4, source_seat=i,
             rank=order.index(i) + 1, final_score=scores[i] * 100,
             score_tied=scores.count(scores[i]) > 1, dan=dan[i], rate=rate[i],
             go_type=go_type, owari_points=points[i], team_id=None,
             league_points=None, penalty_league_points=None, joined_season_year=None)
        for i in SEATS
    ]


def _tenhou(path, year):
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        duplicates = {row[0] for row in db.execute(
            "SELECT id FROM logs GROUP BY id HAVING count(*) > 1")}
        # Explicit columns cover years with and without the extra game_type.
        query = """SELECT id, date, num_players, is_tonpu, is_processed, was_error, log
                   FROM logs ORDER BY id"""
        for record in db.execute(query):
            flags = set()
            try:
                rows = _tenhou_rows(record, year, duplicates, flags)
            except Exclude as exc:
                yield str(record[0] or ""), [], str(exc), sorted(flags)
            else:
                yield record[0], sorted(rows, key=lambda r: r["seat"]), "ok", sorted(flags)


# Anchor on the schedule. Missing seats and incomplete score rows must reach
# the exclusion ledger. Do not select the smallest surrogate kyoku ID.
LEAGUE_SQL = """
WITH opening AS (
    SELECT k.game_id, k.oya_player_id, r.player_id, cast(r.player_wind AS varchar) AS wind
    FROM kyoku k LEFT JOIN kyoku_player_result r ON r.kyoku_id = k.id
    WHERE k.round = '1z1' AND k.honba_count = 0
), fouls AS (
    SELECT k.game_id, bool_or(CAST(f.is_restarted AS BOOLEAN)) AS restarted
    FROM foul_play f JOIN kyoku k ON k.id = f.kyoku_id GROUP BY k.game_id
)
SELECT g.id, try_cast(g.date AS date) AS d, g.day_game_number, s.stage,
       r.player_id, r.team_id, r.rank, r.score, r.league_points, r.penalty_league_points,
       o.oya_player_id, o.wind, p.joined_season_year, f.restarted,
       EXISTS (
          SELECT 1 FROM player_team pt
          WHERE pt.player_id = r.player_id AND pt.team_id = r.team_id
            AND pt.joined_season_year <= l.start_year
            AND (pt.left_season_year IS NULL OR pt.left_season_year >= l.start_year)
       ) AS team_confirmed
FROM game g
JOIN season_stage s ON s.id = g.season_stage_id
JOIN league_season l ON l.id = s.league_season_id
LEFT JOIN game_player_result r ON r.game_id = g.id
LEFT JOIN opening o ON o.game_id = g.id AND o.player_id = r.player_id
LEFT JOIN player p ON p.id = r.player_id
LEFT JOIN fouls f ON f.game_id = g.id
WHERE l.start_year = ?
ORDER BY g.id, o.wind, r.player_id
"""


def _league_rows(entries, year, flags):
    head = entries[0]
    if head["stage"] != "regular":
        raise Exclude("not_regular")
    if head["id"] is None:
        raise Exclude("missing_game_id")
    if (head["d"] is None or head["d"].year not in (year, year + 1)
            or not head["day_game_number"] or head["day_game_number"] < 1):
        raise Exclude("invalid_game_time")
    if len(entries) != 4 or any(r["player_id"] is None for r in entries):
        raise Exclude("invalid_participant_count")
    if len({r["player_id"] for r in entries}) != 4:
        raise Exclude("duplicate_player")
    if [r["wind"] for r in entries] != ["1z", "2z", "3z", "4z"]:
        raise Exclude("invalid_opening_seats")
    if any(r["oya_player_id"] != head["player_id"] for r in entries):
        raise Exclude("opening_dealer_mismatch")
    scores = [r["score"] for r in entries]
    if None in scores:
        raise Exclude("invalid_score_total")
    deposit = 100000 - sum(scores)
    if deposit < 0 or deposit % 1000 != 0:
        raise Exclude("invalid_score_total")
    if deposit > 0:
        flags.add("terminal_deposit")
    if len(set(scores)) < 4:
        flags.add("score_tie")
    if min(scores) < 0:
        flags.add("negative_score")
    if head["restarted"] is not None:
        flags.add("foul_play")
        if head["restarted"]:
            flags.add("restarted")
    if len({r["team_id"] for r in entries}) != 4:
        flags.add("team_count_mismatch")
    rows = []
    for seat, r in enumerate(entries):
        if r["rank"] != 1 + sum(score > r["score"] for score in scores):
            raise Exclude("league_rank_mismatch")
        if not r["team_confirmed"]:
            flags.add("team_history_mismatch")
        if not r["joined_season_year"] or r["joined_season_year"] > year:
            flags.add("check_join_year")
        if r["penalty_league_points"]:
            flags.add("penalty")
        for key in ("league_points", "penalty_league_points"):
            if r[key] is None or not math.isfinite(r[key]):
                raise Exclude("invalid_league_points")
        # Official position payments are shared by tied seats. Foul deductions
        # are a separate column and never change the physical chips.
        index = r["rank"] - 1
        tied = scores.count(r["score"])
        bonus = sum((50, 10, -10, -30)[index:index + tied]) / tied
        deposit_points = (deposit / 1000 / tied) if (deposit > 0 and r["rank"] == 1) else 0.0
        expected = r["score"] / 1000 - 30 + bonus + deposit_points
        if not math.isclose(float(r["league_points"]), expected, abs_tol=0.051):
            if deposit > 0:
                raise Exclude("invalid_score_total")
            flags.add("league_points_mismatch")
        rows.append(dict(
            platform="mleague", year=year, game_id=str(r["id"]), start_time=r["d"].isoformat(),
            day_game_number=r["day_game_number"], player_id=str(r["player_id"]),
            seat=seat, source_seat=seat, rank=r["rank"], final_score=r["score"],
            score_tied=scores.count(r["score"]) > 1, dan=None, rate=None,
            go_type=None, owari_points=None,
            team_id=str(r["team_id"]) if r["team_id"] is not None else None,
            league_points=float(r["league_points"]),
            penalty_league_points=float(r["penalty_league_points"]),
            joined_season_year=r["joined_season_year"]))
    if not math.isclose(sum(row["league_points"] for row in rows), 0, abs_tol=1e-5):
        if deposit > 0:
            raise Exclude("invalid_score_total")
        flags.add("league_points_nonzero_sum")
    return rows


def _mleague(path, year):
    with duckdb.connect(str(path), read_only=True, config={"enable_external_access": "false"}) as db:
        result = db.execute(LEAGUE_SQL, [year])
        names = [col[0] for col in result.description]
        records = (dict(zip(names, row)) for row in iter(result.fetchone, None))
        for game_id, table in groupby(records, lambda r: r["id"]):
            flags = set()
            try:
                rows = _league_rows(list(table), year, flags)
            except Exclude as exc:
                yield str(game_id), [], str(exc), sorted(flags)
            else:
                yield str(game_id), rows, "ok", sorted(flags)


def games(platform: str, db_path: Path, year: int):
    """Yield (game_id, four seat rows or [], primary reason, sorted flags)."""
    if platform == "tenhou":
        yield from _tenhou(db_path, year)
    elif platform == "mleague":
        yield from _mleague(db_path, year)
    else:
        raise ValueError(f"Unknown platform {platform!r}")
