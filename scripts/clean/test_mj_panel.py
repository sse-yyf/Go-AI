"""Synthetic annual sources for the player-game parser."""
from contextlib import closing
import gzip
from pathlib import Path
import sqlite3
import tempfile
import unittest

import duckdb
import pyarrow as pa

if __package__:
    from .mj_panel import SCHEMA, games
else:
    from mj_panel import SCHEMA, games


OPENING = (
    '<mjloggm><GO type="169"/><UN n0="A%2BB" n1="%E4%B8%83" n2="C" n3="D" '
    'dan="16,17,18,19" rate="2000,2120.5,2090,2110"/><TAIKYOKU oya="0"/>'
    '<INIT seed="0,0,0,3,3,90" ten="250,250,250,250" oya="0"/>'
)
WIN = ('<AGARI who="0" fromWho="1" sc="250,80,250,-80,250,0,250,0" '
       'owari="330,43,170,-33,250,5,250,-15"/>')


def tenhou_blob(body=WIN, opening=OPENING):
    return gzip.compress((opening + body + "</mjloggm>").encode(), mtime=0)


def write_tenhou(path, blobs, year=2020, allow_duplicates=False):
    with closing(sqlite3.connect(path)) as db:
        suffix = ")" if allow_duplicates else ", PRIMARY KEY(id)) WITHOUT ROWID"
        db.execute("""CREATE TABLE logs (id TEXT,date TEXT,num_players INTEGER,
                   is_tonpu INTEGER,is_processed INTEGER,was_error INTEGER,log BLOB""" + suffix)
        db.executemany("INSERT INTO logs VALUES (?, ?, 4, 0, 1, 0, ?)",
                       [(f"{year}010109gm-{i}", f"{year}-01-01T09:{i:02}", b)
                        for i, b in enumerate(blobs)])
        db.commit()


def write_league(path):
    with duckdb.connect(str(path)) as db:
        for stmt in [
            "CREATE TABLE league_season AS SELECT 1 id, 2020 start_year",
            """CREATE TABLE season_stage AS FROM (VALUES (7,1,'regular'),(8,1,'final'))
                 t(id, league_season_id, stage)""",
            """CREATE TABLE game AS FROM (VALUES (15,7,'2021-01-03',2),
               (16,8,'2021-04-04',1),(17,7,'2021-01-06',1)) t(id,season_stage_id,date,day_game_number)""",
            """CREATE TABLE kyoku AS FROM (VALUES (8,15,2,'1z1',0), (1,15,3,'1z1',1))
               t(id,game_id,oya_player_id,round,honba_count)""",
            """CREATE TABLE kyoku_player_result AS FROM (VALUES (8,3,'2z'),(8,4,'3z'),
               (8,2,'1z'),(8,1,'4z'),(1,2,'4z')) t(kyoku_id,player_id,player_wind)""",
            """CREATE TABLE game_player_result AS FROM (VALUES (15,1,11,4,15000,-45,0),
               (15,4,14,2,25000,-5,0),(15,2,12,1,35000,55,-20),(15,3,13,2,25000,-5,0))
               t(game_id,player_id,team_id,rank,score,league_points,penalty_league_points)""",
            "CREATE TABLE player AS SELECT player_id id, 2019 joined_season_year FROM game_player_result",
            """CREATE TABLE player_team AS SELECT player_id,team_id,2019 joined_season_year,
               2021 left_season_year FROM game_player_result""",
            "CREATE TABLE foul_play AS SELECT 8 kyoku_id, 1 is_restarted",
        ]:
            db.execute(stmt)


class PanelTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "sample.db"

    def parse(self, *blobs):
        write_tenhou(self.path, blobs)
        return list(games("tenhou", self.path, 2020))

    def test_names_seats_and_ties(self):
        opening = OPENING.replace('oya="0"', 'oya="3"')
        body = '<BYE who="2"/><UN n2="C"/>' + WIN.replace("250,5,250,-15", "250,-15,250,5")
        [(gid, seats, reason, flags)] = self.parse(tenhou_blob(body, opening))
        self.assertEqual((gid, reason, flags), ("2020010109gm-0", "ok", ["disconnect", "score_tie"]))
        self.assertEqual([r["source_seat"] for r in seats], [3, 0, 1, 2])
        self.assertEqual([r["rank"] for r in seats], [2, 1, 4, 3])
        self.assertEqual([r["player_id"] for r in seats], ["D", "A+B", "七", "C"])
        self.assertEqual((seats[2]["dan"], seats[2]["rate"]), (17, 2120.5))
        self.assertEqual(pa.Table.from_pylist(seats, schema=SCHEMA).to_pylist(), seats)

    def test_double_ron_and_riichi(self):
        body = ('<REACH who="2" step="1"/><REACH who="2" step="2" ten="250,250,240,250"/>'
                '<REACH who="1" step="1"/>'
                '<AGARI who="2" fromWho="1" sc="250,0,250,-80,240,90,250,0"/>'
                '<AGARI who="0" fromWho="1" sc="250,40,170,-40,330,0,250,0" '
                'owari="290,9,130,-37,330,43,250,-15"/>')
        common = body.replace("170,-40,330", "250,-40,240")
        for _, rows, reason, flags in self.parse(tenhou_blob(body), tenhou_blob(common)):
            self.assertEqual((reason, flags), ("ok", ["double_ron"]))
            self.assertEqual([r["final_score"] for r in rows], [29000, 13000, 33000, 25000])

    def test_draw_deposit_and_incomplete_covariates(self):
        body = ('<REACH who="1" step="2"/><RYUUKYOKU sc="250,0,240,0,250,0,250,0"/>'
                '<INIT seed="1,1,1,4,3,6" ten="250,240,250,250" oya="1"/>'
                '<RYUUKYOKU sc="250,30,240,-10,250,-10,250,-10" '
                'owari="290,39,230,-27,240,4,240,-16"/>')
        [(gid, rows, reason, flags)] = self.parse(tenhou_blob(body, OPENING.replace("2120.5", "nan")))
        self.assertEqual(reason, "ok")
        self.assertIn("terminal_deposit", flags)
        self.assertIn("missing_or_invalid_rate", flags)
        self.assertIsNone(rows[1]["rate"])
        self.assertEqual(rows[0]["final_score"], 29000)

    def test_reasons(self):
        cases = {
            "missing_blob": None, "invalid_gzip": b"junk", "invalid_xml": gzip.compress(b"<x>"),
            "not_phoenix": tenhou_blob(opening=OPENING.replace("169", "9")),
            "unidentified_player": tenhou_blob(opening=OPENING.replace("A%2BB", "NoName")),
            "duplicate_player": tenhou_blob(opening=OPENING.replace("A%2BB", "C")),
            "missing_owari": tenhou_blob(WIN.replace("owari", "unused")),
            "sc_owari_mismatch": tenhou_blob(WIN.replace("330,43,170", "320,43,180")),
            "reach_score_mismatch": tenhou_blob('<REACH who="2" step="2" ten="1,2,3,4"/>' + WIN),
            "winner_not_credited": tenhou_blob(WIN.replace('who="0"', 'who="2"')),
            "score_discontinuity": tenhou_blob(
                WIN.replace("owari", "unused") +
                '<INIT seed="1,0,0,3,4,50" ten="250,250,250,250" oya="1"/>' + WIN),
            "owari_rank_mismatch": tenhou_blob(WIN.replace("250,5,250,-15", "250,-15,250,5")),
            "unfinished_game": tenhou_blob(""),
            "init_after_owari": tenhou_blob(WIN + "<INIT/>"),
        }
        results = self.parse(*cases.values())
        self.assertEqual({gid: r for gid, _, r, _ in results},
                         {f"2020010109gm-{i}": r for i, r in enumerate(cases)})
        self.assertTrue(all(not rows for _, rows, _, _ in results))

    def test_early_bust_and_terminal_draw(self):
        bust = ('<AGARI who="0" fromWho="1" sc="250,320,250,-320,250,0,250,0" '
                'owari="570,67,-70,-57,250,5,250,-15"/>')
        draw = ('<RYUUKYOKU sc="250,30,250,-10,250,-10,250,-10" '
                'owari="280,38,240,4,240,-16,240,-26"/>')
        wins, draws = self.parse(tenhou_blob(bust), tenhou_blob(draw))
        self.assertEqual((wins[2], wins[1][1]["final_score"]), ("ok", -7000))
        self.assertIn("negative_score", wins[3])
        self.assertEqual((draws[2], draws[1][3]["rank"]), ("ok", 4))

    def test_source_controls(self):
        write_tenhou(self.path, [tenhou_blob()] * 5, allow_duplicates=True)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("ALTER TABLE logs ADD COLUMN game_type TEXT")
            db.execute("UPDATE logs SET id='2020010109gm-1' WHERE rowid=1")
            db.execute("UPDATE logs SET was_error=1 WHERE rowid=3")
            db.execute("UPDATE logs SET is_processed=0 WHERE rowid=4")
            db.commit()
        self.assertEqual([r for _, _, r, _ in games("tenhou", self.path, 2020)],
                         ["duplicate_game_id"] * 2 + ["source_error_or_unprocessed"] * 2 + ["ok"])

    def test_league(self):
        write_league(self.path)
        results = list(games("mleague", self.path, 2020))
        self.assertEqual([r for _, _, r, _ in results], ["ok", "not_regular", "invalid_participant_count"])
        gid, rows, _, flags = results[0]
        self.assertEqual((gid, rows[0]["start_time"], rows[0]["day_game_number"]), ("15", "2021-01-03", 2))
        self.assertEqual([r["player_id"] for r in rows], ["2", "3", "4", "1"])
        self.assertEqual([r["rank"] for r in rows], [1, 2, 2, 4])
        self.assertEqual(flags, ["foul_play", "penalty", "restarted", "score_tie"])
        self.assertEqual(pa.Table.from_pylist(rows, schema=SCHEMA).to_pylist(), rows)
        with duckdb.connect(str(self.path)) as db:
            db.execute("UPDATE game_player_result SET rank=1 WHERE player_id=4")
        self.assertEqual(next(games("mleague", self.path, 2020))[2], "league_rank_mismatch")

    def test_league_terminal_deposit(self):
        write_league(self.path)
        with duckdb.connect(str(self.path)) as db:
            db.execute("DELETE FROM foul_play")
            db.execute("ALTER TABLE game_player_result ALTER league_points TYPE DOUBLE")
            db.execute("DELETE FROM game_player_result WHERE game_id=15")
            db.executemany(
                "INSERT INTO game_player_result VALUES (15, ?, ?, ?, ?, ?, 0)",
                [(2, 12, 1, 35900, 57.9), (3, 13, 2, 26900, 6.9),
                 (4, 14, 3, 21000, -19.0), (1, 11, 4, 14200, -45.8)],
            )
        gid, rows, reason, flags = next(games("mleague", self.path, 2020))
        self.assertEqual((gid, reason), ("15", "ok"))
        self.assertIn("terminal_deposit", flags)
        self.assertNotIn("league_points_mismatch", flags)
        self.assertNotIn("league_points_nonzero_sum", flags)
        self.assertEqual([r["final_score"] for r in rows], [35900, 26900, 21000, 14200])
        with duckdb.connect(str(self.path)) as db:
            db.execute("UPDATE game_player_result SET league_points=55.9 WHERE game_id=15 AND player_id=2")
        self.assertEqual(next(games("mleague", self.path, 2020))[2], "invalid_score_total")


if __name__ == "__main__":
    unittest.main()
