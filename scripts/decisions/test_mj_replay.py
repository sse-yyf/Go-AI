"""Synthetic cases for both replay adapters. No source game files are needed."""

import gzip
import tempfile
import unittest
from pathlib import Path

import duckdb
import pyarrow as pa

if __package__:
    from . import mj_replay as mj
else:
    import mj_replay as mj


def fixture(actions="<T132/><D132/><U100/><E100/><RYUUKYOKU/>", oya=0):
    hands = [
        [0, 4, 8, 12, 16, 20, 36, 40, 44, 72, 76, 80, 108],
        [1, 5, 9, 13, 17, 21, 37, 41, 45, 73, 77, 133, 134],
        [2, 6, 10, 14, 18, 22, 38, 42, 46, 74, 78, 82, 110],
        [3, 7, 11, 15, 19, 23, 39, 43, 47, 75, 79, 83, 111],
    ]
    attrs = " ".join(f'hai{i}="{",".join(map(str, hand))}"' for i, hand in enumerate(hands))
    xml = ('<mjloggm><GO type="169"/><UN n0="A" n1="B" n2="C" n3="D" '
           'dan="1,2,3,4" rate="2000,2000,2000,2000"/>'
           f'<INIT seed="0,0,0,0,0,115" oya="{oya}" ten="250,250,250,250" {attrs}/>'
           f'{actions}</mjloggm>')
    return gzip.compress(xml.encode(), mtime=0)


def _league(path):
    """Build a database matching the referenced event columns."""
    import xml.etree.ElementTree as ET
    tree = ET.fromstring(gzip.decompress(fixture()))
    init = tree.find("INIT")

    def name(tile):
        return mj.RED.get(tile, mj.KINDS[tile//4])

    with duckdb.connect(str(path)) as db:
        db.execute("CREATE TABLE game(id INT, season_stage_id INT)")
        db.execute("CREATE TABLE season_stage(id INT, stage VARCHAR, league_season_id INT)")
        db.execute("CREATE TABLE league_season(id INT, start_year INT)")
        db.execute("CREATE TABLE kyoku(id INT, game_id INT, round VARCHAR, honba_count INT, "
                   "kyotaku_count INT, oya_player_id INT)")
        db.execute("CREATE TABLE kyoku_player_result(kyoku_id INT, player_id INT, "
                   "player_wind VARCHAR, score INT)")
        db.execute("CREATE TABLE event(id INT, kyoku_id INT, type VARCHAR, event_order INT)")
        db.execute("CREATE TABLE player_state(event_id INT, player_id INT, hand VARCHAR[])")
        cols = dict(haipai="actor_player_id INT, hand VARCHAR[]",
                    draw="actor_player_id INT, tile VARCHAR, wall_remaining_count INT",
                    discard="actor_player_id INT, tile VARCHAR, is_reach_declaration BOOLEAN",
                    dora_indicator="dora_type VARCHAR, dora_indicator_tile VARCHAR",
                    agari="actor_player_id INT, target_player_id INT, agari_tile VARCHAR")
        for action in ("chi", "pon", "daiminkan", "ankan", "shominkan"):
            cols[action] = "actor_player_id INT, tile VARCHAR, block VARCHAR, target_player_id INT"
        for action, fields in cols.items():
            db.execute(f"CREATE TABLE {action}_event(event_id INT, {fields})")
        db.execute("INSERT INTO game VALUES (21, 1)")
        db.execute("INSERT INTO season_stage VALUES (1, 'regular', 2)")
        db.execute("INSERT INTO league_season VALUES (2, 2020)")
        db.execute("INSERT INTO kyoku VALUES (1, 21, '1z1', 0, 0, 11)")
        for i in range(4):
            tiles = list(map(int, init.get(f"hai{i}").split(",")))
            hand = list(map(name, tiles))
            db.execute("INSERT INTO kyoku_player_result VALUES (1, ?, ?, ?)",
                       [11+i, f"{i+1}z", 20000 if i == 0 else 30000 if i == 1 else 25000])
            db.execute("INSERT INTO event VALUES (?, 1, 'haipai', ?)", [i+1, i+1])
            db.execute("INSERT INTO haipai_event VALUES (?, ?, ?)", [i+1, i+11, hand])
            if i == 0:
                db.execute("INSERT INTO player_state VALUES (7, 11, ?)", [hand])
        db.execute("INSERT INTO event VALUES (5,1,'dora_indicator',5), (6,1,'draw',6), "
                   "(7,1,'discard',7), (8,1,'dora_indicator',8), (9,1,'ryukyoku',9)")
        db.execute("INSERT INTO dora_indicator_event VALUES (5,'omote','2z'), (8,'ura','7z')")
        db.execute("INSERT INTO draw_event VALUES (6,11,'7z',69)")
        db.execute("INSERT INTO discard_event VALUES (7,11,'^7z',false)")


class ReplayTests(unittest.TestCase):
    def test_roundtrip(self):
        rows = mj.replay_tenhou(fixture(), True)
        table = pa.Table.from_pylist(rows, schema=mj.SCHEMA)
        self.assertEqual(len(table), 3)
        table.validate(full=True)
        for row in rows:
            self.assertFalse(set(row) - set(mj.SCHEMA.names))
            self.assertTrue(row["prefix_checked"])
        first, call, second = rows
        self.assertEqual(first["hand_after"] + ["7z"], first["hand_before"])
        self.assertTrue(first["hand_verified"])
        self.assertTrue(first["opp_efficiency"] and first["opp_riichi"])
        self.assertEqual((first["shanten_after"], first["ukeire"], first["loss_u"]), (0, 3, 0))
        self.assertEqual(first["visible_tiles"][33], 1)
        self.assertEqual(call["visible_tiles"][33], 3)
        self.assertEqual(call["actual_action"], "pass")
        self.assertTrue(call["can_pon"] and call["opp_call"])
        self.assertEqual(second["wall_remaining"], 68)

    def test_nonminimum_and_positive_loss(self):
        bad = mj.replay_tenhou(fixture("<T132/><D0/><RYUUKYOKU/>"))[0]
        self.assertTrue(bad["missed_min_shanten"])
        self.assertIsNone(bad["loss_u"])
        xml = gzip.decompress(fixture()).replace(b"0,0,115", b"0,0,109")
        row = mj.replay_tenhou(gzip.compress(xml))[0]
        self.assertEqual((row["ukeire"], row["best_ukeire"], row["loss_u"]), (2, 3, 1))

    def test_censoring_and_future_invariance(self):
        prefix = "<T132/><D132/>"
        a = mj.replay_tenhou(fixture(), True)
        b = mj.replay_tenhou(fixture(prefix+"<RYUUKYOKU/>"), True)
        self.assertEqual(a[0], b[0])
        self.assertEqual({**a[1], "actual_action": "unknown"}, b[1])
        masked = gzip.decompress(fixture()).replace(b",133,134", b",120,124")
        self.assertEqual(a[0], mj.replay_tenhou(gzip.compress(masked), True)[0])

    def test_pon_and_subsequent_discard(self):
        code = (33*3 << 9) | (3 << 5) | 8 | 3
        rows = mj.replay_tenhou(fixture(
            f'<T132/><D132/><N who="1" m="{code}"/><E1/><RYUUKYOKU/>'), True)
        self.assertEqual(rows[1]["actual_action"], "pon")
        self.assertIn(rows[1]["actual_call"], rows[1]["legal_actions"])
        self.assertEqual(rows[2]["decision_type"], "post_call")
        self.assertFalse(rows[2]["is_menzen"])
        self.assertEqual(rows[2]["visible_tiles"][33], 3)
        self.assertEqual(len(rows[2]["hand_after"]), 10)

    def test_rotated_initial_east(self):
        blob = fixture("<V132/><F132/><RYUUKYOKU/>", oya=2)
        first = mj.replay_tenhou(blob, True)[0]
        self.assertEqual((first["seat"], first["dealer"], first["seat_wind"]), (0, 0, 1))
        self.assertIn("3s", first["hand_before"])

    def test_south_threshold(self):
        rounds = mj.tenhou_rounds(fixture())
        rounds[0].number = 4
        self.assertFalse(mj._replay(rounds, True)[0]["opp_endgame"])
        rounds = mj.tenhou_rounds(fixture("<V132/><F132/><RYUUKYOKU/>"))
        rounds[0].number = 6
        rounds[0].dealer = 2
        first = mj._replay(rounds, True)[0]
        self.assertTrue(first["opp_endgame"])
        self.assertFalse(first["opp_efficiency"])
        self.assertEqual((first["round_wind"], first["round_number"]), (2, 3))

    def test_chi_with_kuikae(self):
        # Left opponent discards 1m. Consuming 2m and 3m bans 1m and 4m.
        m = 3 | 4 | (1 << 5) | (1 << 7)
        actions = f'<T132/><D0/><N who="1" m="{m}"/><E17/><RYUUKYOKU/>'
        rows = mj.replay_tenhou(fixture(actions))
        self.assertEqual(rows[1]["actual_action"], "chi")
        self.assertTrue(rows[1]["can_chi"])
        self.assertNotIn("1m", rows[2]["legal_actions"])
        self.assertNotIn("4m", rows[2]["legal_actions"])
        with self.assertRaisesRegex(ValueError, "kuikae"):
            mj.replay_tenhou(fixture(actions.replace("<E17/>", "<E13/>")))

    def test_riichi_and_genbutsu(self):
        actions = ('<T132/><REACH who="0" step="1"/><D132/><REACH who="0" step="2"/>'
                   '<U100/><E100/><V101/><F101/><W102/><G102/><T103/><D103/><RYUUKYOKU/>')
        rows = mj.replay_tenhou(fixture(actions), True)
        first, second, *_, last = [row for row in rows if row["decision_type"] != "call"]
        self.assertFalse(first["riichi_status"][0])
        self.assertTrue(first["declared_riichi"])
        self.assertTrue(second["opp_push_fold"] and second["opp_defense"])
        self.assertEqual(second["safe_discards"], ["7z"])
        self.assertEqual((second["current_scores"][0], second["kyotaku"]), (24000, 1))
        self.assertEqual(last["decision_type"], "forced")
        self.assertEqual(len(last["legal_actions"]), 1)
        self.assertFalse(any(last[tag] for tag in mj.TAGS))

    def test_error_codes(self):
        for events, code in [("<T132/><D133/><RYUUKYOKU/>", "discard_not_in_hand"),
                             ("<T132/><D132/>", "unfinished_round"),
                             ("<T108/><D108/><RYUUKYOKU/>", "duplicate_tile"),
                             ("<U132/><E132/><RYUUKYOKU/>", "draw_order")]:
            with self.assertRaisesRegex(ValueError, code):
                mj.replay_tenhou(fixture(events))

    def test_league(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"synthetic.duckdb"
            _league(path)
            [(gid, data)] = mj.iter_mleague(path, 2020, {"21"})
            self.assertEqual(gid, "21")
            first = mj.replay_mleague(data, True)[0]
            self.assertEqual(first["current_scores"], [25000]*4)
            self.assertEqual(first["dora_indicators"], ["2z"])
            self.assertTrue(first["hand_verified"])
            self.assertEqual(first["legal_actions"], mj.replay_tenhou(fixture())[0]["legal_actions"])
            with duckdb.connect(str(path)) as db:
                db.execute("UPDATE player_state SET hand=['1z']")
            [(_, data)] = mj.iter_mleague(path, 2020, {"21"})
            with self.assertRaisesRegex(ValueError, "after_hand_mismatch"):
                mj.replay_mleague(data, True)

    def test_league_tsumo_and_ankan(self):
        hands = [
            ["1m", "2m", "3m", "0m", "5m", "5m", "1p", "2p", "3p", "1s", "2s", "3s", "6z"],
            ["7m", "8m", "9m", "4p", "5p", "6p", "4s", "5s", "6s", "3z", "3z", "7z", "7z"],
            ["1m", "2m", "3m", "7p", "8p", "9p", "7s", "8s", "9s", "4z", "4z", "1z", "1z"],
            ["4m", "6m", "7m", "7p", "8p", "9p", "7s", "8s", "9s", "5z", "5z", "1z", "1z"],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"ankan_tsumo.duckdb"
            with duckdb.connect(str(path)) as db:
                db.execute("CREATE TABLE game(id INT, season_stage_id INT)")
                db.execute("CREATE TABLE season_stage(id INT, stage VARCHAR, league_season_id INT)")
                db.execute("CREATE TABLE league_season(id INT, start_year INT)")
                db.execute("CREATE TABLE kyoku(id INT, game_id INT, round VARCHAR, honba_count INT, "
                           "kyotaku_count INT, oya_player_id INT)")
                db.execute("CREATE TABLE kyoku_player_result(kyoku_id INT, player_id INT, "
                           "player_wind VARCHAR, score INT)")
                db.execute("CREATE TABLE event(id INT, kyoku_id INT, type VARCHAR, event_order INT)")
                db.execute("CREATE TABLE player_state(event_id INT, player_id INT, hand VARCHAR[])")
                cols = dict(haipai="actor_player_id INT, hand VARCHAR[]",
                            draw="actor_player_id INT, tile VARCHAR, wall_remaining_count INT",
                            discard="actor_player_id INT, tile VARCHAR, is_reach_declaration BOOLEAN",
                            dora_indicator="dora_type VARCHAR, dora_indicator_tile VARCHAR",
                            agari="actor_player_id INT, target_player_id INT, agari_tile VARCHAR")
                for action in ("chi", "pon", "daiminkan", "ankan", "shominkan"):
                    cols[action] = "actor_player_id INT, tile VARCHAR, block VARCHAR, target_player_id INT"
                for action, fields in cols.items():
                    db.execute(f"CREATE TABLE {action}_event(event_id INT, {fields})")
                db.execute("INSERT INTO game VALUES (22, 1)")
                db.execute("INSERT INTO season_stage VALUES (1, 'regular', 2)")
                db.execute("INSERT INTO league_season VALUES (2, 2020)")
                db.execute("INSERT INTO kyoku VALUES (1, 22, '1z1', 0, 0, 11)")
                for i, hand in enumerate(hands):
                    db.execute("INSERT INTO kyoku_player_result VALUES (1, ?, ?, ?)", [11+i, f"{i+1}z", 25000])
                    db.execute("INSERT INTO event VALUES (?, 1, 'haipai', ?)", [i+1, i+1])
                    db.execute("INSERT INTO haipai_event VALUES (?, ?, ?)", [i+1, 11+i, hand])
                db.execute("INSERT INTO event VALUES (5,1,'dora_indicator',5), (6,1,'draw',6), "
                           "(7,1,'ankan',7), (8,1,'draw',8), (9,1,'discard',9), "
                           "(10,1,'draw',10), (11,1,'tsumo',11)")
                db.execute("INSERT INTO dora_indicator_event VALUES (5,'omote','2z')")
                db.execute("INSERT INTO draw_event VALUES (6,11,'5m',69), (8,11,'6z',68), (10,12,'7z',67)")
                db.execute("INSERT INTO ankan_event VALUES (7,11,'5m','_0m5m_',NULL)")
                db.execute("INSERT INTO discard_event VALUES (9,11,'1m',false)")
                db.execute("INSERT INTO player_state VALUES (9,11,?)",
                           [["2m", "3m", "1p", "2p", "3p", "1s", "2s", "3s", "6z", "6z"]])
                db.execute("INSERT INTO agari_event VALUES (11,12,NULL,'t7z')")
            [(_, data)] = mj.iter_mleague(path, 2020, {"22"})
            rows = mj.replay_mleague(data, True)
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0]["prefix_checked"] and rows[0]["hand_verified"])
            self.assertEqual(rows[0]["melds"], ["0:ankan:None:0m5m5m5m"])
            with duckdb.connect(str(path)) as db:
                db.execute("UPDATE event SET type='ron' WHERE id=11")
                db.execute("UPDATE agari_event SET target_player_id=11 WHERE event_id=11")
            [(_, bad)] = mj.iter_mleague(path, 2020, {"22"})
            with self.assertRaisesRegex(ValueError, "bad_tile"):
                mj.replay_mleague(bad, False)

    def test_independent_shapes(self):
        import random
        from mahjong.shanten import Shanten
        rnd = random.Random(20261214)
        samples = [[2]*6+[1]+[0]*27, [int(i in {0, 8, 9, 17, 18, 26, *range(27, 34)})
                                      for i in range(34)]]
        for n in (1, 4, 7, 10, 13):
            samples.extend(mj._counts(rnd.sample(range(136), n)) for _ in range(60))
        for hand in samples:
            h, improving = mj.shape(bytes(hand))
            self.assertEqual(h, Shanten.calculate_shanten(hand))
            expected = []
            for t, n in enumerate(hand):
                if n < 4:
                    hand[t] += 1
                    if Shanten.calculate_shanten(hand) < h:
                        expected.append(t)
                    hand[t] -= 1
            self.assertEqual(improving, tuple(expected))


if __name__ == "__main__":
    unittest.main()

