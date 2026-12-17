"""Convert each source to ordered round events. Retain physical Tenhou tile IDs."""

from __future__ import annotations

import gzip
import re
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path

import duckdb


def require(test, code):
    if not test:
        raise ValueError(code)


@dataclass
class Event:
    order: int
    kind: str
    actor: int = -1
    tile: int | None = None
    consumed: tuple = ()
    source: int | None = None
    declare: bool = False
    after: tuple | None = None
    wall: int | None = None


@dataclass
class Round:
    index: int
    number: int
    honba: int
    deposits: int
    dealer: int
    scores: list[int]
    hands: list
    events: list[Event] = field(default_factory=list)
    tenhou: bool = True
    aka: bool = True


def _meld(order, who, m):
    target = (who + (m & 3)) % 4
    if m & 4:
        start, called = divmod((m >> 10) & 63, 3)
        base = start + 2 * (start // 7)
        group = [4 * (base + i) + ((m >> (3 + 2*i)) & 3) for i in range(3)]
        kind = "chi"
    elif m & 24:
        base, called = divmod((m >> 9) & 127, 3)
        extra = (m >> 5) & 3
        if not m & 8:
            return Event(order, "kakan", who, 4*base + extra, (4*base + extra,))
        group = [4*base + i for i in range(4) if i != extra]
        kind = "pon"
    else:
        require(not m & 32, "north_extraction")
        base, called = divmod(m >> 8, 4)
        group = list(range(4*base, 4*base + 4))
        if target == who:
            return Event(order, "ankan", who, group[0], tuple(group))
        kind = "daiminkan"
    tile = group.pop(called)
    return Event(order, kind, who, tile, tuple(group), target)


def _ints(s):
    return [int(x) for x in s.split(",")]


def tenhou_rounds(blob: bytes):
    try:
        root = ET.fromstring(gzip.decompress(blob))
    except (OSError, EOFError, zlib.error, ET.ParseError) as error:
        raise ValueError("invalid_xml") from error
    header = root.find("GO")
    require(header is not None, "no_go")
    flags = int(header.attrib["type"])
    require((flags & 0x18) == 8, "wrong_format")
    rounds = []
    east = None
    pending = None

    def seat(i):
        require(0 <= i < 4, "bad_seat")
        return (i - east) % 4

    for element in root:
        tag, a = element.tag, element.attrib
        if tag in {"GO", "UN", "TAIKYOKU", "SHUFFLE", "BYE"}:
            continue
        if tag == "INIT":
            dealer = int(a["oya"])
            if east is None:
                east = dealer
            seed = _ints(a["seed"])
            scores = [100*x for x in _ints(a["ten"])]
            require(len(seed) == 6 and len(scores) == 4, "invalid_init")
            require(pending is None, "unresolved_riichi")
            hands = [_ints(a[f"hai{(i + east) % 4}"]) for i in range(4)]
            kyoku = Round(len(rounds)+1, *seed[:3], seat(dealer),
                          scores[east:] + scores[:east], hands, aka=not flags & 2)
            rounds.append(kyoku)
            order = 0
            ev = Event(order, "dora", tile=seed[5])
        else:
            require(bool(rounds), "event_before_init")
            order += 1
            if len(tag) > 1 and tag[0] in "TUVWDEFG" and tag[1:].isdigit():
                draw = tag[0] in "TUVW"
                who = seat(("TUVW" if draw else "DEFG").index(tag[0]))
                require(pending is None or (not draw and pending == who), "riichi_actor")
                ev = Event(order, "draw" if draw else "discard", who, int(tag[1:]),
                           declare=pending is not None)
                pending = None
            elif tag == "REACH":
                who = seat(int(a["who"]))
                if a["step"] == "1":
                    require(pending is None, "duplicate_riichi")
                    pending = who
                    continue
                require(a["step"] == "2", "riichi_step")
                ev = Event(order, "accept", who)
            elif tag == "DORA":
                ev = Event(order, "dora", tile=int(a["hai"]))
            elif tag == "N":
                ev = _meld(order, seat(int(a["who"])), int(a["m"]))
            elif tag == "AGARI":
                who, payer = seat(int(a["who"])), seat(int(a["fromWho"]))
                ev = Event(order, "tsumo" if who == payer else "ron", who, int(a["machi"]),
                           source=payer, after=tuple(_ints(a["hai"])))
            elif tag == "RYUUKYOKU":
                ev = Event(order, "ryukyoku")
            else:
                raise ValueError("unexpected_xml_tag")
        kyoku.events.append(ev)
    require(pending is None, "unresolved_riichi")
    return rounds


# Read final scores solely for use at the *next* round start. Initial winds
# fix player identities. Never load settlement ranks, winning values or waits.
_META = """
SELECT k.game_id, k.id, k.round, k.honba_count, k.kyotaku_count,
       k.oya_player_id, p.player_id, p.player_wind, p.score
FROM kyoku k JOIN game g ON g.id=k.game_id
JOIN season_stage s ON s.id=g.season_stage_id
JOIN league_season l ON l.id=s.league_season_id
JOIN kyoku_player_result p ON p.kyoku_id=k.id
WHERE s.stage='regular' AND l.start_year=? AND k.game_id IN (SELECT unnest(?))
"""
_EVENTS = """
SELECT k.game_id, k.id, e.event_order, e.type,
       coalesce(h.actor_player_id,t.actor_player_id,d.actor_player_id,
                c.actor_player_id,p.actor_player_id,b.actor_player_id,
                n.actor_player_id,a.actor_player_id,w.actor_player_id),
       coalesce(t.tile,d.tile,m.dora_indicator_tile,c.tile,p.tile,b.tile,
                n.tile,a.tile,w.agari_tile),
       coalesce(c.block,p.block,b.block,n.block,a.block),
       coalesce(c.target_player_id,p.target_player_id,b.target_player_id,w.target_player_id),
       d.is_reach_declaration, coalesce(h.hand,ps.hand), t.wall_remaining_count,
       m.dora_type
FROM event e JOIN kyoku k ON k.id=e.kyoku_id
LEFT JOIN haipai_event h ON h.event_id=e.id
LEFT JOIN draw_event t ON t.event_id=e.id
LEFT JOIN discard_event d ON d.event_id=e.id
LEFT JOIN player_state ps ON ps.event_id=d.event_id AND ps.player_id=d.actor_player_id
LEFT JOIN dora_indicator_event m ON m.event_id=e.id
LEFT JOIN chi_event c ON c.event_id=e.id
LEFT JOIN pon_event p ON p.event_id=e.id
LEFT JOIN daiminkan_event b ON b.event_id=e.id
LEFT JOIN ankan_event n ON n.event_id=e.id
LEFT JOIN shominkan_event a ON a.event_id=e.id
LEFT JOIN agari_event w ON w.event_id=e.id
WHERE k.game_id IN (SELECT unnest(?))
ORDER BY k.game_id,e.event_order
"""


def iter_mleague(db_path: Path, year: int, game_ids: set[str]):
    if not game_ids:
        return
    with duckdb.connect(str(db_path), read_only=True, config={
        "enable_external_access": "false", "threads": 2
    }) as db:
        by_game = {}
        for gid, *info in db.execute(_META, [year, sorted(map(int, game_ids))]).fetchall():
            by_game.setdefault(gid, []).append(info)
        require(set(map(str, by_game)) == game_ids, "missing_regular_game")
        rows = db.execute(_EVENTS, [sorted(by_game)])

        def read_rows():
            while batch := rows.fetchmany(4096):
                yield from batch

        for gid, events in groupby(read_rows(), key=lambda row: row[0]):
            yield str(gid), (by_game.pop(gid), list(events))
        require(not by_game, "missing_game_events")


def _tile(x):
    if isinstance(x, str):
        x = x.removeprefix("^")
    require(isinstance(x, str) and bool(re.fullmatch(r"[0-9][mps]|[1-7]z", x)), "bad_tile")
    rank = int(x[0])
    return 4 * (9 * "mpsz".index(x[1]) + (rank or 5) - 1) + int(rank != 0)


def _block(block):
    require(isinstance(block, str), "missing_block")
    # Compact blocks can contain a horizontal tile marker. The suit
    # applies to every rank in its group, including red fives.
    stripped = re.sub(r"[^0-9mpsz]", "", block)
    groups = re.findall(r"(\d+)([mpsz])", stripped)
    require("".join(x+y for x, y in groups) == stripped, "invalid_block")
    return [_tile(d+suit) for digits, suit in groups for d in digits]


def _ankan_tiles(tile, block):
    """Expand compact underscore ankan notation while retaining full 4-tile blocks."""
    vis = _block(block)
    require(len(vis) in (2, 4) and all(t // 4 == tile // 4 for t in vis), "invalid_ankan")
    if len(vis) == 4:
        return vis
    require(isinstance(block, str) and block.startswith("_") and block.endswith("_"), "invalid_ankan")
    k = tile // 4
    # Each suit's 5 contains exactly one red five (4*k) and three ordinary fives (4*k+1).
    full = [4 * k, 4 * k + 1, 4 * k + 1, 4 * k + 1] if k in (4, 13, 22) else [4 * k + 1] * 4
    require(all(vis.count(t) <= full.count(t) for t in vis), "invalid_ankan")
    return full


def mleague_rounds(payload):
    meta, events = payload
    players = {pid: int(wind[0])-1 for kid, rnd, honba, dep, oya, pid, wind, score in meta
               if rnd == "1z1" and honba == 0}
    require(sorted(players.values()) == [0, 1, 2, 3], "bad_seating")
    rounds = []
    scores = [25000]*4
    for kid, rows in groupby(events, key=lambda x: x[1]):
        info = [x for x in meta if x[0] == kid]
        require(len(info) == 4, "missing_kyoku")
        _, rnd, honba, dep, dealer, *_ = info[0]
        number = (int(rnd[0])-1)*4 + int(rnd[-1])-1
        kyoku = Round(len(rounds)+1, number, honba, dep, players[dealer], scores,
                      [None]*4, tenhou=False)
        rounds.append(kyoku)
        scores = [None]*4
        for *_, pid, wind, score in info:
            seat = players[pid]
            require((seat - kyoku.dealer) % 4 == int(wind[0])-1, "wind_mismatch")
            scores[seat] = score
        for _, _, order, kind, pid, tile, block, target, declare, hand, wall, dtype in rows:
            if kind == "reach" or (kind == "dora_indicator" and dtype == "ura"):
                continue
            actor = players[pid] if pid is not None else -1
            if kind == "haipai":
                require(actor >= 0 and hand and kyoku.hands[actor] is None
                        and all(e.kind == "dora" for e in kyoku.events), "invalid_haipai")
                kyoku.hands[actor] = list(map(_tile, hand))
                continue
            if kind == "ryukyoku":
                kyoku.events.append(Event(order, kind))
                continue
            if kind == "dora_indicator":
                require(dtype == "omote", "dora_type")
                kyoku.events.append(Event(order, "dora", tile=_tile(tile)))
                continue
            require(actor >= 0, "missing_actor")
            if kind == "tsumo" and isinstance(tile, str):
                tile = tile.removeprefix("t")
            tile = _tile(tile)
            consumed = []
            after = None
            if kind == "discard":
                require(bool(hand) and declare is not None, "missing_after_hand")
                after = tuple(map(_tile, hand))
            elif kind in ("chi", "pon", "daiminkan", "ankan"):
                if kind == "ankan":
                    consumed = _ankan_tiles(tile, block)
                else:
                    consumed = _block(block)
                    require(tile in consumed, "called_tile_not_in_block")
                    consumed.remove(tile)
            elif kind == "shominkan":
                kind = "kakan"
                consumed = [tile]
            elif kind not in ("draw", "ron", "tsumo"):
                raise ValueError("unknown_league_event")
            kyoku.events.append(Event(order, kind, actor, tile, tuple(consumed),
                                      players.get(target), bool(declare), after, wall))
    require(len(rounds)*4 == len(meta), "missing_round_events")
    return rounds

