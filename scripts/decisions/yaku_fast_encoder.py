"""Batch the frozen V2.2 encoder's hand analysis across Tenhou rounds.

The shared board holds public information. Each seat has a separate hand,
draw and discard history. Capture a seat at INIT and after each own discard.
Rows and event prefixes follow the pilot's game, round, seat and turn order.
"""
from __future__ import annotations

from functools import lru_cache
import gzip
from urllib.parse import unquote
import xml.etree.ElementTree as ET

import numpy as np

from akochan.extract_states import meld_event
from src.encoding import EVENT_TYPE_TO_ID, MAX_DORA_MULT
from src.shanten import analyze_hands_batch
from src.tiles import YAOCHU, dora_from_indicator


_MOVES = {f"{tag}{t}": (i < 4, i % 4, t, t // 4)
          for i, tag in enumerate("TUVWDEFG") for t in range(136)}
_RED = (bytes(136), bytes(t in (16, 52, 88) for t in range(136)))
_ROTATE = [bytes.maketrans(bytes(range(4)), bytes((i - s) % 4 for i in range(4)))
           for s in range(4)]
_ORDER = [tuple((s + i) % 4 for i in range(4)) for s in range(4)]


@lru_cache(maxsize=16384)
def _suit(counts, red, suffix):
    digits = "".join(str(i + 1) * n for i, n in enumerate(counts) if n)
    if red:
        digits = digits.replace("5", "0", 1)
    return digits + suffix if digits else ""


@lru_cache(maxsize=4096)
def _honors(counts):
    return "".join(k * n for k, n in zip("ESWNPFC", counts) if n)


def _format(counts, reds=bytes(34)):
    counts = bytes(counts)
    parts = (_suit(counts[:9], reds[4], "m"),
             _suit(counts[9:18], reds[13], "p"),
             _suit(counts[18:27], reds[22], "s"),
             _honors(counts[27:]))
    return " ".join(filter(None, parts))


def _round(nodes, red, out, log_id, names, index):
    init = nodes[0].attrib
    seed = list(map(int, init["seed"].split(",")))
    wind, kyoku = divmod(seed[0], 4)
    honba, sticks, dealer = min(seed[1], 15), seed[2], int(init["oya"])
    scores = [100 * int(v) for v in init["ten"].split(",")]
    if wind not in range(4) or dealer not in range(4) or len(scores) != 4:
        raise ValueError(f"{log_id} round {index} has invalid round metadata")
    remaining = 70
    kans = 0
    uninterrupted = True
    public = bytearray(34)
    dora = bytearray(34)
    indicators = []
    events = bytearray()
    # Columns 1..13 are the release seat categories in absolute order.
    # Column 0 is filled after rotating each row into its own seat order.
    cat = [bytearray(14) for _ in range(4)]
    hand = [bytearray(34) for _ in range(4)]
    reds = [bytearray(34) for _ in range(4)]
    meld = [bytearray(34) for _ in range(4)]
    pons = [set() for _ in range(4)]
    discarded = [bytearray(34) for _ in range(4)]
    meld_red = [0] * 4
    meld_text = [""] * 4
    last = [None] * 4
    declared = [False] * 4
    snapshots = [[] for _ in range(4)]
    # Each entry records a fixed hand at acceptance or a later closed kan.
    # Resolve waits in a batch, restricted to passes before each snapshot.
    watching = {}
    passes = [[] for _ in range(4)]
    pending = {}

    def reveal(k):
        if not 0 <= k < 34:
            raise ValueError(f"{log_id} round {index} has invalid dora indicator")
        public[k] += 1
        bonus = dora_from_indicator(k)
        indicators.append(bonus)
        dora[bonus] += 1
        for s in range(4):
            cat[s][8] = min(15, cat[s][8] + meld[s][bonus])

    def remove(s, t):
        k = t // 4
        if hand[s][k] <= 0 or (red[t] and not reds[s][k]) or (
                not red[t] and hand[s][k] <= reds[s][k]):
            raise ValueError(f"{log_id} round {index} seat {s} lacks tile {t}")
        hand[s][k] -= 1
        reds[s][k] -= red[t]

    def update_scores():
        for rank, s in enumerate(sorted(range(4), key=lambda x: -scores[x])):
            cat[s][2] = rank
        return [tuple(scores[x] for x in order) for order in _ORDER]

    def watch(s):
        if sum(hand[s]) + 3 * cat[s][5] != 13:
            raise ValueError(f"{log_id} round {index} seat {s} has invalid riichi hand")
        watching[s] = len(out.wait_hands)
        out.wait_hands.append(bytes(hand[s]))
        out.wait_melds.append(cat[s][5])

    def offer(s, k):
        for other, wait_index in watching.items():
            if other != s:
                pending[other] = (wait_index, k)

    def capture(s):
        own = cat[s]
        tiles = hand[s] + meld[s] + public + dora + reds[s] + discarded[s]
        a, b, c, d = _ORDER[s]
        seats = cat[a] + cat[b] + cat[c] + cat[d]
        bonus = sum(hand[s][k] + meld[s][k] for k in indicators)
        state = (wind, kyoku, honba, min(sticks, 15), int(own[4] > 0),
                 own[4], kans, 0, 0, 0, min(bonus, 15), sum(reds[s]) + meld_red[s],
                 0, 0, remaining)
        snapshots[s].append((state, seats, relative_scores[s], tiles, len(events) // 11,
                             _format(hand[s], reds[s]), meld_text[s]))

    for s in range(4):
        cat[s][1] = (s - dealer) % 4
        cat[s][11] = 1
        for t in map(int, init[f"hai{s}"].split(",")):
            if not 0 <= t < 136:
                raise ValueError(f"{log_id} round {index} seat {s} has invalid tile {t}")
            hand[s][t // 4] += 1
            reds[s][t // 4] += red[t]
    reveal(seed[5] // 4)
    relative_scores = update_scores()
    for s in range(4):
        capture(s)

    for node in nodes[1:]:
        tag = node.tag
        if pending and tag != "AGARI":
            for s, (wait_index, k) in pending.items():
                passes[s].append((len(snapshots[s]), wait_index, k))
            pending.clear()
        move = _MOVES.get(tag)
        if move is not None:
            draw, s, t, k = move
            if draw:
                remaining -= 1
                last[s] = t
                hand[s][k] += 1
                reds[s][k] += red[t]
                continue
            remove(s, t)
            discarded[s][k] = 1
            public[k] += 1
            seat = cat[s]
            declare = seat[3] == 1 and not declared[s]
            if declare:
                declared[s] = True
            if seat[3] == 2:
                seat[10] = 0
            seat[4] = min(24, seat[4] + 1)
            events.extend((0, s, 4, k, 34, 34, seat[4], red[t], t == last[s], declare, seat[3] == 2))
            last[s] = None
            capture(s)
            if watching:
                offer(s, k)
        elif tag == "REACH":
            s = int(node.attrib["who"])
            if not 0 <= s < 4:
                raise ValueError(f"{log_id} round {index} has invalid seat {s}")
            step = int(node.attrib["step"])
            cat[s][3] = step
            if step == 1:
                cat[s][9] = uninterrupted and cat[s][4] == 0
            elif step == 2:
                cat[s][10] = 1
                scores[s] -= 1000
                sticks += 1
                relative_scores = update_scores()
                watch(s)
            else:
                raise ValueError(f"Unknown riichi step {step}")
        elif tag == "DORA":
            t = int(node.attrib["hai"])
            reveal(t // 4)
            events.extend((6, 4, 4, t // 4, 34, 34, 0, red[t], 0, 0, 0))
        elif tag == "N":
            s = int(node.attrib["who"])
            if not 0 <= s < 4:
                raise ValueError(f"{log_id} round {index} has invalid seat {s}")
            ev, consumed, called = meld_event(s, int(node.attrib["m"]))
            kind = ev["type"]
            seat = cat[s]
            last[s] = None
            uninterrupted = False
            for row in cat:
                row[10] = 0
            k = (called if called is not None else consumed[0]) // 4
            if kind == "kakan":
                if k not in pons[s]:
                    raise ValueError(f"{log_id} round {index} has kakan without pon")
                pons[s].remove(k)
            else:
                if kind == "pon":
                    pons[s].add(k)
                seat[5] += 1
                if seat[5] == 1:
                    seat[12] = seat[13] = 1
                if kind == "chi":
                    seat[13] = 0
                else:
                    seat[7] += int(k >= 31) + int(k == 27 + wind) + int(k == 27 + seat[1])
            if kind != "ankan":
                seat[11] = 0
            if kind in ("ankan", "kakan", "daiminkan"):
                seat[6] += 1
                kans += 1
            for t in consumed:
                remove(s, t)
                public[t // 4] += 1
            # A called discard is already in public counts.
            added = consumed if called is None else consumed + [called]
            aka = sum(red[t] for t in added)
            meld_red[s] += aka
            for t in added:
                j = t // 4
                meld[s][j] += 1
                seat[8] = min(15, seat[8] + dora[j] + red[t])
                if j in YAOCHU:
                    seat[12] = 0
            meld_text[s] = _format(meld[s])
            if kind == "ankan" and seat[3] == 2:
                watch(s)
            elif kind == "kakan" and watching:
                offer(s, k)
            x, y = sorted(t // 4 for t in consumed) if kind == "chi" else (k, k)
            events.extend((EVENT_TYPE_TO_ID[kind], s, ev.get("target", 4), k, x, y,
                           0, aka > 0, 0, 0, seat[3] == 2))
        elif tag == "AGARI":
            pending.pop(int(node.attrib["who"]), None)
        elif tag not in ("RYUUKYOKU", "GO", "UN", "TAIKYOKU", "SHUFFLE", "BYE"):
            raise ValueError(f"Unknown Tenhou event {tag!r}")

    for s, rows in enumerate(snapshots):
        start = len(out.lengths)
        n = len(rows)
        for turn, wait_index, k in passes[s]:
            if turn < n:
                out.passes.append((start + turn, start + n, wait_index, k))
        out.offsets.extend([len(out.events) // 11] * n)
        prefix = events[:rows[-1][4] * 11]
        for j in (1, 2):
            prefix[j::11] = prefix[j::11].translate(_ROTATE[s])
        out.events.extend(prefix)
        for col, value in zip(out.fields, (log_id, int(log_id[:4]), index, s, names[s])):
            col.extend([value] * n)
        out.fields[5].extend(range(n))
        for state, seats, score, tiles, length, concealed, melded in rows:
            out.rounds.extend(state)
            out.seats.extend(seats)
            out.scores.append(score)
            out.tiles.extend(tiles)
            out.lengths.append(length)
            out.fields[6].append(concealed)
            out.fields[7].append(melded)


class _Batch:
    def __init__(self):
        self.nrounds = []
        self.events = bytearray()
        self.rounds = bytearray()
        self.seats = bytearray()
        self.tiles = bytearray()
        self.scores = []
        self.lengths = []
        self.offsets = []
        self.wait_hands = []
        self.wait_melds = []
        self.passes = []
        self.fields = [[] for _ in range(8)]

    def finish(self):
        rounds = np.frombuffer(self.rounds, np.uint8).reshape(-1, 15)
        seats = np.frombuffer(self.seats, np.uint8).reshape(-1, 4, 14)
        seats[:, :, 0] = np.arange(4)
        raw = np.frombuffer(self.tiles, np.uint8).reshape(-1, 6, 34)
        tiles = np.empty((len(rounds), 34, 9), np.uint8)
        tiles[:, :, :6] = raw.transpose(0, 2, 1)
        np.minimum(raw[:, 3], MAX_DORA_MULT, out=tiles[:, :, 3])
        hand, meld, public = raw[:, 0], raw[:, 1], raw[:, 2]
        fixed = seats[:, 0, 5]
        if np.any(hand.sum(1) + 3 * fixed != 13) or np.any(hand + public > 4):
            raise ValueError("Hand size or tile conservation failed")
        # Bound transient memory for large batches. The release function uses
        # only one row at a time for DP, tenpai, and visible tile counts.
        for start in range(0, len(rounds), 8192):
            sl = slice(start, start + 8192)
            a = analyze_hands_batch(hand[sl], meld[sl], 4 - hand[sl] - public[sl], fixed[sl])
            rounds[sl, 7] = a.shanten_standard
            rounds[sl, 8] = np.where(a.shanten_chiitoitsu < 0, 7, a.shanten_chiitoitsu)
            rounds[sl, 9] = np.where(a.shanten_kokushi < 0, 14, a.shanten_kokushi)
            rounds[sl, 12] = np.any(a.is_tenpai_wait & raw[sl, 5], axis=1)
            tiles[sl, :, 6] = a.is_tenpai_wait
            tiles[sl, :, 7] = a.standard_ukeire
            tiles[sl, :, 8] = a.chiitoitsu_ukeire
        if self.passes:
            hands = np.frombuffer(b"".join(self.wait_hands), np.uint8).reshape(-1, 34)
            zeros = np.zeros_like(hands)
            waits = analyze_hands_batch(hands, zeros, zeros, np.asarray(self.wait_melds)).is_tenpai_wait
            for start, end, wait_index, k in self.passes:
                if waits[wait_index, k]:
                    rounds[start:end, 13] = 1
        fields = self.fields + [seats[:, 0, 11].astype(bool), seats[:, 0, 3].astype(np.int8),
                                rounds[:, 14].astype(np.int8)]
        return dict(snap_round=rounds, snap_seats_cat=seats, snap_tiles=tiles,
                    snap_scores=np.asarray(self.scores, np.int32).reshape(-1, 4),
                    events=np.frombuffer(self.events, np.uint8).reshape(-1, 11),
                    lengths=np.asarray(self.lengths, np.uint16),
                    offsets=np.asarray(self.offsets, np.int64),
                    fields=fields, nrounds=self.nrounds)


def encode(games):
    """Convert ordered (Tenhou log ID, gzipped XML) pairs to compact features."""
    out = _Batch()
    for log_id, blob in games:
        tree = ET.fromstring(gzip.decompress(blob))
        un = tree.find("UN")
        names = [unquote(un.get(f"n{s}", "")) for s in range(4)]
        red = _RED[(int(tree.find("GO").get("type")) & 2) == 0]
        starts = [i for i, node in enumerate(tree) if node.tag == "INIT"]
        if not starts:
            raise ValueError(f"No rounds in {log_id}")
        for node in tree[:starts[0]]:
            if node.tag not in ("GO", "UN", "TAIKYOKU", "SHUFFLE", "BYE"):
                raise ValueError(f"Unexpected pre-round event {node.tag!r}")
        out.nrounds.append(len(starts))
        for index, (start, end) in enumerate(zip(starts, starts[1:] + [len(tree)]), 1):
            _round(tree[start:end], red, out, log_id, names, index)
    return out.finish()
