"""Replay complete four-player games into pre-action features and separate labels.

The decision table is scoped to discards, including forced discards for the
audit trail, and structural chi/pon reactions. Actual wins and kans are
processed as state transitions. No win probability or utility is estimated.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import combinations, product

import pyarrow as pa

if __package__:
    from .mj_adapters import Event, Round, iter_mleague, mleague_rounds, require, tenhou_rounds
    from .mj_shanten import shape
else:
    from mj_adapters import Event, Round, iter_mleague, mleague_rounds, require, tenhou_rounds
    from mj_shanten import shape


TAGS = ("opp_efficiency", "opp_riichi", "opp_call", "opp_push_fold", "opp_defense", "opp_endgame")
_TYPES = {
    pa.int8(): "seat round_wind round_number seat_wind dealer turn wall_remaining from_seat "
               "shanten_before shanten_after min_shanten current_rank",
    pa.int16(): "round_index honba kyotaku ukeire best_ukeire loss_u",
    pa.int32(): "event_order",
    pa.string(): "decision_type actual_action actual_tile draw_tile offered_tile actual_call",
    pa.list_(pa.int32()): "current_scores score_gaps",
    pa.list_(pa.int8()): "visible_tiles candidate_shanten genbutsu_mask",
    pa.list_(pa.int16()): "candidate_ukeire",
    pa.list_(pa.bool_()): "riichi_status",
    pa.list_(pa.string()): "hand_before hand_after river melds dora_indicators legal_actions "
                           "riichi_discards safe_discards",
    pa.bool_(): "is_menzen can_riichi can_chi can_pon declared_riichi missed_min_shanten "
                "hand_verified prefix_checked is_rinshan " + " ".join(TAGS),
}
SCHEMA = pa.schema([(name, dtype) for dtype, names in _TYPES.items() for name in names.split()])
KINDS = tuple(f"{k%9+1}{'mpsz'[k//9]}" for k in range(34))
RED = {16: "0m", 52: "0p", 88: "0s"}
OPEN = {"chi", "pon", "daiminkan"}
ENDS = {"ron", "tsumo", "ryukyoku"}
SEATS = range(4)


def _counts(tiles):
    c = [0]*34
    for t in tiles:
        c[t//4] += 1
    return c


def _options(counts, visible, legal):
    result = {}
    for kind in set(legal):
        counts[kind] -= 1
        h, improves = shape(bytes(counts))
        counts[kind] += 1
        # The tile leaves the hand but enters the river, so the observer's
        # visible multiset is identical under all discard alternatives.
        result[kind] = h, sum(4-visible[t] for t in improves)
    return result


def _banned(kind, offered, consumed):
    """Same-tile and opposite-end kuikae."""
    banned = {offered}
    if kind == "chi":
        low, high = sorted(consumed)
        if high-low == 1:
            banned.update(x for x in (low-1, high+1) if x//9 == offered//9)
    return banned


def _calls(hand, offered, left, can_kan):
    """Return possible meld types and consumed tile kinds, enforcing kuikae."""
    counts = _counts(hand)
    if counts[offered] >= 2:
        if sum(counts) > counts[offered]:
            yield "pon", (offered, offered)
        if can_kan and counts[offered] == 3:
            yield "daiminkan", (offered,)*3
    if not left or offered >= 27:
        return
    for start in range(offered-2, offered+1):
        if start//9 != offered//9 or (start+2)//9 != offered//9:
            continue
        pair = tuple(t for t in range(start, start+3) if t != offered)
        if all(counts[t] for t in pair):
            banned = _banned("chi", offered, pair)
            if any(n > (i in pair) and i not in banned for i, n in enumerate(counts)):
                yield "chi", pair


class _State:
    def __init__(self, r: Round):
        self.r = r
        require(all(h and len(h) == 13 for h in r.hands), "initial_hand_size")
        require(r.number in range(16) and r.dealer == r.number % 4, "dealer_mismatch")
        require(all(isinstance(x, int) for x in r.scores)
                and sum(r.scores) + 1000*r.deposits == 100000, "start_scores")
        self.hands = [hand.copy() for hand in r.hands]
        self.scores = r.scores.copy()
        self.kyotaku = r.deposits
        self.names = [RED.get(t, KINDS[t//4]) if r.aka else KINDS[t//4] for t in range(136)]
        self.public = [0]*34
        self.instances = Counter()
        self.supply = [0]*34
        for hand in self.hands:
            for t in hand:
                self.introduce(t)
        self.river, self.melds, self.dora = [], [], []
        self.genbutsu = [0]*34
        self.declared = [False]*4
        self.accepting = None
        self.menzen = [True]*4
        self.nmelds = [0]*4
        self.discards = [0]*4
        self.wall = 70
        self.kans = 0
        self.next_actor = r.dealer
        self.draw = None
        self.kan_draw = False
        self.rinshan = False
        self.after_call = False
        self.banned = set()
        self.last = None
        self.pending = {}
        self.rows = []
        self.ended = False

    def introduce(self, t):
        require(isinstance(t, int) and 0 <= t < 136, "invalid_tile")
        self.instances[t] += 1
        self.supply[t//4] += 1
        require(self.supply[t//4] <= 4, "fifth_copy")
        if self.r.tenhou or t in RED:
            require(self.instances[t] == 1, "duplicate_tile")

    def snapshot(self, actor, order):
        # Only the acting seat's concealed hand is read in the feature builder.
        hand = self.hands[actor]
        counts = _counts(hand)
        visible = [a+b for a, b in zip(self.public, counts)]
        require(max(visible) <= 4, "invalid_visible_count")
        score = self.scores[actor]
        rank = 1 + sum(s > score or (self.r.tenhou and s == score and i < actor)
                       for i, s in enumerate(self.scores))
        return dict(
            round_index=self.r.index, event_order=order, seat=actor,
            round_wind=self.r.number//4+1, round_number=self.r.number%4+1,
            seat_wind=(actor-self.r.dealer)%4+1, dealer=self.r.dealer,
            honba=self.r.honba, kyotaku=self.kyotaku,
            current_scores=self.scores.copy(), score_gaps=[s-score for s in self.scores],
            current_rank=rank, turn=self.discards[actor]+1, wall_remaining=self.wall,
            hand_before=[self.names[t] for t in sorted(hand)],
            is_menzen=self.menzen[actor], shanten_before=shape(bytes(counts))[0],
            river=self.river.copy(), visible_tiles=visible, riichi_status=self.declared.copy(),
            dora_indicators=self.dora.copy(),
            melds=[f"{p}:{kind}:{source}:{''.join(self.names[t] for t in tiles)}"
                   for p, kind, source, tiles in self.melds],
            can_chi=False, can_pon=False, can_riichi=False, prefix_checked=False,
            **dict.fromkeys(TAGS, False),
        )

    def discard(self, ev):
        who, tile = ev.actor, ev.tile
        require(who == self.next_actor and (self.draw is not None or self.after_call),
                "discard_order")
        require(tile in self.hands[who], "discard_not_in_hand")
        before = self.hands[who].copy()
        require(len(before) == 14 - 3*self.nmelds[who], "discard_hand_size")
        locked = self.declared[who]
        require(not locked or tile == self.draw, "forced_discard_mismatch")
        require(tile//4 not in self.banned, "kuikae")
        row = self.snapshot(who, ev.order)
        draw = self.names[self.draw] if self.draw is not None else None
        names = {self.names[t]: t//4 for t in sorted(before) if t//4 not in self.banned}
        if locked:
            names = {draw: self.draw//4}
        options = _options(_counts(before), row["visible_tiles"], names.values())
        h, u = options[tile//4]
        best = min(v[0] for v in options.values())
        best_u = max(v[1] for v in options.values() if v[0] == best)
        free = not locked and not self.after_call and len(names) >= 2
        eligible = (self.menzen[who] and not locked and
                    (self.wall >= 4 and self.scores[who] >= 1000 if self.r.tenhou else self.wall >= 1))
        ready = [n for n, k in names.items() if eligible and options[k][0] == 0]
        require(not ev.declare or self.names[tile] in ready, "illegal_riichi")
        threats = sum(1 << p for p in SEATS if p != who and self.declared[p])
        safe = [n for n, k in names.items() if threats and self.genbutsu[k] & threats == threats]
        dtype = "forced" if locked else ("post_call" if self.after_call else "discard")
        if self.rinshan:
            dtype = "forced" if locked else "rinshan"
        row.update(
            decision_type=dtype, draw_tile=draw, is_rinshan=self.rinshan,
            legal_actions=list(names), candidate_shanten=[options[k][0] for k in names.values()],
            candidate_ukeire=[options[k][1] for k in names.values()],
            genbutsu_mask=[self.genbutsu[k] & threats for k in names.values()],
            riichi_discards=ready, safe_discards=safe, can_riichi=bool(ready),
            opp_efficiency=(free and not self.rinshan and self.r.number < 4
                            and row["turn"] <= 6 and not threats),
            opp_riichi=bool(ready), opp_push_fold=free and bool(threats),
            opp_defense=free and bool(safe), opp_endgame=free and self.r.number >= 6,
            declared_riichi=ev.declare, actual_action="riichi" if ev.declare else "discard",
            actual_tile=self.names[tile], min_shanten=best, shanten_after=h, ukeire=u,
            missed_min_shanten=h != best, best_ukeire=best_u,
            loss_u=best_u-u if h == best and len(names) >= 2 else None,
        )
        self.hands[who].remove(tile)
        after = self.hands[who]
        # M.League supplies independent post-discard hands. Tenhou supplies
        # physical identities, so also check the public/private tile ledger.
        reported = list(ev.after) if ev.after is not None else after
        require(sorted(reported+[tile]) == sorted(before), "after_hand_mismatch")
        self.public[tile//4] += 1
        require([sum(v) for v in zip(self.public, _counts(after))] == row["visible_tiles"],
                "after_visible_mismatch")
        row.update(hand_after=[self.names[t] for t in sorted(after)], hand_verified=True)
        self.rows.append(row)
        self.discards[who] += 1
        self.river.append(f"{who}:{self.names[tile]}{'*' if ev.declare else ''}")
        self.genbutsu[tile//4] |= (1 << who) | threats
        if ev.declare:
            self.declared[who] = True
            self.accepting = who
        self.next_actor = (who+1) % 4
        self.last = ev
        self.draw = None
        self.after_call = self.rinshan = False
        self.banned.clear()
        if self.wall:
            self.reactions(ev)

    def reactions(self, ev):
        # Freeze the decision *before* observing a subsequent draw, claim or
        # ending. Resolution changes only actual_action on these rows.
        for who in SEATS:
            if who == ev.actor or self.declared[who]:
                continue
            hand = self.hands[who]
            offers = list(_calls(hand, ev.tile//4, who == self.next_actor, self.kans < 4))
            if not offers:
                continue
            actions = set()
            for kind, group in offers:
                choices = [[t for t in hand if t//4 == k] for k in set(group)]
                # Pon/kan may consume a mixture of red and ordinary fives.
                if kind != "chi":
                    variants = combinations(choices[0], len(group))
                else:
                    variants = product(*choices)
                for variant in variants:
                    actions.add(kind + ":" + "".join(self.names[t] for t in sorted(variant)))
            row = self.snapshot(who, ev.order)
            row.update(
                decision_type="call", from_seat=ev.actor, offered_tile=self.names[ev.tile],
                legal_actions=["pass"]+sorted(actions), opp_call=True,
                can_chi=any(k == "chi" for k, _ in offers),
                can_pon=any(k == "pon" for k, _ in offers), actual_action="unknown",
            )
            self.pending[who] = row
            self.rows.append(row)

    def resolve(self, ev):
        if ev.kind in OPEN:
            require(ev.actor in self.pending, "ineligible_call")
        for who, row in self.pending.items():
            if ev.kind in OPEN and who == ev.actor:
                action = ev.kind + ":" + "".join(self.names[t] for t in sorted(ev.consumed))
                require(action in row["legal_actions"], "invalid_meld_tiles")
                row["actual_action"] = ev.kind
                row["actual_call"] = action
            elif ev.kind in ("draw", "chi"):
                row["actual_action"] = "pass"
            # Ron, aborts, and preemption by pon/kan remain unknown.
        self.pending.clear()

    def accept(self, actor):
        require(self.accepting == actor, "unexpected_riichi_acceptance")
        self.scores[actor] -= 1000
        self.kyotaku += 1
        self.accepting = None

    def meld(self, ev):
        who, kind, tile = ev.actor, ev.kind, ev.tile
        hand = self.hands[who]
        if kind in OPEN:
            require(self.last and self.last.kind == "discard" and self.last.tile == tile
                    and self.last.actor == ev.source, "call_source_mismatch")
            self.menzen[who] = False
        else:
            require(self.draw is not None and who == self.next_actor, "kan_order")
        for t in ev.consumed:
            require(t in hand, "meld_not_in_hand")
            hand.remove(t)
            self.public[t//4] += 1
        if kind == "kakan":
            match = next((i for i, (p, k, _, tiles) in enumerate(self.melds)
                          if p == who and k == "pon" and tiles[0]//4 == tile//4), None)
            require(match is not None, "kakan_without_pon")
            p, _, source, tiles = self.melds[match]
            self.melds[match] = (p, kind, source, tiles+(tile,))
        else:
            tiles = ev.consumed if kind == "ankan" else (tile,)+ev.consumed
            self.melds.append((who, kind, ev.source, tiles))
            self.nmelds[who] += 1
        self.after_call = kind in {"chi", "pon"}
        if self.after_call:
            self.banned = _banned(kind, tile//4, [t//4 for t in ev.consumed])
        else:
            require(self.kans < 4 and self.wall > 0, "illegal_kan")
            if kind == "ankan":
                require(len(ev.consumed) == 4 and all(t//4 == tile//4 for t in ev.consumed),
                        "invalid_ankan")
            self.kans += 1
            self.kan_draw = True
        require(len(hand) == 13 - 3*self.nmelds[who] + int(self.after_call), "meld_hand_size")
        self.draw = None
        self.rinshan = False
        self.next_actor = who
        self.last = ev

    def step(self, ev: Event):
        require(not self.ended or ev.kind == "ron", "after_round_end")
        if ev.kind == "dora":
            self.introduce(ev.tile)
            self.public[ev.tile//4] += 1
            self.dora.append(self.names[ev.tile])
            return
        if ev.kind == "accept":
            self.accept(ev.actor)
            return
        require(bool(self.dora), "missing_dora")
        if ev.kind in OPEN or ev.kind == "draw" or ev.kind in ENDS:
            self.resolve(ev)
            if self.accepting is not None and ev.kind not in ENDS:
                require(not self.r.tenhou, "missing_riichi_acceptance")
                self.accept(self.accepting)
        if ev.kind == "draw":
            require(self.draw is None and not self.after_call and self.next_actor == ev.actor,
                    "draw_order")
            self.wall -= 1
            require(self.wall >= 0 and ev.wall in (None, self.wall), "wall_mismatch")
            self.introduce(ev.tile)
            self.draw = ev.tile
            self.hands[ev.actor].append(ev.tile)
            self.rinshan, self.kan_draw = self.kan_draw, False
            self.last = ev
        elif ev.kind == "discard":
            self.discard(ev)
        elif ev.kind in OPEN or ev.kind in ("ankan", "kakan"):
            self.meld(ev)
        elif ev.kind in ENDS:
            if ev.kind != "ryukyoku":
                require(self.last and self.last.tile == ev.tile, "win_tile_mismatch")
                if ev.kind == "tsumo":
                    require(self.draw == ev.tile and self.last.actor == ev.actor, "tsumo_origin")
                else:
                    require(self.last.kind in ("discard", "kakan", "ankan")
                            and self.last.actor == ev.source, "ron_origin")
                if ev.after is not None:
                    won = self.hands[ev.actor].copy()
                    if ev.kind == "ron" and len(ev.after) == len(won)+1:
                        won.append(ev.tile)
                    require(sorted(won) == sorted(ev.after), "winning_hand_mismatch")
            self.ended = True
        else:
            raise ValueError("unexpected_action")


def _run(r, events):
    state = _State(r)
    for ev in events:
        state.step(ev)
    return state


def _replay(rounds, check_prefix):
    require(bool(rounds), "empty_game")
    result = []
    for r in rounds:
        require(all(a.order < b.order for a, b in zip(r.events, r.events[1:])), "event_order")
        state = _run(r, r.events)
        require(state.ended, "unfinished_round")
        if check_prefix and state.rows:
            # Verify the first twelve discards per round. The second run
            # receives no response to the last discard or settlement.
            choices = [i for i, e in enumerate(r.events) if e.kind == "discard"]
            cut = choices[min(len(choices), 12)-1]
            order = r.events[cut].order
            truncated = replace(r, events=r.events[:cut+1])
            repeated = _run(truncated, truncated.events).rows
            expected = [row for row in state.rows if row["event_order"] <= order]
            require(len(repeated) == len(expected), "prefix_length")
            for past, full in zip(repeated, expected):
                if past["event_order"] == order and past["decision_type"] == "call":
                    full_for_check = {**full, "actual_action": "unknown"}
                    full_for_check.pop("actual_call", None)
                else:
                    full_for_check = full
                if past != full_for_check:
                    raise RuntimeError("prefix_mismatch")
                full["prefix_checked"] = True
        result.extend(state.rows)
    return result


def replay_tenhou(blob: bytes, check_prefix: bool = False) -> list[dict]:
    try:
        rounds = tenhou_rounds(blob)
    except KeyError as error:
        raise ValueError("missing_xml_field") from error
    return _replay(rounds, check_prefix)


def replay_mleague(payload, check_prefix: bool = False) -> list[dict]:
    try:
        rounds = mleague_rounds(payload)
    except KeyError as error:
        raise ValueError("unseated_player") from error
    return _replay(rounds, check_prefix)

