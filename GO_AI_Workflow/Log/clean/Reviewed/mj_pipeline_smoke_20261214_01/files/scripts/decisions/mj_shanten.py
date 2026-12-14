"""Exact shape distance and improving draws for one concealed suit at a time.

A complete target has k melds and a possible pair. Its overlap with the
current hand is the number of tiles one can keep. The minimum missing count
across targets, minus one, is shanten. A draw improves iff some optimal
target still needs that tile. Bit sets represent all targets simultaneously.
"""

from functools import lru_cache


@lru_cache(maxsize=2)
def _targets(width):
    # A nibble per rank. Each step adds at most three copies to at most
    # four existing tiles, so invalid combinations cannot carry to a rank.
    units = [1 << (4*i) for i in range(width)]
    melds = [3*x for x in units]
    if width == 9:
        melds += [sum(units[i:i+3]) for i in range(7)]
    by_shape = [{0}, {2*x for x in units}]
    for index in range(2, 10):
        by_shape.append({
            previous + meld for previous in by_shape[index-2] for meld in melds
            if all(((previous+meld) >> (4*i)) & 15 <= 4 for i in range(width))
        })
    # Give each target one bit. Store thresholds for holding one to four
    # copies of each rank and a mask for each (meld count, pair) category.
    offset = 0
    groups = []
    size = (sum(map(len, by_shape))+7)//8
    flags = [[bytearray(size) for _ in range(4)] for _ in units]
    for targets in by_shape:
        groups.append(((1 << len(targets))-1) << offset)
        for t in targets:
            for i in range(width):
                for j in range((t >> (4*i)) & 15):
                    flags[i][j][offset//8] |= 1 << (offset % 8)
            offset += 1
    return groups, [[int.from_bytes(b, "little") for b in masks] + [0] for masks in flags]


@lru_cache(maxsize=32768)
def _suit(c):
    groups, flags = _targets(len(c))
    at_least = [sum(groups)]
    for rank, count in enumerate(c):
        for j in range(count):
            accepts = flags[rank][j]
            at_least.append(0)
            for k in range(len(at_least)-1, 0, -1):
                at_least[k] |= at_least[k-1] & accepts
    result = []
    for group in groups:
        for score in range(len(at_least)-1, -1, -1):
            best = group & at_least[score]
            if best:
                mask = sum(1 << i for i, n in enumerate(c) if best & flags[i][n])
                result.append((score, mask))
                break
    return tuple(result)


@lru_cache(maxsize=8192)
def _combine(a, b, offset, limit):
    # Odd indices require the unique pair. Adding two odd indices would
    # create two pairs, so only consider it when at most one is odd.
    out = [(-1, 0)] * (limit+1)
    for i, (x, m) in enumerate(a[:limit+1]):
        for j in range(0, limit-i+1, 2 if i & 1 else 1):
            y, n = b[j]
            prev, old = out[i+j]
            if x+y >= prev:
                bits = m | (n << offset)
                out[i+j] = (x+y, bits if x+y > prev else old | bits)
    return tuple(out)


ORPHANS = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


@lru_cache(maxsize=65536)
def shape(counts: bytes):
    """Return shanten and a tuple of improving kinds in the 34-tile encoding."""
    total = sum(counts)
    need = total//3
    target = 2*need + 1
    first = _combine(_suit(counts[:9]), _suit(counts[9:18]), 9, target)
    second = _combine(_suit(counts[18:27]), _suit(counts[27:]), 9, target)
    kept, mask = _combine(first, second, 18, target)[target]
    h = 3*need + 1 - kept
    if total >= 13:
        distinct = sum(n > 0 for n in counts)
        pairs = sum(n >= 2 for n in counts)
        seven = 6 - pairs + max(0, 7-distinct)
        if seven <= h:
            extra = sum(1 << i for i, n in enumerate(counts) if n == 1 or (not n and distinct < 7))
            mask = extra if seven < h else mask | extra
            h = seven
        pair = any(counts[i] >= 2 for i in ORPHANS)
        orphans = 13 - sum(counts[i] > 0 for i in ORPHANS) - pair
        if orphans <= h:
            extra = sum(1 << i for i in ORPHANS if not counts[i] or not pair)
            mask = extra if orphans < h else mask | extra
            h = orphans
    return h, tuple(i for i in range(34) if mask & (1 << i))

