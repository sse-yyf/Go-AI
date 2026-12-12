"""Index a conservative subset of the public CWI SGF archive, without extracting it.

Source: https://homepages.cwi.nl/~aeb/go/games/games.tgz
Run from the project root. Counts refer to records passing the filters below.
"""

import hashlib
import json
import re
import tarfile
from collections import Counter
from datetime import date
from pathlib import Path


ARCHIVE = Path("data/raw/go_pro/CWI/cwi_games.tgz")
OUTPUT = Path("data/interim/go_pro/cwi_recent_index.jsonl")
CUTOFF = date(2026, 12, 11)
PROPERTY = re.compile(rb"([A-Z]+)\[((?:\\.|[^\]\\])*)\]", re.S)
MOVE = re.compile(rb";\s*([BW])\[((?:[a-s]{2})?|tt)\]")


def screen(data):
    header, separator, body = data.strip().partition(b";B[")
    if not separator or b"(" in body or b"AB[" in header or b"AW[" in header:
        return
    fields = dict(PROPERTY.findall(header))
    day = fields.get(b"DT", b"").split(b",")[0]
    if not re.fullmatch(rb"202[1-6]-\d\d-\d\d", day):
        return
    try:
        played = date.fromisoformat(day.decode())
    except ValueError:
        return
    if not date(2021, 10, 8) <= played <= CUTOFF:
        return
    if fields.get(b"SZ", b"19") != b"19" or fields.get(b"HA", b"0") != b"0":
        return
    if not all(fields.get(key) for key in (b"PB", b"PW", b"EV")):
        return
    if not re.fullmatch(rb"[BW]\+(?:R|Resign|T|Time|\d+(?:\.\d+)?)", fields.get(b"RE", b""), re.I):
        return
    sequence = separator + body
    moves = MOVE.findall(sequence)
    if len(moves) < 60 or len(moves) != sequence.count(b";"):
        return
    if any(color != (b"B" if i % 2 == 0 else b"W") for i, (color, _) in enumerate(moves)):
        return
    fingerprint = hashlib.sha256(b"|".join(color + point for color, point in moves)).hexdigest()

    def field(key):
        return fields.get(key, b"").decode("utf-8", errors="replace")

    return dict(date=played.isoformat(), black=field(b"PB"), white=field(b"PW"),
                black_rank=field(b"BR"), white_rank=field(b"WR"), event=field(b"EV"),
                result=field(b"RE"), komi=field(b"KM"), moves=len(moves), fingerprint=fingerprint)


def main():
    seen = set()
    counts = Counter()
    pro_counts = Counter()
    last = {}
    with tarfile.open(ARCHIVE, "r|gz") as archive, OUTPUT.open("w", encoding="utf-8") as output:
        for member in archive:
            if not member.isfile() or not member.name.lower().endswith(".sgf"):
                continue
            row = screen(archive.extractfile(member).read())
            if row is None or row["fingerprint"] in seen:
                continue
            seen.add(row["fingerprint"])
            row["member"] = member.name
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            year = row["date"][:4]
            counts[year] += 1
            if all(re.fullmatch(r"[1-9]p", row[key]) for key in ("black_rank", "white_rank")):
                pro_counts[year] += 1
            last[year] = max(last.get(year, ""), row["date"])
    for year in sorted(counts):
        print(year, counts[year], pro_counts[year], last[year])


if __name__ == "__main__":
    main()
