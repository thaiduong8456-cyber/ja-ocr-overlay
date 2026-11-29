#!/usr/bin/env python
"""Pull Japanese strings out of MT Framework GMD message files.

The PS3 GMD header is big-endian ("\\0DMG"), and its label/bucket tables are
not needed here: this builds a *corpus*, not a translation patch, so it scans
for NUL-terminated UTF-8 runs and keeps the ones containing Japanese. Game
markup (<ICON>, speaker tags, 0x01-0x1f control bytes) is stripped.
"""
import re, sys, unicodedata
from pathlib import Path

JA = re.compile(r"[぀-ヿ一-鿿]")
MARKUP = re.compile(r"<[^>]{0,24}>")


def strings(blob, min_len=2):
    out = []
    for part in blob.split(b"\x00"):
        if len(part) < min_len:
            continue
        try:
            s = part.decode("utf-8")
        except UnicodeDecodeError:
            continue
        s = MARKUP.sub("", s)
        s = "".join(c for c in s if unicodedata.category(c)[0] != "C" or c == "\n")
        for line in s.split("\n"):
            line = line.strip()
            if line and JA.search(line):
                out.append(line)
    return out


def main():
    seen, total = {}, 0
    for p in sorted(Path(sys.argv[1]).rglob("*")):
        if not p.is_file():
            continue
        got = strings(p.read_bytes())
        total += len(got)
        for s in got:
            seen.setdefault(s, p.name)
    for s in seen:
        print(s)
    print(f"{len(seen)} unique of {total} strings", file=sys.stderr)


if __name__ == "__main__":
    main()
