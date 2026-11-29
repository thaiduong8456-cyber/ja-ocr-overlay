#!/usr/bin/env python
"""Extract MT Framework ARC archives (PS3, big-endian).

Layout: magic "\\0CRA" | u16 version | u16 file_count | entries[80] | zlib data
Entry:  name[64] (backslash paths, NUL-padded) | u32 ext_hash | u32 comp_size
        | u32 size_and_flags | u32 offset

size_and_flags packs the decompressed size in the upper 29 bits and a flag in
the low 3 (2 = zlib). Verified against zlib's own output on game_common.arc:
field == (real_size << 3) | 2 for every entry.
"""
import struct, sys, zlib
from pathlib import Path

MAGIC = b"\x00CRA"
ENTRY = 80


def entries(data):
    if data[:4] != MAGIC:
        raise ValueError(f"not a PS3 MT Framework ARC (magic {data[:4]!r})")
    version, count = struct.unpack_from(">HH", data, 4)
    out = []
    for i in range(count):
        off = 8 + i * ENTRY
        raw = data[off:off + 64]
        name = raw.split(b"\x00", 1)[0].decode("ascii", "replace")
        ext_hash, comp, size_flags, pos = struct.unpack_from(">IIII", data, off + 64)
        out.append({"name": name, "ext": ext_hash, "comp": comp,
                    "size": size_flags >> 3, "flags": size_flags & 7,
                    "offset": pos})
    return version, out


def read(data, e):
    blob = data[e["offset"]:e["offset"] + e["comp"]]
    try:
        return zlib.decompress(blob)
    except zlib.error:
        return blob


def main():
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--out", type=Path, help="extract into this directory")
    ap.add_argument("--filter", default="", help="only names containing this")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    data = a.archive.read_bytes()
    version, es = entries(data)
    print(f"{a.archive.name}: version {version}, {len(es)} files", file=sys.stderr)
    hit = [e for e in es if a.filter in e["name"]]
    for e in hit:
        if a.list:
            print(f"{e['size']:>9} {e['ext']:08x} {e['name']}")
        if a.out:
            body = read(data, e)
            p = a.out / (e["name"].replace("\\", "/") + f".{e['ext']:08x}")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(body)
    print(f"{len(hit)} matched", file=sys.stderr)


if __name__ == "__main__":
    main()
