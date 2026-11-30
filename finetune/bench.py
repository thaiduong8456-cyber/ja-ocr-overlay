#!/usr/bin/env python
"""Character error rate of a recognizer over labelled crops, real or synthetic.

This measures RECOGNITION only -- fixed crops, no detection and no layout --
so it is not comparable to score.py's page CER. It is the number the weights
can actually move.
"""
import argparse, json, re, unicodedata
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent


def norm(s):
    # Whitespace only. Punctuation used to be stripped here too, which made
    # dropped 。 and 、 invisible to every number this project reported -- and,
    # because harvest.py labels crops with norm(truth), it actively taught the
    # recogniser to omit them. NFKC still folds fullwidth forms, so （ and ，
    # score the same as ( and , .
    return re.sub(r"\s", "", unicodedata.normalize("NFKC", s))


def cer(ref, hyp):
    ref, hyp = norm(ref), norm(hyp)
    if not ref:
        return 0, 0
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        cur = [i]
        for j, b in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1], len(ref)


def load_real(d):
    d = Path(d)
    items = json.loads((d / "labels.json").read_text(encoding="utf-8"))
    return [(Image.open(d / it["file"]).convert("L"), it["text"]) for it in items]


def load_synth(n, seed=7):
    from synth import Synth
    s = Synth(seed=seed)
    return [s.render() for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=Path, action="append", default=[])
    ap.add_argument("--synth", type=int, default=0)
    ap.add_argument("--model", type=Path, help="a fine-tuned checkpoint")
    ap.add_argument("--charset", type=Path)
    a = ap.parse_args()

    from recog import Recognizer
    rec = Recognizer(model=a.model, charset=a.charset)
    sets = [(str(p), load_real(p)) for p in a.real]
    if a.synth:
        sets.append((f"synthetic n={a.synth}", load_synth(a.synth)))
    for name, data in sets:
        d = n = 0
        worst = []
        for im, label in data:
            hyp = rec.read(im)
            e, ln = cer(label, hyp)
            d += e; n += ln
            if e:
                worst.append((e, label, hyp))
        worst.sort(reverse=True)
        print(f"{name:28} CER {d/max(n,1)*100:6.2f}%  ({d} of {n} chars, "
              f"{len(data)} crops)")
        for e, lab, hyp in worst[:5]:
            print(f"      {e:3d}  {lab[:34]!r}")
            print(f"           -> {hyp[:34]!r}")


if __name__ == "__main__":
    main()
