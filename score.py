#!/usr/bin/env python
"""Score page OCR against a transcription of the same screenshot.

    $ENV score.py                 # every pair in testdata/
    $ENV score.py testdata/page05.png --en

Each testdata/<name>.png has a <name>.txt holding what the page actually says,
transcribed by eye. The script runs page mode over the image, concatenates the
Japanese of every block, and reports the character error rate against the
transcription. Spacing and punctuation are normalised away (NFKC, then strip
whitespace and commas/periods), so this measures reading accuracy, not layout.
"""
import argparse
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = sys.executable


def norm(s):
    # Whitespace only. Punctuation used to be stripped here too, which made
    # dropped 。 and 、 invisible to every number this project reported -- and,
    # because harvest.py labels crops with norm(truth), it actively taught the
    # recogniser to omit them. NFKC still folds fullwidth forms, so （ and ，
    # score the same as ( and , .
    return re.sub(r"\s", "", unicodedata.normalize("NFKC", s))


def infix_distance(pat, text):
    """Edit distance of `pat` against the closest substring of `text`.

    Scored paragraph by paragraph rather than over the whole page, because
    block ORDER is a layout question, not a reading one: page 06 interleaves
    screenshot captions with the panels below them, so a correctly read page
    comes out in a different order than it is read on screen. A whole-page
    edit distance charges twice for every such move and drowns the real
    misreads. A free prefix (row of zeros) and free suffix (min of last row)
    make the match position-independent.
    """
    if not pat:
        return 0
    prev = [0] * (len(text) + 1)
    for i, ca in enumerate(pat, 1):
        cur = [i]
        for j, cb in enumerate(text, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return min(prev)


def run_page(img, extra=()):
    with tempfile.NamedTemporaryFile(suffix=".md", delete=False) as fh:
        out = Path(fh.name)
    cmd = [ENV, str(HERE / "overlay.py"), "page", "--image", str(img),
           "--out", str(out), *extra]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    ja, en = [], []
    for line in out.read_text(encoding="utf-8").splitlines():
        if line.startswith("**JA**"):
            ja.append(line[7:].strip())
        elif line.startswith("**EN**"):
            en.append(line[7:].strip())
    out.unlink()
    return ja, en


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*", type=Path)
    ap.add_argument("--en", action="store_true", help="also print the English")
    ap.add_argument("--detail", action="store_true",
                    help="print each paragraph that did not match exactly")
    ap.add_argument("--ocr", choices=["easy", "sb4", "manga", "meiki"], default=None,
                    help="score a different OCR engine (default: overlay.py's)")
    ap.add_argument("--no-fixes", action="store_true",
                    help="score the model without the correction map")
    args = ap.parse_args()
    images = args.images or sorted((HERE / "testdata").glob("*.png"))
    worst = 0.0
    for img in images:
        truth = img.with_suffix(".txt")
        if not truth.exists():
            print(f"{img.name}: no transcription next to it, skipped")
            continue
        extra = (("--ocr", args.ocr) if args.ocr else ()) \
            + (("--no-fixes",) if args.no_fixes else ())
        ja, en = run_page(img, extra)
        got = norm("".join(ja))
        paras = [norm(l) for l in truth.read_text(encoding="utf-8").splitlines()
                 if norm(l)]
        scored = [(infix_distance(p, got), p) for p in paras]
        d = sum(x for x, _ in scored)
        n = sum(len(p) for p in paras)
        cer = d / n * 100
        worst = max(worst, cer)
        extra = len(got) - n
        print(f"{img.name:14} CER {cer:5.2f}%  ({d} of {n} chars, "
              f"{len(ja)} blocks, {extra:+d} chars vs transcription)")
        if args.detail:
            for dist, para in scored:
                if dist:
                    print(f"   {dist:3d} wrong in: {para[:70]}")
        if args.en:
            for i, t in enumerate(en, 1):
                print(f"   {i:2d}. {t}")
    return 1 if worst > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
