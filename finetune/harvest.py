#!/usr/bin/env python
"""Cut real labelled line crops out of the regression screenshots.

The label must not come from the model being trained, so: detect lines, read
each crop with MeikiOCR (a reader whose errors are uncorrelated with
EasyOCR's), then use that reading only to *locate* the crop inside the page's
hand transcription. The label is the matched span of the transcription, never
the OCR output. Crops that cannot be placed confidently are dropped rather
than guessed -- a wrong label here teaches the exact mistake we are removing.
"""
import argparse, json, re, unicodedata
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
TEST = HERE.parent / "testdata"


def norm(s):
    # Whitespace only. Punctuation used to be stripped here too, which made
    # dropped 。 and 、 invisible to every number this project reported -- and,
    # because harvest.py labels crops with norm(truth), it actively taught the
    # recogniser to omit them. NFKC still folds fullwidth forms, so （ and ，
    # score the same as ( and , .
    return re.sub(r"\s", "", unicodedata.normalize("NFKC", s))


def best_span(pat, text):
    """Lowest-cost alignment of `pat` anywhere in `text`; returns (cost, i, j)."""
    if not pat:
        return 1e9, 0, 0
    n, m = len(pat), len(text)
    prev = [(0, j) for j in range(m + 1)]            # (cost, start index)
    for i in range(1, n + 1):
        cur = [(i, 0)]
        for j in range(1, m + 1):
            sub = (prev[j - 1][0] + (pat[i - 1] != text[j - 1]), prev[j - 1][1])
            dele = (prev[j][0] + 1, prev[j][1])
            ins = (cur[j - 1][0] + 1, cur[j - 1][1])
            cur.append(min(sub, dele, ins))
        prev = cur
    end = min(range(m + 1), key=lambda j: prev[j][0])
    return prev[end][0], prev[end][1], end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pages", nargs="*", default=["page04", "page06", "page07"])
    ap.add_argument("--out", type=Path, default=HERE / "real")
    ap.add_argument("--max-cost", type=float, default=0.34,
                    help="reject a crop whose reading is further than this "
                         "(as a fraction of its length) from the transcription")
    a = ap.parse_args()

    import easyocr, meikiocr
    det = easyocr.Reader(["ja", "en"], gpu=True, verbose=False)
    rec = meikiocr.MeikiOCR()
    a.out.mkdir(parents=True, exist_ok=True)
    index, kept, seen = [], 0, 0
    for page in a.pages:
        img = Image.open(TEST / f"{page}.png").convert("RGB")
        truth = norm((TEST / f"{page}.txt").read_text(encoding="utf-8"))
        arr = np.array(img)
        boxes = det.detect(arr)[0][0]
        for k, (x0, x1, y0, y1) in enumerate(boxes):
            seen += 1
            x0, y0 = max(0, int(x0) - 2), max(0, int(y0) - 2)
            x1, y1 = min(img.width, int(x1) + 2), min(img.height, int(y1) + 2)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            crop = img.crop((x0, y0, x1, y1))
            bgr = np.asarray(crop.convert("RGB"))[:, :, ::-1]
            blocks = rec.run_ocr(bgr, det_threshold=0.3, rec_threshold=0.3)
            read = norm("".join((b.get("text") or "") for b in blocks))
            if not read:
                continue
            cost, i, j = best_span(read, truth)
            if cost > a.max_cost * max(len(read), 1):
                continue
            label = truth[i:j]
            if not label:
                continue
            name = f"{page}_{k:03d}.png"
            crop.convert("L").save(a.out / name)
            index.append({"file": name, "text": label, "page": page,
                          "box": [x0, y0, x1, y1], "align_cost": cost})
            kept += 1
        print(f"{page}: {kept} kept so far")
    (a.out / "labels.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{kept} crops kept of {seen} detections -> {a.out}/labels.json")


if __name__ == "__main__":
    main()
