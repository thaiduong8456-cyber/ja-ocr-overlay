#!/usr/bin/env python3
"""Real-time Japanese screen OCR + JA->EN translation panel.

Subcommands:
  calibrate   pick the subtitle region by dragging on a screenshot
  probe       report which capture backend works on this compositor
  run         start the always-on-top translation panel
"""
import argparse, io, json, os, queue, re, subprocess, sys, tempfile, threading, time
from pathlib import Path

CONFIG = Path.home() / ".config" / "ja-ocr-overlay" / "config.json"
DEFAULT_LOG = Path.home() / ".cache" / "ja-ocr-overlay" / "session.log"
CORRECTIONS = Path.home() / ".config" / "ja-ocr-overlay" / "corrections.json"
# Only re-read a light-on-dark detection (see EasyReader.reread_inverted) when
# the upright read came back under this confidence. Tuned on testdata/; see the
# sweep in the README. Override with JAOCR_INVERT_BELOW to re-tune.
INVERT_BELOW = float(os.environ.get("JAOCR_INVERT_BELOW", "0.35"))
# ...and only when the detection is a short label rather than a long strip.
# Re-detecting inside a wide crop re-segments it, which on dense button rows
# merges neighbouring labels into one block and loses the paragraph boundary.
INVERT_MAX_ASPECT = float(os.environ.get("JAOCR_INVERT_MAX_ASPECT", "8"))
# Accept the inverted read only when it is dramatically more confident than the
# upright one: at least INVERT_GAIN times it, and INVERT_MIN_LIFT above it.
INVERT_GAIN = float(os.environ.get("JAOCR_INVERT_GAIN", "2.0"))
INVERT_MIN_LIFT = float(os.environ.get("JAOCR_INVERT_MIN_LIFT", "0.05"))
GLOSSARY = Path.home() / ".config" / "ja-ocr-overlay" / "glossary.json"
OCR_MODEL = "kha-white/manga-ocr-base"
MT_MODELS = ["facebook/nllb-200-distilled-600M", "Helsinki-NLP/opus-mt-ja-en"]


# ---------------------------------------------------------------- config
def load_cfg():
    if CONFIG.exists():
        return json.loads(CONFIG.read_text())
    return {}


def save_cfg(cfg):
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(cfg, indent=2))
    print(f"saved {CONFIG}")


# ---------------------------------------------------------------- capture
class Capturer:
    """Grabs a screen region. Tries fast X11 first, falls back to Spectacle."""

    def __init__(self, region, backend="auto"):
        self.region = region  # (x, y, w, h)
        self.backend = backend
        self._sct = None
        self._tmp = Path(tempfile.mkdtemp(prefix="jaocr-")) / "shot.png"
        if backend == "auto":
            self.backend = self._pick()
            print(f"capture backend: {self.backend}")

    # -- backends
    def _grab_mss(self, region=None):
        from PIL import Image
        import mss
        if self._sct is None:
            self._sct = mss.MSS()
        x, y, w, h = region or self.region
        s = self._sct.grab({"left": x, "top": y, "width": w, "height": h})
        return Image.frombytes("RGB", s.size, s.bgra, "raw", "BGRX")

    def _grab_spectacle(self, region=None):
        from PIL import Image
        subprocess.run(["spectacle", "-b", "-n", "-f", "-o", str(self._tmp)],
                       check=True, timeout=20,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        img = Image.open(self._tmp).convert("RGB")
        if region is None:
            region = self.region
        if region:
            x, y, w, h = region
            img = img.crop((x, y, x + w, y + h))
        return img

    def _pick(self):
        """A backend is usable only if it returns a non-uniform image."""
        import numpy as np
        for name, fn in (("mss", self._grab_mss), ("spectacle", self._grab_spectacle)):
            try:
                img = fn(self.region or (0, 0, 400, 300))
                if float(np.asarray(img, dtype="float32").std()) > 1.0:
                    return name
                print(f"  {name}: returned a blank frame, skipping")
            except Exception as e:
                print(f"  {name}: {type(e).__name__}: {e}")
        raise SystemExit("no working capture backend found")

    def grab(self, region=None):
        return (self._grab_mss if self.backend == "mss" else self._grab_spectacle)(region)

    def full(self):
        return self.grab(region=None) if self.backend == "spectacle" else self._grab_mss(
            self._screen_box())

    def _screen_box(self):
        import mss
        if self._sct is None:
            self._sct = mss.MSS()
        m = self._sct.monitors[0]
        return (m["left"], m["top"], m["width"], m["height"])


# ---------------------------------------------------------------- line split
def split_lines(img, max_lines=12, min_h=9, gap=6, pad=3):
    """Cut a crop into horizontal text bands.

    manga-ocr reads ONE block of text per call, so a region holding several
    lines must be fed to it one line at a time. Bands are found from per-row
    horizontal gradient energy, which works for light-on-dark and dark-on-light
    text alike, and ignores flat areas of artwork.

    Returns [] when the crop looks like a single block (or like no text at all),
    which tells the caller to read it whole.
    """
    import numpy as np
    g = np.asarray(img.convert("L"), dtype="float32")
    if g.shape[0] < min_h * 2 or g.shape[1] < 8:
        return []
    merged = line_bands(img, min_h=min_h, gap=gap)
    if len(merged) < 2 or len(merged) > max_lines:
        return []
    h = img.size[1]
    return [img.crop((0, max(0, a - pad), img.size[0], min(h, b + pad)))
            for a, b in merged]


def _runs(flags, gap, min_len):
    """Contiguous True runs in `flags`, merged across gaps, filtered by length."""
    runs, start = [], None
    for i, v in enumerate(flags):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(flags)])
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [r for r in merged if r[1] - r[0] >= min_len]


def line_bands(img, min_h=9, gap=6):
    """[y0, y1] of each horizontal text band in the crop."""
    import numpy as np
    g = np.asarray(img.convert("L"), dtype="float32")
    if g.shape[0] < min_h * 2 or g.shape[1] < 8:
        return []
    energy = np.abs(np.diff(g, axis=1)).mean(axis=1)
    if float(energy.max()) <= 0.0:
        return []
    thr = max(float(energy.mean()) * 0.60, float(energy.max()) * 0.12)
    return _runs(energy > thr, gap, min_h)


def column_bands(img, min_w=60, gap=22):
    """[x0, x1] of each vertical text column -- wide low-energy gutters split them."""
    import numpy as np
    g = np.asarray(img.convert("L"), dtype="float32")
    if g.shape[1] < min_w * 2:
        return [[0, img.size[0]]]
    energy = np.abs(np.diff(g, axis=0)).mean(axis=0)
    if float(energy.max()) <= 0.0:
        return [[0, img.size[0]]]
    thr = max(float(energy.mean()) * 0.45, float(energy.max()) * 0.08)
    cols = _runs(energy > thr, gap, min_w)
    return cols or [[0, img.size[0]]]


def split_wide(crop, target=10.0, search=16):
    """Cut a very wide line into parts at the gaps between glyphs.

    manga-ocr resizes every input to a square, so a 500x30 line is squashed
    ~17:1 and the tail turns into invented text. Splitting to roughly `target`
    aspect fixes it. Cuts land on the lowest-ink column near each boundary, so
    no glyph is sliced and nothing is duplicated (an overlap would be).
    """
    import numpy as np
    w, h = crop.size
    if h < 1 or w / h <= target * 1.4:
        return [crop]
    n = max(2, round((w / h) / target))
    g = np.asarray(crop.convert("L"), dtype="float32")
    if h < 2:
        return [crop]
    energy = np.abs(np.diff(g, axis=0)).mean(axis=0)
    cuts = []
    for i in range(1, n):
        nominal = int(w * i / n)
        lo, hi = max(1, nominal - search), min(w - 1, nominal + search)
        cuts.append(lo + int(np.argmin(energy[lo:hi])) if hi > lo else nominal)
    bounds = [0] + cuts + [w]
    return [crop.crop((bounds[i], 0, bounds[i + 1], h))
            for i in range(len(bounds) - 1)]


# ---------------------------------------------------------------- corrections
def load_corrections(path=CORRECTIONS):
    """Compile the whole-word OCR fix list, longest key first.

    A key that is a prefix of its own value (a truncated reading) gets a
    negative lookahead for the missing tail, so an already-correct word is
    left alone instead of growing a duplicate suffix.
    """
    path = Path(path).expanduser()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"corrections: ignoring {path} ({type(e).__name__}: {e})")
        return []
    table = data.get("map", data) if isinstance(data, dict) else {}
    pairs = [(k, v) for k, v in table.items()
             if isinstance(k, str) and isinstance(v, str) and k and not k.startswith("_")]
    out = []
    for k, v in sorted(pairs, key=lambda kv: -len(kv[0])):
        pat = re.escape(k)
        if v.startswith(k) and len(v) > len(k):
            pat += "(?!" + re.escape(v[len(k):]) + ")"
        out.append((re.compile(pat), v, k))
    return out


def load_glossary(path=GLOSSARY):
    """Game terms to splice into the Japanese before translating.

    NLLB copies a plain English word straight through (bracketed forms such as
    <emblem> get stripped), so the term itself is the placeholder. Longest key
    first, so 銘合成 resolves before 銘.
    """
    path = Path(path).expanduser()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"glossary: ignoring {path} ({type(e).__name__}: {e})")
        return []
    table = data.get("map", data) if isinstance(data, dict) else {}
    pairs = [(k, v) for k, v in table.items()
             if isinstance(k, str) and isinstance(v, str) and k
             and not k.startswith("_")]
    return sorted(pairs, key=lambda kv: -len(kv[0]))


# ---------------------------------------------------------------- sentences
# Where one Japanese sentence ends. Three cases, in order:
#   1. an explicit terminator, with any closing quote that follows it
#   2. a polite verb ending at a line join -- this game's OCR drops the 。 at
#      the end of a printed line often enough that 1. alone leaves paragraphs
#      glued together. A following space is the usual signal, but the join is
#      sometimes seamless (移動しますこの指令円...), so a sentence-opening word
#      counts too
#   3. zero-width, after a 】 that is NOT followed by a particle: that is a
#      heading like 【○ボタン】 sitting in front of its body text, while
#      【○ボタン】を押すと is one sentence and must not be cut
_SENT_RX = re.compile(
    r"[。！？!?]+[」』）)]*"
    r"|(?:ました|ましょう|ません|でした|ます|です)"
    r"(?=[\s\u3000【『「※]|この|その|これ|それ|また|なお|さらに|ただし|$)"
)

# A heading: a short label, then one or more 【...】 button groups, then the
# body text. Only ever matched at the START of a block -- a 【...】 in mid
# sentence belongs to that sentence (『戯画バサラ技』が発動します reads as one
# clause and must not be cut at the bracket).
_PARTICLES = "をがでにはともやかのへ"
_HEAD_RX = re.compile(
    r"^[^。！？\n【]{0,8}?(?:【[^】]*】\s*(?:[+＋・/]|または)?\s*)+"
)


def split_sentences(text, max_chars=70):
    """Cut a block into translator-sized pieces.

    NLLB-600M degrades badly on long inputs: fed a whole 150-character block it
    drops clauses, repeats button names and reorders the sentence. One sentence
    at a time it is reliable.
    """
    pieces, start = [], 0
    m = _HEAD_RX.match(text)
    if m and m.group().strip():
        head, rest = text[:m.end()], text[m.end():].lstrip()
        # not a heading if a particle follows: 【○ボタン】を押すと is one sentence
        if rest and rest[0] not in _PARTICLES and not head.strip().endswith(
                tuple(_PARTICLES)):
            pieces.append(head.strip())
            text = rest
    for m in _SENT_RX.finditer(text):
        piece = text[start:m.end()].strip()
        if piece:
            pieces.append(piece)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    out = []
    for p in pieces:
        while len(p) > max_chars:
            cut = _clause_cut(p, max_chars)
            if cut is None:        # no clean boundary: a whole long sentence
                break              # beats two shards
            out.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            out.append(p)
    return out or [text]


def _clause_cut(p, max_chars):
    """Last 、 or space in the window that is not followed by a particle.

    Cutting in front of a particle severs it from what it marks: splitting
    "...『戯画バサラ技』 | が発動します" left NLLB with a subjectless verb and it
    invented a sentence. A cut before または or a 連用形 clause end is safe.
    """
    depth = [0] * len(p)
    d = 0
    for i, ch in enumerate(p):
        d += ch == "【"
        depth[i] = d
        d -= ch == "】"
    best = None
    for i in range(max_chars // 3, min(max_chars, len(p) - 1)):
        if depth[i] == 0 and p[i] in "、 \u3000":
            nxt = p[i + 1:i + 2]
            if nxt and nxt not in _PARTICLES + "」』）)":
                best = i + 1
    return best


# ---------------------------------------------------------------- models
class Engine:
    def __init__(self, device="auto", ocr=True):
        import torch
        self.torch = torch
        if device == "auto":
            device = "cpu"
            if torch.cuda.is_available():
                free, _ = torch.cuda.mem_get_info()
                device = "cuda" if free > 2.5 * 1024**3 else "cpu"
                if device == "cpu":
                    print(f"only {free/1024**3:.1f} GiB VRAM free -> using CPU")
        self.device = device
        print(f"device: {device}")

        from transformers import (AutoImageProcessor, AutoTokenizer,
                                  VisionEncoderDecoderModel, AutoModelForSeq2SeqLM)
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        self.ocr = self.ocr_proc = self.ocr_tok = None
        if ocr:
            print(f"loading OCR model {OCR_MODEL} ...")
            self.ocr_proc = AutoImageProcessor.from_pretrained(OCR_MODEL)
            self.ocr_tok = AutoTokenizer.from_pretrained(OCR_MODEL)
            self.ocr = VisionEncoderDecoderModel.from_pretrained(OCR_MODEL).to(device).eval()

        self.mt = self.mt_tok = None
        for name in MT_MODELS:
            try:
                print(f"loading MT model {name} ...")
                kw = {"src_lang": "jpn_Jpan"} if "nllb" in name else {}
                self.mt_tok = AutoTokenizer.from_pretrained(name, **kw)
                dt = self.torch.float16 if device == "cuda" else self.torch.float32
                self.mt = AutoModelForSeq2SeqLM.from_pretrained(
                    name, dtype=dt).to(device).eval()
                self.mt_name = name
                break
            except Exception as e:
                print(f"  failed: {type(e).__name__}: {e}")
        if self.mt is None:
            raise SystemExit("no translation model could be loaded")
        self.easy = None
        self.fixes = load_corrections()
        self.glossary = load_glossary()
        if self.glossary:
            print(f"glossary: {len(self.glossary)} terms")
        self.last_terms = []
        print(f"corrections: {len(self.fixes)} entries")
        self.last_raw = ""
        self.last_fixes = []
        print("models ready")

    @property
    def _eng_bos(self):
        try:
            return self.mt_tok.convert_tokens_to_ids("eng_Latn")
        except Exception:
            return None

    @staticmethod
    def _post(text):
        import jaconv
        text = "".join(text.split())
        text = text.replace("\u2026", "...")
        text = re.sub("[\u30fb.]{2,}", lambda m: (m.end() - m.start()) * ".", text)
        return jaconv.h2z(text, ascii=True, digit=True)

    def apply_fixes(self, text):
        """Run the correction map over one string; records what fired."""
        self.last_fixes = []
        if getattr(self, "no_fixes", False):
            return text
        for rx, value, key in self.fixes:
            text, n = rx.subn(value, text)
            if n:
                self.last_fixes.append(f"{key}->{value}")
        return text

    def read_block(self, img, max_lines=12):
        """OCR every text line in the crop and join them into one string."""
        if getattr(self, "easy", None) is not None:
            text, n = self.easy.read_block(img, max_lines)
            self.last_raw = text
            return self.apply_fixes(text), n
        lines = split_lines(img, max_lines=max_lines) if max_lines else []
        if not lines:
            return self.read(img), 1
        parts, raws, fixes = [], [], []
        for ln in lines:
            txt = self.read(ln)
            if len(txt) >= 2:
                parts.append(txt)
                raws.append(self.last_raw)
                fixes.extend(self.last_fixes)
        self.last_raw = "".join(raws)
        self.last_fixes = fixes
        return "".join(parts), len(lines)

    def _read_one(self, img):
        px = self.ocr_proc(img.convert("L").convert("RGB"),
                           return_tensors="pt").pixel_values.to(self.device)
        with self.torch.no_grad():
            ids = self.ocr.generate(px, max_new_tokens=96)
        return self._post(self.ocr_tok.batch_decode(ids, skip_special_tokens=True)[0])

    def read(self, img):
        text = "".join(self._read_one(part) for part in split_wide(img))
        self.last_raw = text
        return self.apply_fixes(text)

    def apply_glossary(self, text, mark=False):
        """Splice English terms straight in -- no padding.

        Padding the term with spaces breaks the Japanese particle that follows
        it and NLLB then restructures the sentence: "emblem fusion 時に..." came
        back as a fragment, while "emblem fusion時に..." translates cleanly.
        """
        self.last_terms = []
        for ja, en in self.glossary:
            if ja in text:
                text = text.replace(ja, f"\0{en}\0" if mark else en)
                self.last_terms.append(f"{ja}->{en}")
        return text

    @staticmethod
    def _literal(piece):
        """Render a piece that has no Japanese left in it -- a button header
        such as 【circle button】 -- without the model.

        NLLB hallucinates wildly on these in isolation: 【○ボタン】 alone came
        back as "Oh, my God." The glossary has already turned the button names
        into English, so there is nothing left to translate.
        """
        for a, b in (("【", "["), ("】", "]"), ("『", '"'), ("』", '"'),
                     ("「", '"'), ("」", '"'), ("　", " ")):
            piece = piece.replace(a, b)
        piece = re.sub(r"\s+", " ", piece).strip()
        return re.sub(r"\[ | \]", lambda m: m.group().strip(), piece)

    def translate(self, text, batch=8):
        """Translate one block, a sentence at a time, batched into one call."""
        # Split the Japanese first, then substitute per sentence: a glossary
        # term never spans a sentence boundary, and splitting text that is
        # already half English leaves shards NLLB cannot parse.
        parts, terms, subbed = split_sentences(text), [], []
        for p in parts:
            subbed.append(self.apply_glossary(p, mark=True))
            terms += [t for t in self.last_terms if t not in terms]
        self.last_terms = terms
        out = [None] * len(subbed)
        todo = []
        for i, q in enumerate(subbed):
            if JA_CHARS.search(q):
                todo.append(i)
            else:                      # heading: glossary left no Japanese
                out[i] = self._literal(q.replace("\0", " "))
        # A 【...】 inside a sentence is noise to NLLB: it mistranslates the
        # group and often drops it. Swapped for BTN1/BTN2, which the model
        # carries through untouched, then put back after.
        parts, holes = [], []
        for i in todo:
            groups = []

            def take(m, groups=groups):
                lit = self._literal(m.group().replace("\0", " "))
                # Only a button group is noise. 【交替】 is the object of its
                # verb ("swap the player warlord with the ally"), and hiding it
                # behind a placeholder costs the sentence its meaning.
                if not re.search(r"(?i)button|stick|D-pad", lit):
                    return m.group()[1:-1]      # drop 【】, keep it in the flow
                groups.append(lit)
                return f"BTN{len(groups)}"

            parts.append(re.sub(r"【[^】]*】", take, subbed[i]).replace("\0", ""))
            holes.append(groups)
        kw = {}
        if "nllb" in self.mt_name:
            bos = self._eng_bos
            if bos is not None:
                kw["forced_bos_token_id"] = bos
        done = []
        for i in range(0, len(parts), batch):
            chunk = parts[i:i + batch]
            enc = self.mt_tok(chunk, return_tensors="pt", padding=True,
                              truncation=True, max_length=256).to(self.device)
            # Garbled OCR makes NLLB loop ("a tinine, a tinine, ...") until it
            # hits the token cap, wasting seconds and filling the panel with
            # nonsense. Cap the budget against the longest line in the chunk.
            n_in = int(enc["input_ids"].shape[1])
            with self.torch.no_grad():
                ids = self.mt.generate(**enc, num_beams=4,
                                       max_new_tokens=min(192, max(24, n_in * 2 + 16)),
                                       no_repeat_ngram_size=4,
                                       repetition_penalty=1.15, **kw)
            done += [t.strip() for t in
                     self.mt_tok.batch_decode(ids, skip_special_tokens=True)]
        for i, t, groups in zip(todo, done, holes):
            for n, g in enumerate(groups, 1):
                t = re.sub(rf"(?i)BTN\s*{n}(?!\d)", lambda _m, g=g: g, t)
            out[i] = t
        joined = " ".join(t for t in out if t)
        joined = re.sub(r"([\[(])\s+", r"\1", joined)      # "( can be done" ->
        return re.sub(r"\s+([\])])", r"\1", joined).strip()  # "(can be done"


# ---------------------------------------------------------------- log
class Logger:
    """Appends one line per OCR pass so a session can be diagnosed afterwards."""

    def __init__(self, path):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.path.open("a", encoding="utf-8")
        self.n = 0

    def header(self, **kw):
        self.fh.write(f"\n=== session {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        for k, v in kw.items():
            self.fh.write(f"  {k}: {v}\n")
        self.fh.flush()

    def line(self, tag, msg=""):
        self.n += 1
        self.fh.write(f"{time.strftime('%H:%M:%S')}.{int(time.time()*10)%10} "
                      f"{tag:<5} {msg}\n")
        self.fh.flush()

    def close(self):
        try:
            self.fh.write(f"  (ended after {self.n} passes)\n")
            self.fh.close()
        except Exception:
            pass


# ---------------------------------------------------------------- easyocr
class EasyReader:
    """EasyOCR backend: its own detector plus a Japanese recognition model.

    Much stronger than manga-ocr on dense horizontal body text -- manga-ocr is
    built for manga panels and squashes long lines. Reads a whole 1920x1080 page
    in ~1.6s on this GPU, detection included.
    """

    def __init__(self, device="auto", langs=("ja", "en"), recog_network=None):
        import easyocr, torch
        gpu = device != "cpu" and torch.cuda.is_available()
        if device == "auto" and gpu:
            free, _ = torch.cuda.mem_get_info()
            gpu = free > 1.5 * 1024 ** 3
        which = recog_network or "stock japanese_g2"
        print(f"loading EasyOCR ({'cuda' if gpu else 'cpu'}, {which}) ...")
        kw = {"recog_network": recog_network} if recog_network else {}
        self.reader = easyocr.Reader(list(langs), gpu=gpu, verbose=False, **kw)
        self.device = "cuda" if gpu else "cpu"

    def read_block(self, img, max_lines=12):
        """Same contract as Engine.read_block, for the live panel."""
        rows = sorted(self.read_page(img), key=lambda r: (r[1], r[0]))
        texts = [r[4] for r in rows if _looks_like_text(r[4])]
        return "".join(texts), max(1, len(texts))

    def reread_inverted(self, img, row, med_h=None, max_h_ratio=1.8, pad=4, scale=2):
        """Re-read a light-on-dark detection from an inverted, upscaled crop.

        The recognition model is trained on dark text over light paper, so a
        white-on-black heading is out of domain. On the 07/30 manual page that
        cost reads outright -- 撃破数 came back at 0.10 confidence and the
        filter below threw it away -- and garbled others, 体力ゲージ into
        体カゲーシ. Inverting puts the crop back in domain. The 2x upscale
        matters because these labels are only ~28px tall.

        Which read to keep is decided by the SIZE of the confidence jump, not
        by which read is more confident. Those are different questions. Asking
        "which is higher" fails outright -- the recognizer reports 0.98 for the
        wrong ハサラゲージ against 0.48 for the correct バサラゲージ -- because
        confidence is calibrated within a polarity, not across one. But when
        the upright read is already weak (< INVERT_BELOW) and inverting makes
        the model MUCH more sure (INVERT_GAIN x, and INVERT_MIN_LIFT above),
        that jump is evidence the crop was simply out of domain upright. 取得技
        goes 0.014 -> 0.68 that way, 撃破数 0.095 -> 0.89.

        This replaced an explicit light-on-dark test, which could not survive
        contact with real pages: page 08/30 labels sections with white text on
        a bright GOLD chip over a dark outline, and every polarity heuristic
        tried on it -- dark-background majority, Otsu class means, border ring
        vs interior -- misclassified either the chips or the plain white-on-
        black headings. The confidence jump needs no polarity model at all.
        """
        from PIL import Image, ImageOps
        import numpy as np
        x0, y0, x1, y1 = row[0], row[1], row[2], row[3]
        if row[5] >= INVERT_BELOW:
            return row
        if (y1 - y0) > 0 and (x1 - x0) / (y1 - y0) > INVERT_MAX_ASPECT:
            return row
        # Artwork is tall. The low-confidence rescue below already refuses it on
        # height; the re-read has to refuse it on the same ground, or it hands
        # the rescue a laundered confidence. Page 05's brush heading is 318px
        # against a 32px median: upright it reads as 妙動バ坐香 at 0.000 and is
        # dropped, inverted it invents a 31-character line at 0.48 and sails in.
        if med_h and (y1 - y0) > max_h_ratio * med_h:
            return row
        crop = img.crop((max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad))
        if crop.width < 4 or crop.height < 4:
            return row
        flip = ImageOps.invert(crop.convert("RGB"))
        flip = flip.resize((flip.width * scale, flip.height * scale), Image.LANCZOS)
        got = self.reader.readtext(np.asarray(flip), detail=1, paragraph=False)
        if not got:
            return row
        got.sort(key=lambda g: min(pt[0] for pt in g[0]))
        txt = "".join(g[1].strip() for g in got)
        conf = max(g[2] for g in got)
        if not txt:
            return row
        if conf < row[5] * INVERT_GAIN or conf < row[5] + INVERT_MIN_LIFT:
            return row
        row[4], row[5] = txt, conf
        return row

    def read_page(self, img, min_conf=0.15, rescue_chars=8, max_h_ratio=1.8):
        """[[x0, y0, x1, y1, text], ...] for everything found on the image.

        Confidence alone cannot separate body text from the brush-calligraphy
        artwork this game uses as headings: on the 05/30 manual page seven real
        lines scored 0.004-0.12 while logo art scored 0.000-0.011. Geometry can.
        A detection under `min_conf` is rescued when it reads like a line of
        text -- at least `rescue_chars` characters, and no taller than
        `max_h_ratio` x the median detection height. Artwork fails one or the
        other: it is either 3-10x line height or a 2-3 character read.
        """
        import numpy as np
        rows = []
        for box, txt, conf in self.reader.readtext(np.asarray(img.convert("RGB")),
                                                   detail=1, paragraph=False):
            xs = [int(pt[0]) for pt in box]
            ys = [int(pt[1]) for pt in box]
            rows.append([min(xs), min(ys), max(xs), max(ys), txt.strip(), conf])
        if not rows:
            return []
        _h = sorted(r[3] - r[1] for r in rows)
        _med = _h[len(_h) // 2] or 1
        rows = [self.reread_inverted(img, r, med_h=_med, max_h_ratio=max_h_ratio)
                for r in rows]
        heights = sorted(r[3] - r[1] for r in rows)
        med = heights[len(heights) // 2] or 1
        out = []
        for x0, y0, x1, y1, txt, conf in rows:
            if conf < min_conf and not (len(txt) >= rescue_chars
                                        and (y1 - y0) <= max_h_ratio * med):
                continue
            out.append([x0, y0, x1, y1, txt])
        return out


class MeikiReader:
    """MeikiOCR backend: the detector + recogniser that Interpreter ships with.

    https://github.com/rtr46/meikiocr -- an ONNX model trained specifically on
    Japanese video-game text, rather than on documents or manga panels.

    Same contract as EasyReader (`read_page` returns line boxes, `read_block`
    returns one joined string), so Engine.read_block and run_page treat the two
    interchangeably and the live panel needs no special case.

    Benchmarked against the whole of testdata/ on 2026-11-29, before any
    correction map: 6.39% CER against EasyOCR's 10.27%, better on all five
    pages, and it reads the white-on-dark and white-on-gold headings that cost
    the 07/30 and 08/30 passes so much work. The wheel installed here is the
    CPU-only ONNX build and still does a 1080p page in ~0.9s, against EasyOCR
    on the 3060.
    """

    def __init__(self, device="auto", det_threshold=0.5, rec_threshold=0.1):
        import meikiocr
        import onnxruntime as ort
        provider = None
        if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            provider = "CUDAExecutionProvider"
        self.device = "cuda" if provider else "cpu"
        print(f"loading MeikiOCR ({self.device}) ...")
        self.reader = meikiocr.MeikiOCR(provider=provider)
        self.det_threshold = det_threshold
        self.rec_threshold = rec_threshold

    def read_page(self, img, **_):
        """[[x0, y0, x1, y1, text], ...] for every line found on the image.

        No confidence filter and no artwork rescue: MeikiOCR applies its own
        detection and recognition thresholds internally, so the geometry games
        EasyReader.read_page has to play do not apply here.
        """
        import numpy as np
        bgr = np.asarray(img.convert("RGB"))[:, :, ::-1]   # meikiocr wants BGR
        rows = []
        for blk in self.reader.run_ocr(bgr, det_threshold=self.det_threshold,
                                       rec_threshold=self.rec_threshold):
            txt = (blk.get("text") or "").strip()
            chars = blk.get("chars") or []
            if not txt or not chars:
                continue
            xs = [c["bbox"][0] for c in chars] + [c["bbox"][2] for c in chars]
            ys = [c["bbox"][1] for c in chars] + [c["bbox"][3] for c in chars]
            rows.append([min(xs), min(ys), max(xs), max(ys), txt])
        return rows

    def read_block(self, img, max_lines=12):
        """Same contract as EasyReader.read_block, for the live panel."""
        rows = sorted(self.read_page(img), key=lambda r: (r[1], r[0]))
        texts = [r[4] for r in rows if _looks_like_text(r[4])]
        return "".join(texts), max(1, len(texts))


def make_reader(ocr, device):
    """The box-producing reader for an --ocr choice, or None for manga mode."""
    if ocr == "easy":
        return EasyReader(device)
    if ocr == "sb4":
        # japanese_g2 fine-tuned on this game, with the widened charset;
        # installed by finetune/install.py as an EasyOCR user network.
        return EasyReader(device, recog_network="sb4_g2")
    if ocr == "meiki":
        return MeikiReader(device)
    return None


# ---------------------------------------------------------------- worker
def worker(cap, eng, out_q, stop, interval, min_chars, log=None, stable=1,
           max_lines=12):
    import difflib
    import numpy as np

    def alike(a, b):
        return difflib.SequenceMatcher(None, a, b).ratio() >= 0.90

    last = ""          # what the panel is currently showing
    pending = ""       # a reading seen fewer than `stable` times in a row
    pending_n = 0
    while not stop.is_set():
        t0 = time.time()
        try:
            img = cap.grab()
            t_cap = time.time() - t0
            a = np.asarray(img, dtype="float32")
            stats = f"[{img.size[0]}x{img.size[1]} mean={a.mean():.0f} std={a.std():.0f}]"
            t1 = time.time()
            ja, n_lines = eng.read_block(img, max_lines)
            t_ocr = time.time() - t1
            stats += f"[{n_lines}L]" if n_lines > 1 else ""
            if len(ja) < min_chars:
                pending, pending_n = "", 0      # text left the screen
                if log:
                    tag = "blank" if a.std() < 1.0 else "empty"
                    log.line(tag, f"{stats} cap={t_cap*1000:.0f}ms ocr={t_ocr*1000:.0f}ms"
                                  + (f" raw={ja!r}" if ja else ""))
            elif alike(ja, last):
                if log:
                    log.line("same", f"{stats} ja={ja!r}")
            elif (pending_n := pending_n + 1 if alike(ja, pending) else 1) < stable:
                # Hold it back: a reading that only ever appears once is almost
                # always a hallucination off a non-text part of the region.
                pending = ja
                if log:
                    log.line("hold", f"{stats} {pending_n}/{stable} ja={ja!r}")
            else:
                pending, pending_n = "", 0
                last = ja
                out_q.put(("ja", ja))
                t2 = time.time()
                en = eng.translate(ja)
                t_mt = time.time() - t2
                out_q.put(("en", en))
                if log:
                    fix = ""
                    if getattr(eng, "last_fixes", None):
                        fix = (f" fix={','.join(eng.last_fixes)}"
                               f" raw={eng.last_raw!r}")
                    if getattr(eng, "last_terms", None):
                        fix += f" terms={','.join(eng.last_terms)}"
                    log.line("ok", f"{stats} ja={ja!r} en={en!r}{fix} "
                                   f"(cap={t_cap*1000:.0f}ms ocr={t_ocr*1000:.0f}ms "
                                   f"mt={t_mt*1000:.0f}ms)")
        except Exception as e:
            out_q.put(("err", f"{type(e).__name__}: {e}"))
            if log:
                log.line("err", f"{type(e).__name__}: {e}")
        time.sleep(max(0.0, interval - (time.time() - t0)))


# ---------------------------------------------------------------- panel
def run_panel(cfg, args):
    import tkinter as tk
    from tkinter import font as tkfont

    region = cfg.get("region")
    if not region:
        raise SystemExit("no region set -- run:  overlay.py calibrate")

    root = tk.Tk()
    root.title("JA->EN")
    root.configure(bg="#14161a")
    root.attributes("-topmost", True)
    root.geometry(cfg.get("panel_geometry", "900x260+40+40"))

    fam = "Noto Sans CJK JP"
    if fam not in tkfont.families():
        fam = tkfont.nametofont("TkDefaultFont").actual("family")
    f_ja = tkfont.Font(family=fam, size=13)
    f_en = tkfont.Font(family=fam, size=18, weight="bold")
    f_sm = tkfont.Font(family=fam, size=9)

    status = tk.Label(root, text="loading models...", fg="#8b93a1", bg="#14161a",
                      font=f_sm, anchor="w")
    status.pack(fill="x", padx=12, pady=(8, 0))
    l_ja = tk.Label(root, text="", fg="#9aa4b2", bg="#14161a", font=f_ja,
                    wraplength=860, justify="left", anchor="w")
    l_ja.pack(fill="x", padx=12, pady=(6, 0))
    l_en = tk.Label(root, text="", fg="#f2f5f9", bg="#14161a", font=f_en,
                    wraplength=860, justify="left", anchor="w")
    l_en.pack(fill="both", expand=True, padx=12, pady=(8, 12))

    q = queue.Queue()
    stop = threading.Event()

    def boot():
        try:
            cap = Capturer(tuple(region), cfg.get("backend", "auto"))
            eng = Engine(args.device, ocr=(args.ocr == "manga"))
            eng.easy = make_reader(args.ocr, args.device)
            ready = (f"{cap.backend} capture | {eng.device} | {args.ocr} ocr"
                     f" | {eng.mt_name} | stable={args.stable}")
            log = None
            if args.log:
                log = Logger(args.log)
                log.header(region=region, backend=cap.backend, device=eng.device,
                           mt=eng.mt_name, interval=args.interval,
                           min_chars=args.min_chars, stable=args.stable,
                           max_lines=args.max_lines, ocr=args.ocr,
                           corrections=f"{len(eng.fixes)} from {CORRECTIONS}",
                           glossary=f"{len(eng.glossary)} from {GLOSSARY}")
                ready += f" | log -> {log.path}"
                print(f"logging to {log.path}")
            q.put(("ready", ready))
            try:
                worker(cap, eng, q, stop, args.interval, args.min_chars, log,
                       args.stable, args.max_lines)
            finally:
                if log:
                    log.close()
        except SystemExit as e:
            q.put(("err", str(e)))
        except Exception as e:
            q.put(("err", f"{type(e).__name__}: {e}"))

    th = threading.Thread(target=boot, daemon=True)
    th.start()

    def pump():
        try:
            while True:
                kind, val = q.get_nowait()
                if kind == "ja":
                    l_ja.config(text=val)
                    l_en.config(text="...")
                elif kind == "en":
                    l_en.config(text=val)
                elif kind == "ready":
                    status.config(text=val, fg="#6fcf79")
                elif kind == "err":
                    status.config(text=val, fg="#e06c75")
        except queue.Empty:
            pass
        root.after(80, pump)

    def quit_(*_):
        stop.set()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", quit_)
    root.bind("<Escape>", quit_)
    root.after(80, pump)
    root.mainloop()
    # The worker may be inside a CUDA call when the window closes; letting the
    # interpreter tear down around it aborts in libtorch's static destructors
    # ("terminate called without an active exception", SIGABRT). Stop the thread,
    # give it a moment to leave the GPU, then exit without running them.
    stop.set()
    th.join(timeout=5)
    sys.stdout.flush()
    os._exit(0)


# ---------------------------------------------------------------- calibrate
def run_calibrate(cfg):
    """Pick the region by dragging OR by clicking two opposite corners."""
    import tkinter as tk
    from PIL import ImageTk

    cap = Capturer(None, cfg.get("backend", "auto"))
    shot = cap.full()
    sw, sh = shot.size
    print(f"screenshot {sw}x{sh}")
    print("drag a box, or click one corner then the other; Enter=save Esc=quit r=reset")

    root = tk.Tk()
    root.title("select the subtitle area")
    root.configure(bg="#14161a")
    maxw = root.winfo_screenwidth() - 60
    maxh = root.winfo_screenheight() - 170
    scale = min(maxw / sw, maxh / sh, 1.0)
    view = shot.resize((max(1, int(sw * scale)), max(1, int(sh * scale))))
    photo = ImageTk.PhotoImage(view)

    info = tk.Label(root, bg="#14161a", fg="#f2f5f9", pady=8,
                    text="Click one corner of the text area, then the opposite corner "
                         "(or drag). Enter = save, r = reset, Esc = cancel.")
    info.pack(fill="x")
    cv = tk.Canvas(root, width=view.width, height=view.height,
                   highlightthickness=0, cursor="crosshair")
    cv.pack()
    size_lbl = tk.Label(root, bg="#14161a", fg="#8b93a1", pady=6, text="no selection")
    size_lbl.pack(fill="x")
    cv.create_image(0, 0, image=photo, anchor="nw")

    st = {"a": None, "b": None, "rect": None}
    MIN = 4

    def to_real(x, y):
        return int(round(x / scale)), int(round(y / scale))

    def redraw():
        if st["rect"]:
            cv.delete(st["rect"])
            st["rect"] = None
        a, b = st["a"], st["b"]
        if a and b:
            st["rect"] = cv.create_rectangle(a[0], a[1], b[0], b[1],
                                             outline="#ff3b6b", width=2)
            x0, y0 = to_real(min(a[0], b[0]), min(a[1], b[1]))
            x1, y1 = to_real(max(a[0], b[0]), max(a[1], b[1]))
            size_lbl.config(text=f"region  x={x0} y={y0}  {x1-x0}x{y1-y0} px"
                                 f"   (Enter to save)", fg="#6fcf79")
        elif a:
            size_lbl.config(text="first corner set -- now click the opposite corner",
                            fg="#e5c07b")
        else:
            size_lbl.config(text="no selection", fg="#8b93a1")

    def region():
        a, b = st["a"], st["b"]
        if not (a and b):
            return None
        x0, y0 = to_real(min(a[0], b[0]), min(a[1], b[1]))
        x1, y1 = to_real(max(a[0], b[0]), max(a[1], b[1]))
        w, h = x1 - x0, y1 - y0
        if w < MIN or h < MIN:
            return None
        return [x0, y0, w, h]

    def press(e):
        if st["a"] and st["b"]:          # start over on a fresh click
            st["a"], st["b"] = (e.x, e.y), None
        elif st["a"]:                     # second corner -> finish
            st["b"] = (e.x, e.y)
        else:
            st["a"] = (e.x, e.y)
        redraw()

    def motion(e):
        if st["a"]:
            st["b"] = (e.x, e.y)
            redraw()

    def release(e):
        if st["a"]:
            dx = abs(e.x - st["a"][0])
            dy = abs(e.y - st["a"][1])
            if dx >= MIN and dy >= MIN:   # a real drag completed the box
                st["b"] = (e.x, e.y)
                redraw()
                save()

    def save(*_):
        r = region()
        if not r:
            size_lbl.config(text="selection too small -- pick two opposite corners",
                            fg="#e06c75")
            return
        cfg["region"] = r
        cfg["backend"] = cap.backend
        save_cfg(cfg)
        print(f"region = {r}")
        root.destroy()

    def reset(*_):
        st["a"] = st["b"] = None
        redraw()

    cv.bind("<ButtonPress-1>", press)
    cv.bind("<B1-Motion>", motion)
    cv.bind("<ButtonRelease-1>", release)
    root.bind("<Return>", save)
    root.bind("<KP_Enter>", save)
    root.bind("<r>", reset)
    root.bind("<Escape>", lambda *_: root.destroy())
    root.focus_force()
    root.mainloop()
    if not cfg.get("region"):
        print("cancelled -- no region saved")


# ---------------------------------------------------------------- layout
def text_boxes(img, min_w=26, min_h=10, max_h=80, pct=92):
    """Find candidate text lines anywhere on a page.

    Row/column projection works on a tight crop but falls apart on a full page,
    where artwork and borders put energy in every row. Instead: threshold the
    gradient magnitude, close the gaps between characters horizontally so a line
    becomes one blob, then take connected components shaped like text lines.
    """
    import numpy as np
    from scipy import ndimage
    g = np.asarray(img.convert("L"), dtype="float32")
    gx = np.abs(np.diff(g, axis=1, prepend=g[:, :1]))
    gy = np.abs(np.diff(g, axis=0, prepend=g[:1, :]))
    mag = gx + gy
    mask = mag > max(float(np.percentile(mag, pct)), 12.0)
    mask = ndimage.binary_closing(mask, structure=np.ones((1, 13)))
    mask = ndimage.binary_dilation(mask, structure=np.ones((1, 5)))
    lab, n = ndimage.label(mask)
    boxes = []
    for sl in ndimage.find_objects(lab):
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        w, h = x1 - x0, y1 - y0
        if w >= min_w and min_h <= h <= max_h and w / h >= 1.2:
            boxes.append([x0, y0, x1, y1])
    return boxes


def merge_line_boxes(boxes, max_gap=30, overlap=0.55):
    """Join boxes that sit on the same text line.

    Wide letter-spacing in headings breaks one line into several components;
    merging by vertical overlap keeps a heading as a single OCR input. The gap
    limit is well under a column gutter, so columns stay separate.
    """
    out = []
    for b in sorted(boxes, key=lambda b: (b[1], b[0])):
        bh, bc = b[3] - b[1], (b[1] + b[3]) / 2
        placed = False
        for c in out:
            ch, cc = c[3] - c[1], (c[1] + c[3]) / 2
            same_row = abs(bc - cc) <= 0.4 * min(bh, ch)
            similar = max(bh, ch) / max(1, min(bh, ch)) <= 1.8
            gap = b[0] - c[2] if b[0] > c[2] else c[0] - b[2]
            if same_row and similar and gap <= max_gap:
                c[0], c[1] = min(c[0], b[0]), min(c[1], b[1])
                c[2], c[3] = max(c[2], b[2]), max(c[3], b[3])
                placed = True
                break
        if not placed:
            out.append(list(b))
    return out


def split_tall_boxes(img, boxes, factor=1.6):
    """Re-split boxes that swallowed two text rows.

    A box much taller than the typical line is a merge error; OCRing it squashes
    two rows together. Re-running the band finder inside it recovers the rows.
    """
    if not boxes:
        return boxes
    heights = sorted(b[3] - b[1] for b in boxes)
    med = heights[len(heights) // 2]
    out = []
    for b in boxes:
        h = b[3] - b[1]
        if h <= med * factor:
            out.append(b)
            continue
        sub = line_bands(img.crop(tuple(b)), min_h=max(8, int(med * 0.5)))
        if len(sub) < 2:
            out.append(b)
        else:
            out += [[b[0], b[1] + a, b[2], b[1] + c] for a, c in sub]
    return out


def drop_contained(boxes):
    """Remove boxes wholly inside another box -- they OCR the same text twice."""
    out = []
    for b in sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
        if any(b[0] >= c[0] - 2 and b[1] >= c[1] - 2
               and b[2] <= c[2] + 2 and b[3] <= c[3] + 2 for c in out):
            continue
        out.append(b)
    return out


def trim_box(img, box, frac=0.18, min_cut=0.20):
    """Shrink a box to the ink inside it.

    Headings sit on decorative bars that are mostly empty gradient; feeding that
    whole bar to the OCR dilutes the text. Only applied when it removes at least
    `min_cut` of the width -- nudging an already-tight crop tends to flip a
    correct reading to a wrong one.
    """
    import numpy as np
    x0, y0, x1, y1 = box
    g = np.asarray(img.crop((x0, y0, x1, y1)).convert("L"), dtype="float32")
    if g.size == 0 or g.shape[1] < 4 or g.shape[0] < 2:
        return box
    energy = np.abs(np.diff(g, axis=0)).mean(axis=0)
    if float(energy.max()) <= 0:
        return box
    on = np.where(energy > energy.max() * frac)[0]
    if len(on) == 0:
        return box
    nx0, nx1 = x0 + int(on[0]), x0 + int(on[-1]) + 1
    if (x1 - x0) - (nx1 - nx0) < min_cut * (x1 - x0):
        return box
    return [nx0, y0, nx1, y1]


def merge_row_runs(boxes, gap_ratio=0.8):
    """Join EasyOCR boxes that are two halves of one printed line.

    EasyOCR often cuts a line at a wide inter-word gap, and the right-hand
    piece then has a left edge far from the column, so group_blocks files it as
    a column of its own ("プレイヤーが移" became its own block on page 04).
    Boxes are merged when they overlap vertically by more than half the shorter
    one and the horizontal gap is under `gap_ratio` x median line height. The
    gap between the page's two text columns is several times that, so columns
    are never joined.
    """
    if not boxes:
        return []
    heights = sorted(b[3] - b[1] for b in boxes)
    max_gap = max(8, int(gap_ratio * heights[len(heights) // 2]))
    rows = []          # each row: [x0, y0, x1, y1, [boxes]]
    for b in sorted(boxes, key=lambda b: (b[1], b[0])):
        for r in rows:
            overlap = min(b[3], r[3]) - max(b[1], r[1])
            gap = max(b[0], r[0]) - min(b[2], r[2])   # either side: a row is
            if (overlap > 0.5 * min(b[3] - b[1], r[3] - r[1])  # not built L-to-R
                    and 0 <= gap <= max_gap):
                r[0], r[1] = min(r[0], b[0]), min(r[1], b[1])
                r[2], r[3] = max(r[2], b[2]), max(r[3], b[3])
                r[4].append(b)
                break
        else:
            rows.append([b[0], b[1], b[2], b[3], [b]])
    out = []
    for x0, y0, x1, y1, members in rows:
        members.sort(key=lambda b: b[0])
        out.append([x0, y0, x1, y1, "".join(b[4] for b in members)])
    return out


def group_blocks(boxes, col_tol=70):
    """Sort line boxes into reading order and group them into paragraphs."""
    if not boxes:
        return []
    heights = sorted(b[3] - b[1] for b in boxes)
    med = heights[len(heights) // 2]
    # cluster into columns by left edge
    cols, used = [], sorted(boxes, key=lambda b: b[0])
    for b in used:
        for c in cols:
            if abs(b[0] - c[0][0]) <= col_tol:
                c.append(b)
                break
        else:
            cols.append([b])
    cols.sort(key=lambda c: min(b[0] for b in c))
    blocks = []
    for col in cols:
        col.sort(key=lambda b: b[1])
        cur = [col[0]]
        for prev, b in zip(col, col[1:]):
            if b[1] - prev[3] > max(12, med * 1.4):
                blocks.append(cur)
                cur = [b]
            else:
                cur.append(b)
        blocks.append(cur)
    return blocks


# ---------------------------------------------------------------- page
JA_CHARS = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")


def _is_light_on_dark(img, min_sep=25):
    """True when a crop's ink is lighter than its background.

    Otsu-splits the crop's luminance, calls the class holding more pixels the
    background -- in a line of text the background always wins on area -- and
    compares the two means. The question is deliberately "is the ink lighter",
    not "is the background dark": manual page 08/30 labels its sections with
    white text on a bright GOLD chip, which no dark-background test catches,
    yet inverting still fixes it (取得技 reads as 町得す at 0.01 upright and
    correctly at 0.68 inverted). Crops whose two classes sit closer than
    `min_sep` apart are too flat to call and return False.
    """
    import numpy as np
    a = np.asarray(img.convert("L"), dtype=np.float32)
    if a.size == 0:
        return False
    hist = np.bincount(a.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    levels = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(hist)[:-1]
    w1 = total - w0
    ok = (w0 > 0) & (w1 > 0)
    if not ok.any():
        return False
    csum = np.cumsum(hist * levels)[:-1]
    m0 = np.divide(csum, w0, out=np.zeros_like(csum), where=ok)
    m1 = np.divide(csum[-1] + hist[-1] * 255.0 - csum, w1,
                   out=np.zeros_like(csum), where=ok)
    var = np.where(ok, w0 * w1 * (m0 - m1) ** 2, -1.0)
    t = int(var.argmax())
    dark, light = a <= t, a > t
    nd, nl = int(dark.sum()), int(light.sum())
    if nd == 0 or nl == 0:
        return False
    md, ml = float(a[dark].mean()), float(a[light].mean())
    if ml - md < min_sep:
        return False
    # background is whichever class covers more of the crop
    return nd > nl


def _looks_like_text(s):
    """Reject OCR output that is punctuation, dots, or stray Latin from artwork."""
    s = s.strip()
    if len(s) < 2:
        return False
    ja = len(JA_CHARS.findall(s))
    return ja >= 2 and ja / len(s) >= 0.4


def run_page(cfg, args):
    """One-shot: capture a page, find every text line, translate block by block."""
    region = None
    if args.region:
        region = [int(v) for v in args.region.split(",")]
    elif args.saved_region:
        region = cfg.get("region")
        if not region:
            raise SystemExit("no saved region -- run calibrate, or pass --region")

    if args.image:
        from PIL import Image as _Image
        img = _Image.open(Path(args.image).expanduser()).convert("RGB")
        print(f"loaded {args.image} ({img.size[0]}x{img.size[1]})")
    else:
        if args.delay:
            print(f"capturing in {args.delay}s -- bring the game to the front now")
            time.sleep(args.delay)
        cap = Capturer(tuple(region) if region else None, cfg.get("backend", "auto"))
        img = cap.grab() if region else cap.full()
        print(f"captured {img.size[0]}x{img.size[1]}"
              + (f" at {region}" if region else " (full screen)"))

    stamp = time.strftime("%Y%m%d-%H%M%S")
    pages = Path.home() / ".cache" / "ja-ocr-overlay" / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    raw_path = pages / f"page-{stamp}.png"
    img.save(raw_path)                      # keep the clean capture for tuning
    print(f"raw capture -> {raw_path}")

    easy = make_reader(args.ocr, args.device)
    if easy is not None:
        boxes = merge_row_runs([b for b in easy.read_page(img)
                                if _looks_like_text(b[4])])
    else:
        boxes = merge_line_boxes(text_boxes(img))
        boxes = drop_contained(split_tall_boxes(img, boxes))
        boxes = [trim_box(img, b) for b in boxes]
    blocks = group_blocks(boxes)
    print(f"found {len(boxes)} candidate text lines in {len(blocks)} blocks")
    if args.debug:
        from PIL import ImageDraw
        dbg = img.convert("RGB").copy()
        d = ImageDraw.Draw(dbg)
        for box in boxes:                 # EasyOCR boxes carry a 5th text field
            x0, y0, x1, y1 = box[:4]
            d.rectangle([x0, y0, x1, y1], outline=(255, 59, 107), width=2)
        dp = Path(args.debug).expanduser()
        dbg.save(dp)
        print(f"debug overlay -> {dp}")
    if not boxes:
        raise SystemExit("no text found -- wrong area, or the game was not in front")

    eng = Engine(args.device, ocr=(args.ocr == "manga"))
    eng.no_fixes = args.no_fixes
    out = [f"# page capture {time.strftime('%Y-%m-%d %H:%M:%S')}",
           f"<!-- region: {region or 'full screen'}  "
           f"{len(boxes)} lines / {len(blocks)} blocks -->", ""]
    kept = 0
    for bi, block in enumerate(blocks, 1):
        texts = []
        for box in block:
            if easy is not None:
                s = eng.apply_fixes(box[4])   # EasyOCR text skips Engine.read
            else:
                x0, y0, x1, y1 = box[:4]
                s = eng.read(img.crop((max(0, x0 - 4), max(0, y0 - 3),
                                       min(img.size[0], x1 + 4),
                                       min(img.size[1], y1 + 3))))
            if _looks_like_text(s):
                texts.append(s)
        ja = eng.apply_fixes("".join(texts))   # again on the join: some fixes
                                               # straddle two detector boxes
        if not _looks_like_text(ja):
            continue
        en = eng.translate(ja)
        kept += 1
        print(f"  [{bi}] {en[:96]}")
        bx = [min(b[0] for b in block), min(b[1] for b in block),
              max(b[2] for b in block), max(b[3] for b in block)]
        _ = bx
        out += [f"## block {bi}", "",
                f"<!-- box {bx} lines={len(block)} -->", "",
                f"**JA** {ja}", "", f"**EN** {en}", ""]

    dest = Path(args.out).expanduser() if args.out else pages / f"page-{stamp}.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(out), encoding="utf-8")
    print(f"\n{kept} blocks kept -> {dest}")


# ---------------------------------------------------------------- probe
def run_probe(cfg):
    import numpy as np
    region = tuple(cfg.get("region") or (0, 0, 600, 400))
    print(f"testing region {region}")
    cap = Capturer(region, "auto")
    img = cap.grab()
    a = np.asarray(img, dtype="float32")
    out = Path(tempfile.gettempdir()) / "jaocr-probe.png"
    img.save(out)
    print(f"got {img.size[0]}x{img.size[1]}  mean={a.mean():.1f} std={a.std():.1f}")
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["calibrate", "run", "probe", "page"])
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--interval", type=float, default=0.5, help="seconds between OCR passes")
    ap.add_argument("--min-chars", type=int, default=2)
    ap.add_argument("--max-lines", type=int, default=12, metavar="N",
                    help="split the region into at most N text lines and OCR "
                         "each one (default 12; 0 reads the region as one block)")
    ap.add_argument("--stable", type=int, default=2, metavar="N",
                    help="show a reading only after N consecutive passes agree "
                         "(default 2; 1 disables the guard)")
    ap.add_argument("--region", metavar="X,Y,W,H",
                    help="page: capture this area instead of the whole screen")
    ap.add_argument("--saved-region", action="store_true",
                    help="page: use the calibrated region from the config")
    ap.add_argument("--out", metavar="PATH", help="page: write the markdown here")
    ap.add_argument("--delay", type=int, default=0, metavar="S",
                    help="page: wait S seconds before capturing, so you can "
                         "bring the game to the front")
    ap.add_argument("--no-fixes", action="store_true",
                    help="skip the correction map, to measure the model alone")
    ap.add_argument("--ocr", choices=["easy", "sb4", "manga", "meiki"], default="easy",
                    help="OCR engine: easy = EasyOCR (default; far better on "
                         "dense body text and ~10x faster), manga = manga-ocr, "
                         "meiki = MeikiOCR, trained on Japanese game text and "
                         "the most accurate on testdata/ before corrections")
    ap.add_argument("--image", metavar="PATH",
                    help="page: analyse a saved capture instead of the screen")
    ap.add_argument("--debug", metavar="PATH",
                    help="page: save the capture with detected lines outlined")
    ap.add_argument("--log", nargs="?", const=str(DEFAULT_LOG), default=None,
                    metavar="PATH",
                    help=f"append one line per OCR pass (default file: {DEFAULT_LOG})")
    args = ap.parse_args()
    cfg = load_cfg()
    if args.cmd == "calibrate":
        run_calibrate(cfg)
    elif args.cmd == "probe":
        run_probe(cfg)
    elif args.cmd == "page":
        run_page(cfg, args)
    else:
        run_panel(cfg, args)


if __name__ == "__main__":
    main()
