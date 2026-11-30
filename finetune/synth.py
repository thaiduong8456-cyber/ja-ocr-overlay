#!/usr/bin/env python
"""Render synthetic training lines that look like Sengoku Basara 4 manual text.

Text comes from the game's own GMD strings (corpus_game.txt), drawn with the
real PS3 system fonts out of RPCS3's dev_flash, then put through the capture
path the overlay actually sees: screen compositing, rescale, mild blur, noise.

Four style regimes, one per failure class the regression set documents:
  paper   dark ink on light paper      pages 04-06 body text
  brush   white on a dark brush block  page 07 HUD labels
  chip    white on a bright gold chip  page 08 section bars
  callout white on red                 page 06 tags
Button glyphs are drawn as geometry (square/triangle/circle/cross), which is
what they are on screen, so the new charset rows get real training signal.
"""
import random, re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
FONT_DIR = Path("/home/deadpool/.config/rpcs3/dev_flash/data/font")
FONTS = ["SCE-PS3-NR-R-JPN.TTF", "SCE-PS3-NR-B-JPN.TTF", "SCE-PS3-SR-R-JPN.TTF"]
GLYPHS = "□△○×＋↑↓←→"
# Mixed-script vocabulary. The game's own GMD strings are 99.2% pure Japanese
# and contain no ® at all, so inline Latin has to be generated. These are
# GENERIC platform and UI tokens, deliberately not phrases from any scored
# page -- hand-copying test-page sentences in here would just be the
# correction map again, wearing a different hat.
ABBR = ["DLC", "HDD", "SSD", "USB", "BGM", "SE", "UI", "HP", "SP", "MP", "CPU",
        "RAM", "LAN", "ID", "OK", "NG", "VS", "EX", "HD", "TV", "PV", "NPC",
        "AI", "FPS", "RPG", "CG", "QTE", "MAX", "NEW", "END", "TOP"]
BTNS = ["START", "SELECT", "OPTIONS", "SHARE", "L1", "L2", "R1", "R2", "L3",
        "R3", "PS"]
BRANDS = ["PlayStation", "PlayStation Store", "PlayStation Network",
          "PlayStation Plus", "DUALSHOCK", "DualSense", "SIXAXIS"]
UNITS = ["KB", "MB", "GB"]
SUFFIX = ["版", "本体", "対応", "専用", "用", "形式", "機能"]

BTN_TPL = ["【{g}ボタン】", "{g}ボタン", "【{g}ボタン+{g2}ボタン】", "{g}", "【{g}】",
           "{g}ボタンを押す", "【L1ボタン+{g}ボタン】", "{g}ボタン連続押し"]
STYLES = ["paper", "paper", "paper", "brush", "brush", "chip", "callout"]


def _fonts(sizes=range(15, 35)):
    out = {}
    for name in FONTS:
        for s in sizes:
            out[(name, s)] = ImageFont.truetype(str(FONT_DIR / name), s)
    return out


class Synth:
    def __init__(self, corpus=None, charset=None, seed=None):
        self.rng = random.Random(seed)
        self.fonts = _fonts()
        self.keys = sorted(self.fonts)
        text = (corpus or HERE / "corpus_game.txt").read_text(encoding="utf-8")
        self.lines = [l for l in text.splitlines() if l.strip()]
        cs = (charset or HERE / "charset_full.txt").read_text(encoding="utf-8")
        self.charset = set(cs)
        # Characters the base model never had a class for are rare in running
        # text but decide whole terms (粋ゲージ, 獲得). Oversample them so the
        # new rows actually get gradient instead of a handful of examples.
        base_new = (HERE / "charset_add.txt").read_text(encoding="utf-8")
        self.new_chars = [c for c in base_new if c not in GLYPHS]
        self.with_new = [l for l in self.lines if any(c in l for c in self.new_chars)]

    # --------------------------------------------------------------- latin
    def _latin(self):
        """One generic Latin/alphanumeric token as the manual would print it."""
        rng = self.rng
        r = rng.random()
        if r < 0.22:
            return rng.choice(ABBR)
        if r < 0.38:
            return rng.choice(BTNS)
        if r < 0.58:                                   # Brand(R)N, the ® case
            b = rng.choice(BRANDS)
            mark = "®" if rng.random() < 0.75 else ""
            tail = str(rng.randint(1, 5)) if rng.random() < 0.8 else ""
            return f"{b}{mark}{tail}"
        if r < 0.70:                                   # 5,000KB
            v = rng.randint(1, 999)
            s = f"{v},{rng.randint(0, 999):03d}" if rng.random() < 0.6 else str(v)
            return s + rng.choice(UNITS)
        if r < 0.80:
            return f"P.{rng.randint(1, 199)}"
        if r < 0.90:                                   # invented uppercase word
            w = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
                        for _ in range(rng.randint(2, 7)))
            return w + (str(rng.randint(1, 9)) if rng.random() < 0.5 else "")
        return f"No.{rng.randint(1, 99)}"

    def _mixed(self):
        """A real corpus sentence with Latin tokens spliced in.

        Splicing beats writing sentences by hand: the Japanese stays natural
        and in-domain, only the script boundary is synthetic -- and the script
        boundary is the thing that was failing.
        """
        rng = self.rng
        base = rng.choice(self.lines)
        tok = self._latin()
        if rng.random() < 0.45:
            tok += rng.choice(SUFFIX)
        if rng.random() < 0.25:
            o, c = rng.choice([("「", "」"), ("【", "】"), ("（", "）")])
            tok = o + tok + c
        i = rng.randrange(len(base) + 1) if base else 0
        out = base[:i] + tok + base[i:]
        # must filter here too: this path returns early from pick_text, and an
        # out-of-charset character would KeyError in the training batcher.
        out = "".join(ch for ch in out if ch in self.charset)
        if len(out) > 34:
            keep = out.find(tok[:3]) if tok[:3] in out else 0
            start = max(0, min(keep - rng.randint(0, 12), len(out) - 34))
            out = out[start:start + 34]
        return out or tok

    # ---------------------------------------------------------------- text
    def pick_text(self):
        r = self.rng.random()
        if r < 0.14:                                    # inline Latin / ®
            return self._mixed()
        if r < 0.24:                                    # button templates
            tpl = self.rng.choice(BTN_TPL)
            return tpl.format(g=self.rng.choice(GLYPHS), g2=self.rng.choice(GLYPHS))
        if r < 0.48 and self.with_new:
            # Oversample lines CONTAINING the new characters -- never random
            # character soup. Strings of unrelated characters teach the
            # sequence model that anything may follow anything, which is
            # exactly how オート came back as はート after the first run.
            s = self.rng.choice(self.with_new)
        else:
            s = self.rng.choice(self.lines)
        s = "".join(c for c in s if c in self.charset)
        if not s:
            return self.pick_text()
        # real lines run from 2-char tags to ~40-char prose; sample both
        want = self.rng.choice([self.rng.randint(1, 6), self.rng.randint(4, 16),
                                self.rng.randint(10, 34)])
        if len(s) > want:
            i = self.rng.randrange(0, len(s) - want + 1)
            s = s[i:i + want]
        return s

    # --------------------------------------------------------------- paint
    def _bg(self, size, style):
        w, h = size
        rng = self.rng
        if style == "paper":
            base = rng.randint(196, 246)
            im = Image.new("L", size, base)
            a = np.asarray(im).astype(np.float32)
            a += np.random.normal(0, rng.uniform(1.5, 5.0), a.shape)   # paper grain
            if rng.random() < 0.3:                                      # faint wash
                g = np.linspace(-rng.uniform(4, 14), rng.uniform(4, 14), w)
                a += g[None, :]
            ink = rng.randint(8, 70)
        elif style == "brush":
            base = rng.randint(8, 48)
            im = Image.new("L", size, base)
            a = np.asarray(im).astype(np.float32)
            a += np.random.normal(0, rng.uniform(3, 11), a.shape)       # brush texture
            for _ in range(rng.randint(0, 5)):                          # streaks
                y = rng.randrange(h)
                a[y:y + rng.randint(1, 3), :] += rng.uniform(-18, 22)
            ink = rng.randint(200, 255)
        elif style == "chip":
            base = rng.randint(150, 215)      # gold reads mid-high in grey
            im = Image.new("L", size, base)
            a = np.asarray(im).astype(np.float32)
            g = np.linspace(-rng.uniform(8, 26), rng.uniform(8, 26), h)
            a += g[:, None]                                             # metallic ramp
            a += np.random.normal(0, rng.uniform(1.5, 4.5), a.shape)
            ink = rng.randint(236, 255)
        else:                                  # callout: white on red -> mid grey
            base = rng.randint(70, 120)
            im = Image.new("L", size, base)
            a = np.asarray(im).astype(np.float32)
            a += np.random.normal(0, rng.uniform(2, 6), a.shape)
            ink = rng.randint(230, 255)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), ink

    def _draw_glyph(self, d, x, y, s, fill, width):
        """PS face buttons are outline geometry, not font glyphs."""
        k = s * 0.74
        cx, cy = x + s / 2, y + s / 2
        pad = (s - k) / 2
        box = [x + pad, y + pad, x + pad + k, y + pad + k]
        g = self._glyph
        if g == "□":
            d.rectangle(box, outline=fill, width=width)
        elif g == "○" or g == "◯":
            d.ellipse(box, outline=fill, width=width)
        elif g == "△":
            d.polygon([(cx, box[1]), (box[0], box[3]), (box[2], box[3])],
                      outline=fill, width=width)
        elif g == "×":
            d.line([box[0], box[1], box[2], box[3]], fill=fill, width=width)
            d.line([box[0], box[3], box[2], box[1]], fill=fill, width=width)
        elif g == "＋":
            d.line([box[0], cy, box[2], cy], fill=fill, width=width)
            d.line([cx, box[1], cx, box[3]], fill=fill, width=width)
        else:                                   # arrows
            tip = {"↑": (cx, box[1]), "↓": (cx, box[3]),
                   "←": (box[0], cy), "→": (box[2], cy)}[g]
            d.line([cx, cy, *tip], fill=fill, width=width)
            d.ellipse([cx - k * .18, cy - k * .18, cx + k * .18, cy + k * .18],
                      outline=fill, width=width)
        return s

    def render(self, text=None, style=None):
        rng = self.rng
        text = text if text is not None else self.pick_text()
        style = style or rng.choice(STYLES)
        name, size = rng.choice(self.keys)
        if style in ("brush", "chip", "callout") and rng.random() < 0.6:
            name = "SCE-PS3-NR-B-JPN.TTF"          # headings are bold on screen
        font = self.fonts[(name, size)]
        tracking = rng.uniform(-0.6, 1.6)

        # measure
        widths, total = [], 0.0
        for ch in text:
            w = size if ch in GLYPHS else font.getlength(ch)
            widths.append(w)
            total += w + tracking
        padx = rng.uniform(1.5, size * 0.5)
        pady = rng.uniform(1.0, size * 0.35)
        W = max(8, int(total + 2 * padx))
        H = int(size * 1.35 + 2 * pady)

        im, ink = self._bg((W, H), style)
        d = ImageDraw.Draw(im)
        x = padx
        y = pady + rng.uniform(-1, 1)
        stroke = 0
        if style in ("brush", "hud") and rng.random() < 0.35:
            stroke = 1                                  # screen text often outlined
        for ch, w in zip(text, widths):
            if ch in GLYPHS:
                self._glyph = ch
                gw = max(2, int(size * 0.1)) // 2 + 1
                self._draw_glyph(d, x, y + size * 0.12, size, ink, gw)
            else:
                d.text((x, y), ch, font=font, fill=ink,
                       stroke_width=stroke,
                       stroke_fill=0 if ink > 128 else 255)
            x += w + tracking
        return self.degrade(im, size=size), text

    # ------------------------------------------------------------- capture
    def degrade(self, im, out_h=64, size=None):
        """Mimic the path a crop takes: screen -> capture -> detector crop.

        Blur is expressed as a fraction of the glyph height, not in absolute
        pixels. A fixed sigma of 0.9 is mild on a 34px glyph and wipes out the
        dakuten/handakuten stroke on a 15px one, which cost ブ/プ and セーブ/
        セープ across the board in the first run.
        """
        rng = self.rng
        if rng.random() < 0.8:
            ref = size or im.height
            im = im.filter(ImageFilter.GaussianBlur(
                rng.uniform(0.012, 0.030) * ref))
        if rng.random() < 0.25:                       # non-native resolution
            f = rng.uniform(0.7, 1.3)
            im = im.resize((max(4, int(im.width * f)), max(4, int(im.height * f))),
                           Image.BILINEAR)
        a = np.asarray(im).astype(np.float32)
        if rng.random() < 0.5:                        # gamma / contrast jitter
            a = 255.0 * np.clip(a / 255.0, 0, 1) ** rng.uniform(0.75, 1.35)
        if rng.random() < 0.3:
            lo, hi = rng.uniform(0, 30), rng.uniform(225, 255)
            a = lo + (hi - lo) * (a / 255.0)
        a += np.random.normal(0, rng.uniform(0.5, 4.0), a.shape)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        if rng.random() < 0.3:                        # JPEG-ish ringing
            import io
            b = io.BytesIO()
            im.convert("L").save(b, "JPEG", quality=rng.randint(55, 92))
            im = Image.open(io.BytesIO(b.getvalue())).convert("L")
        w = max(8, int(im.width * out_h / im.height))
        return im.resize((w, out_h), Image.BICUBIC)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path, default=HERE / "preview.png")
    ap.add_argument("-n", type=int, default=28)
    a = ap.parse_args()
    s = Synth(seed=0)
    rows = [s.render() for _ in range(a.n)]
    W = max(im.width for im, _ in rows)
    sheet = Image.new("L", (W + 8, sum(im.height + 6 for im, _ in rows)), 128)
    y = 0
    for im, t in rows:
        sheet.paste(im, (4, y))
        y += im.height + 6
        print(f"{im.width:4d}x{im.height}  {t}")
    sheet.save(a.preview)
    print("->", a.preview)


if __name__ == "__main__":
    main()
