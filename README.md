# ja-ocr-overlay

Real-time Japanese screen OCR + JA->EN translation panel. Fully local: no API keys,
no network after the models are cached.

    manga-ocr (kha-white/manga-ocr-base)  ->  NLLB-200-distilled-600M  ->  panel

## What is not in this repository

The work below was developed against Sengoku Basara 4 (PS3), and the data it
used is not redistributable, so none of it is here:

| missing | what it was | how to recreate it |
|---------|-------------|--------------------|
| `finetune/corpus_game.txt` | 35,943 Japanese strings unpacked from the game's own archives | `finetune/arc.py` + `finetune/gmd.py`, against your own disc copy |
| `finetune/raw/` | extracted GMD message files | same |
| `testdata/` | 1080p screenshots and their hand transcriptions | capture them yourself; `score.py` reads `<name>.png` + `<name>.txt` pairs |
| `finetune/real/`, `finetune/eval_real/` | labelled line crops cut from those screenshots | `finetune/harvest.py` |

The fonts the synthetic renderer draws with are Sony's PS3 system fonts, read
from a local RPCS3 `dev_flash` install. They are not redistributed either --
`finetune/synth.py` reads them from wherever your RPCS3 keeps them.

`finetune/japanese_g2_sb4.pth` **is** included. It is EasyOCR's `japanese_g2`
(Apache 2.0) fine-tuned with a widened output layer, as described under
"Fine-tuning the recogniser" below. It contains neither the game's text nor
Sony's fonts, only weights learned from images rendered with them.

Nothing here is affiliated with or endorsed by Capcom or Sony.

## Use

    ENV=~/anaconda3/envs/jaocr/bin/python

    $ENV overlay.py calibrate   # drag over the subtitle area once; saved to config
    $ENV overlay.py probe       # verify the capture backend sees real pixels
    $ENV overlay.py run         # start the always-on-top panel

Options for `run`: `--device auto|cuda|cpu`, `--interval 0.7` (seconds between OCR
passes), `--min-chars 2`.

Config lives at `~/.config/ja-ocr-overlay/config.json` (region, capture backend).
Esc or closing the window stops it.

## Notes

- Run RPCS3 **windowed or borderless**, not exclusive fullscreen. On Wayland a
  transparent overlay on top of a fullscreen game is not reliable; the panel is a
  separate always-on-top window meant to sit beside or below the game.
- Capture backend is picked automatically: fast X11 (`mss`) if the compositor
  exposes real pixels there, otherwise Spectacle full-desktop + crop (slower,
  but works everywhere on KDE Wayland).
- First run downloads the two models (~2.5 GB) into `~/.cache/huggingface`.
- On a 6 GB laptop GPU the models fall back to CPU automatically when RPCS3 has
  already taken the VRAM. Force it with `--device cpu`.

## Measured on this machine (Bazzite Kinoite, KDE Wayland, RTX 3060 6 GB)

- Capture backend: **spectacle** (`mss`/X11 root returns blank frames under KWin
  Wayland). ~0.35 s per grab, so ~2.9 OCR passes/sec is the ceiling.
- manga-ocr: ~40 ms per line on CUDA after warm-up (first call ~400 ms).
- NLLB-600M: ~65 ms per line, fp16 on CUDA.
- Full loop at `--interval 0.5` sits well inside budget.
- Model load takes ~60 s on first start of each session.

### Gotcha: don't let the panel overlap the captured region

Spectacle grabs the whole desktop and then crops. If the translation panel sits on
top of the region you calibrated, it will OCR its own output in a feedback loop.
Put the panel somewhere else on screen, or on a second monitor.

## Session log

    $ENV overlay.py run --log              # -> ~/.cache/ja-ocr-overlay/session.log
    $ENV overlay.py run --log /path/to.log # or a file you pick

One line per OCR pass, flushed immediately, appended across sessions:

    ok     [593x367 mean=34 std=4] ja='...' en='...' (cap=340ms ocr=41ms mt=66ms)
    same   [593x367 mean=34 std=4] ja='...'          (unchanged, skipped)
    empty  [593x367 mean=34 std=4] cap=338ms ocr=39ms   (real pixels, no text read)
    blank  [593x367 mean=0 std=0]  cap=331ms ocr=38ms   (capture returned nothing)
    err    RuntimeError: ...

The `mean`/`std` of the captured crop are the useful part when something is wrong:
`std=0` means the capture backend handed back a dead frame, while healthy pixels
with `empty` lines means the region is right but the OCR found no text there.

## OCR correction map

`~/.config/ja-ocr-overlay/corrections.json` rewrites known misreads after OCR and
before translation. This game's font loses dakuten and small kana, so terms come
back unvoiced or full-size.

    { "map": { "ハサラケージ": "バサラゲージ", "ステイツク": "スティック" } }

- Keys match **longest first**, as plain substrings.
- A key that is a prefix of its own value (a *truncated* reading, e.g.
  `バサラゲー` -> `バサラゲージ`) gets a negative lookahead for the missing tail, so
  an already-correct word is never given a duplicate suffix.
- Use distinctive multi-character terms only. Short keys will corrupt text that
  was read correctly.
- Edits take effect on the next `run`; no code change needed.

### Finding new entries

Run with `--log`, play, then grep the log for readings that look wrong. When a
correction fires, the `ok` line records both forms:

    ok  [...] ja='バサラゲージが満' en='...' fix=ハサラケージ->バサラゲージ raw='ハサラケージが満' ...

`raw=` is what the OCR actually produced, `ja=` is what went to the translator —
so the log stays honest about what was rewritten.

## Stability guard

    $ENV overlay.py run --log --stable 2    # default
    $ENV overlay.py run --log --stable 1    # disabled, show every reading

A reading is withheld until `N` consecutive passes agree on it. Real on-screen
text persists for a median of ~6 passes, so it clears the bar immediately; a
hallucination off a non-text strip of the region appears once and never again,
so it is dropped. Held readings are logged with a `hold` tag and a `n/N` counter,
so nothing is suppressed silently:

    hold  [347x105 mean=183 std=57] 1/2 ja='サーバーグループレーション'
    ok    [347x105 mean=183 std=57] ja='...' en='...' (cap=... ocr=... mt=...)

Cost is one extra pass of latency (~0.9 s) before a new line appears. Text leaving
the screen resets the counter, so partial readings do not accumulate across lines.

## Multi-line regions (`--max-lines`)

manga-ocr reads **one block of text per call**, so a region covering several
lines must be split first. `split_lines()` finds horizontal text bands from
per-row gradient energy (works for light-on-dark and dark-on-light alike), OCRs
each band, and joins the results before translation. `ok` lines show the band
count as `[8L]`.

    --max-lines 12   # default
    --max-lines 0    # off: read the whole region as one block

Measured on an in-game manual panel (264x274, 8 bands): the single-block read
dropped the heading and garbled the body, while the line-split read recovered
the heading and all three sentences.

**It is not magic on mixed content.** A panel with artwork between the lines
produces bands that contain pictures, and manga-ocr invents text for those. Aim
regions at text-only areas.

## Capture reads whatever window is on top

Spectacle grabs the composited desktop, so if a terminal or browser overlaps the
region, the tool OCRs *that* instead of the game. Keep the game in front of the
calibrated area.

## Page translator (one-shot)

    $ENV overlay.py page --delay 8                      # whole screen
    $ENV overlay.py page --delay 8 --debug /tmp/box.png # + outline what it found
    $ENV overlay.py page --region 60,30,1800,1020       # a fixed area
    $ENV overlay.py page --saved-region                 # the calibrated region

For screens whose layout changes page to page (manuals, menus, item lists), where
a fixed live region is wrong as often as it is right. It captures once, finds
every text line on the page, groups them into blocks, translates each block, and
writes Markdown to `~/.cache/ja-ocr-overlay/pages/page-<timestamp>.md`.

**`--delay` matters.** Capture takes the composited desktop, so a terminal in
front of the game is what gets read. The delay gives you time to raise the game.

How the layout is found (projection profiles fail on a full page, where artwork
puts energy in every row):

1. threshold the gradient magnitude, close gaps horizontally so each line of
   text becomes one blob, label connected components, keep line-shaped ones
2. merge components sitting on the same row (wide heading letter-spacing splits
   one heading into several)
3. cluster into columns by left edge, then split into blocks on vertical gaps
4. OCR each line, drop non-text results, join per block, translate the block

`--debug` writes the capture with every detected line outlined -- the fastest way
to see whether a disappointing result is detection or OCR.

### Page pipeline, in order

1. `text_boxes` — gradient threshold, horizontal closing, connected components
2. `merge_line_boxes` — join components on the same row (heading letter-spacing)
3. `split_tall_boxes` — re-split boxes that swallowed two rows
4. `drop_contained` — remove boxes wholly inside another
5. `trim_box` — shrink to the ink, but only when it cuts >=20% of the width
   (decorative bars are mostly empty gradient; nudging a tight crop flips good
   readings to bad ones)
6. `split_wide` — cut lines wider than ~14:1 at the lowest-ink column, because
   manga-ocr squashes every input to a square and the tail becomes invented text
7. OCR each piece, drop non-text results, join per block, translate

`--image PATH` re-runs all of this against a saved capture, so thresholds can be
tuned without the game on screen.

### What it reads well, and what it never will

Body paragraphs and heading bars come out accurate. Stylised logo artwork (the
kanji-in-a-badge graphics used for skill names) is decorative art, not text --
manga-ocr invents words for it and no amount of tuning changes that. Those blocks
are noise you skim past.

## OCR engines (`--ocr`): easy, manga, meiki

| | EasyOCR (`easy`, default) | manga-ocr (`manga`) |
|---|---|---|
| Full 1920x1080 page | **~1.6 s**, detection included | ~20 s, needs our own layout analysis |
| Dialogue-sized region | **150-300 ms** | ~100 ms per line |
| Dense body text | **accurate** | garbles long lines |
| `銘` (this game's key kanji) | **correct** | reads it as 館/路/格/都 |
| One tight, isolated line | good | **can be exact where EasyOCR slips** |

EasyOCR brings its own text detector, so with `--ocr easy` page mode skips
`text_boxes`/`merge_line_boxes`/`trim_box` entirely and groups EasyOCR's boxes
straight into blocks. Output is deterministic across passes, which suits
`--stable`.

Both engines confuse voiced and unvoiced kana in this game's font (が/か, で/て),
so the correction map still earns its place.

The manga-ocr path is kept because it wins on a single well-cropped line -- it
read `特定の武将のみが武器につけることができる専用` exactly where EasyOCR gave
`...のみか武器につけることかてきるじ用`.

## Translation repetition guard

Garbled OCR used to send NLLB into a loop ("a tinine, a tinine, ...") that ran
until the token cap -- 2.6 s and ~500 characters of nonsense from one bad line.
`translate()` now caps `max_new_tokens` relative to the input length and sets
`no_repeat_ngram_size=4` with `repetition_penalty=1.15`. Same bad input now
returns 118 characters in 830 ms; clean input is unchanged.

## Game-term glossary

`~/.config/ja-ocr-overlay/glossary.json` substitutes English game terms into the
Japanese **before** translation, because NLLB renders game vocabulary generically
(`銘` as sign/mark/badge/note depending on the sentence).

    { "map": { "銘合成": "emblem fusion", "陣大将": "base captain", "銘": "emblem" } }

- Keys match longest-first, so compounds resolve before their parts
  (`銘合成` before `銘`).
- **Substitute with no padding.** NLLB copies a plain English word through
  untouched, but a space before the following Japanese particle breaks the
  sentence: `emblem fusion 時に...` came back as a fragment while
  `emblem fusion時に...` translates cleanly. Bracketed forms (`<emblem>`,
  `[[emblem]]`) are stripped by the model, so the term itself is the placeholder.
- Rare English works (`breakfall` survives) once the padding is gone.
- Terms that fired are logged on the `ok` line as `terms=銘合成->emblem fusion,...`.

Measured effect:

    before: The mark that is not inherited during synthesis is marked "destroyed"
    after : Emblems that aren't inherited during emblem fusion are marked "destroyed"

    before: a special badge that only certain generals can wear
    after : a special emblem that only certain warlords can wear

    before: Take control of the enemy's positions, shoot down the general
    after : Take down the enemy base, shoot down the base captain

## Training pass: manual page 04/30 (2026-11-27)

Captured the live game on the 基本アクション manual page and tuned against that
one screenshot, with the screenshot itself as ground truth.

    before  CER  9.76%  (73 wrong chars of 748)
    after   CER  1.07%  (8 wrong chars of 748)

Measured with EasyOCR on the same saved capture, spacing and punctuation
normalised away, so this is character reading accuracy only. The 8 residual
errors are all one clause (`、プレイヤーが移動`) that the detector grouped into a
neighbouring block -- a layout issue, not a misread.

What went into the maps (36 + 6 correction entries, 16 glossary terms):

- **Button glyphs.** The PS face buttons are read as kana: □→ロ, △→ム, ×→メ,
  and `L1` as い1/ル1/1/１１, `R2` as `R?`, `+` as ナ/ト/ャ, `】【` as 川. These
  are now mapped, so `【L1ボタン+□ボタン】` survives intact.
- **Body misreads** specific to this font: 間有技/国有技→固有技, 連航押し→連続押し,
  縁り出せ→繰り出せ, 交爆→交換, 特麻攻撃→特殊攻撃, 切田わり→切替わり,
  キヤラクター→キャラクター, ジャンブ→ジャンプ, ステッブ→ステップ, 入カ→入力.
- **Glossary**: 固有技/固有奥義/固有技・改, 通常技, 左スティック・右スティック,
  方向キー, 天貨メダル, 景品交換, はじき返し, 吹き飛びダウン, 回避, 合戦中.
  NLLB rendered 固有奥義 as "inherent mystery" and 左スティック as "left steak"
  four times over before these were added.

### Two bugs this pass found

1. `--debug` crashed on the EasyOCR path (`too many values to unpack`):
   EasyOCR boxes carry a 5th text field, and the overlay loop unpacked 4.
2. **The correction map never ran in page mode with EasyOCR** -- the default.
   `run_page` took text straight from `box[4]`, while corrections lived inside
   `Engine.read`/`read_block`, which that path skips. Factored out as
   `Engine.apply_fixes()` and called on each box *and* on the joined block text:
   some fixes (`R?ボタン`, `素早〈`) straddle two detector boxes and only match
   after the join.

### Known detection miss on this page

The bold second line of the top-right note (`左スティックと同様の操作ができます。`)
is never detected, so it appears in no block. **Fixed in the 05/30 pass below**
by the low-confidence rescue: the line was detected all along at conf 0.113 and
thrown away by `min_conf`.

## Training pass: manual page 05/30 (2026-11-27)

The 粋の至り / バサラ技 / 戯画バサラ技 page. Same method -- capture the live game,
score the pipeline against the screenshot, fix what the diff shows.

    page 04/30    15.01% CER  ->  0.00%
    page 05/30    33.26% CER  ->  0.00%

Both pages now read character-perfect. The numbers are whole-page: every JA
block concatenated and compared to a transcription of the screenshot, NFKC
normalised, spacing and punctuation ignored. Page 04 scores worse here than the
9.76% quoted above because this metric also counts lines that were never
detected, which the per-block score could not see.

This pass was mostly pipeline work -- the maps alone could not have fixed it.

### Low-confidence lines were being thrown away

EasyOCR's detector found every line on page 05, but seven real body lines came
back under the `min_conf=0.15` cutoff and were dropped: whole sentences, plus
the `強力な連携必殺技！` heading. Raising the cutoff is not an option, because
the brush-calligraphy headings this game uses as artwork score in the same
range -- real text at 0.004-0.12, logo art at 0.000-0.011. Confidence cannot
separate them; geometry can:

    conf 0.004  h 30  16 chars   とかできる広:囲の連カ山殺技です      <- real
    conf 0.011  h 50  10 chars   強力な逃撫必殺技 !                   <- real
    conf 0.010  h120   3 chars   バ当熱                               <- art
    conf 0.000  h318   5 chars   妙動バ坐香                           <- art

`read_page` now rescues a sub-threshold detection when it reads like a line of
text: >= 8 characters and no taller than 1.8x the median detection height.
Artwork fails one or the other -- it is either 3-10x line height or a 2-3
character read. This also recovered the page 04 miss documented above, and the
`固有技【△ボタン】...` button header.

### One printed line, two detector boxes

EasyOCR cuts a line at a wide inter-word gap. The right-hand piece then has a
left edge far from the column, and `group_blocks` clusters columns by left
edge, so it became a block of its own: `プレイヤーが移` floated free of
`入力した方向に`, and `周囲の動きがスロ` floated free of `発動中は` + `ーになり`.
The manga path has `merge_line_boxes` for this; the EasyOCR path had nothing.

`merge_row_runs()` now joins boxes that overlap vertically by more than half
the shorter one and sit within 0.8x median line height of each other. The gap
between this page's two text columns is ~44 px against a ~25 px threshold, so
columns are never joined. Build the row from its bounding box, not its last
member: boxes arrive sorted by y, and a line's halves can differ by a pixel in
y, so the right half is sometimes seen first.

### Map entries from this page

60 corrections, 13 glossary terms. ○ read as `0`/`O`, `L2` as い2/レ2/い?,
`R1` as 凡1/e1; 満タン as 浦タン/莉タン, 操作 as 爆作, 戦友 as s友/戯友,
連携必殺技 as 逃撫必殺技/連カ山殺技/連捕山殺技, 粋ゲージ as 梓ケージ/耕ゲージ.
Glossary: 戯画バサラ技, 連携必殺技, 粋の至り, 粋ゲージ, 戦友指令, 戦友行動,
操作武将, 無敵状態, 連撃数, 小判, 満タン, 戦友, 2人プレイ.

Note that the same phrase garbles differently depending on crop size: the full
page gave `広:囲の連カ山殺技`, a live-panel-sized crop of the same text gave
`広骨囲の連捕山殺技`. Both spellings are in the map.

## Sentence splitting (2026-11-27)

With the Japanese reading character-perfect, the English was the weak link.
NLLB-600M fed a whole 150-character block drops clauses, repeats button names
and reorders the sentence:

    before: When you hit the L1 button L1 button R1 button P.8, the "style gauge"
            (⇒ P.8) will pop up, and when the style gauge is full, when you press
            the "L1 button L1" + R1 button, the "Height of Style" will start, ...

    after:  [L1 button]+[R1 button] When you hit the enemy, the "style gauge"
            (P.8) comes up. When the style gauge is full, press
            [L1 button + R1 button] and height of style is activated. ...

`translate()` now cuts a block into sentences, translates them as one batched
call, and joins the results. Five things had to be right for this to pay off;
each one was a visible regression until it was fixed.

**Where sentences end.** `。！？` is not enough -- this game's OCR drops the 。
at the end of a printed line often enough that paragraphs stay glued together.
`split_sentences()` also breaks after a polite ending (ます・です・ません...)
that is followed by whitespace or an opening bracket.

**Headings are not sentences.** A leading `【○ボタン】` or
`通常技【□ボタン】【□ボタン長押しで固有技】` is a header for the body text that
follows, and must be split off -- but only at the *start* of a block. An earlier
version split after every `】`, which cut sentences in half: `【戦友行動中に○
ボタン】または【L2ボタン+○ボタン】で『戯画バサラ技』が発動します` is one
sentence and lost its verb. `_HEAD_RX` matches a short label plus a run of
bracket groups, anchored at the start, and declines when a particle follows the
bracket (`【○ボタン】を押すと` is one sentence).

**Headings must not go to the model.** `【○ボタン】` alone came back from NLLB
as *"Oh, my God."* Once the glossary has turned the button names into English
there is no Japanese left in the piece, so `_literal()` renders it directly:
`[circle button]`. Button names are glossary terms now (`○ボタン` → circle
button ... `R2ボタン` → R2 button), which also stopped NLLB inventing `L10
button` and `0 button`.

**A 【...】 in mid sentence is noise.** The model mistranslates the group and
often drops it. Each one is swapped for `BTN1`, `BTN2` ... which NLLB carries
through untouched, and put back afterwards:

    操作武将と戦友のバサラゲージが満タンの状態で【...】または【...】で『戯画バサラ技』が発動します
    -> Player warlord and battle ally Basara gauge in full condition
       [during ally action circle button] Or [L2 button + circle button]
       will activate the Giga Basara attack.

**Split the Japanese first, substitute second.** Glossary substitution used to
run on the whole block before the split, which left pieces that were half
English with stray particles (`または【L2 button +circle button】 で`) -- NLLB
cannot parse those. A glossary term never spans a sentence boundary, so
substituting per sentence is equivalent and avoids the shards.

Oversized pieces (>70 characters, no internal terminator) are cut at a comma or
space, but only where the next character is not a particle: cutting in front of
one severs it from what it marks, and `...『戯画バサラ技』 | が発動します` left
NLLB with a subjectless verb that it filled in by inventing a sentence. Cuts
inside a `【...】` are also refused, because this OCR puts a space inside them.

Cost at the panel: 94-218 ms per reading, measured on dialogue-length lines.
Two sentences batch into a single `generate()` call, so a two-sentence line
costs about what one used to.

## Regression set

    $ENV score.py            # every page in testdata/
    $ENV score.py --en       # and print the English

`testdata/<name>.png` is a screenshot, `<name>.txt` is what the page actually
says, transcribed by eye. `score.py` runs page mode over each image and reports
the character error rate of the joined Japanese against the transcription,
NFKC-normalised with **spacing ignored and punctuation counted**.

> **The metric changed on 2026-11-30.** `、` and `。` used to be stripped
> before scoring. Every CER in the sections above was measured that way and is
> **not comparable** to anything dated 2026-11-30 or later; under the current
> metric stock EasyOCR scores 12.88% raw on pages 04-08, not 10.27%. See
> "Closing the ® and mixed-script gaps" at the end for why the old metric was
> actively harmful rather than merely generous. `score.py --ocr meiki` scores a different engine; see the engine
bake-off below. Add a page to
`testdata/` whenever a training pass turns up a new kind of screen, and run
this before and after changing the pipeline -- four of the fixes above looked
like improvements and were caught as regressions here.

## Training pass: manual page 06/30 (2026-11-27)

The battle-system page: the 戦友 (ally) mechanic, with screenshot captions,
inline panels and white-on-red callout tags.

    page 06/30    0.52% CER   (2 chars, both from one undetectable tag)

21 corrections and 14 glossary terms. The notable misreads: `尺3ボタン` for
`R3ボタン` (尺 for R), `【2ボタン】` for `【L2ボタン】`, `揖令円` for `指令円`,
`【文曽】`/`【戯友文智】` for `【交替】`/`【戦友交替】`, `戦友の爾か明滅` for
`戦友の顔が明滅`, `威長` for `成長`. Glossary: 戦友交替, 交替マーク, 指令円,
攻撃指令, 攻撃パターン, プレイヤーインフォ, 仲間武将, 気絶, 明滅, R3ボタン.

### The scorer had to become order-insensitive first

This page interleaves screenshot captions with the panels beneath them, so
`group_blocks` emits a correctly-read page in a different order than a person
reads it. The whole-page edit distance used for pages 04 and 05 charges twice
for every such move -- about 8% CER of pure layout noise, enough to bury the
real misreads. `score.py` now scores paragraph by paragraph, each against its
best-matching position anywhere in the output (free prefix and suffix in the
DP). Pages 04 and 05 still score 0.00% under it.

### Three more translation fixes this page forced

- **A seamless sentence join.** `前方に移動しますこの指令円を...` -- no space
  after ます, so the polite-ending rule did not fire, the paragraph stayed one
  oversized piece, and a whole clause was lost in translation. The rule now
  also accepts a following sentence opener (この, その, また, なお, ...).
- **Not every 【...】 is a button.** `操作武将を戦友と【交替】できます` is "swap
  the player warlord with the ally" -- the bracket is the verb's object, and
  hiding it behind a `BTN1` placeholder cost the sentence its meaning. Only
  groups whose text mentions a button, stick or D-pad are placeheld now.
- **A glossary key must not swallow a term another key needs.** The entry
  `ボタンを押す】` re-inserted ボタン inside its own substitution marker, which
  blocked `R3ボタン` → `R3 button` and produced *"press the ali swapR3
  button."* Keyed as `を押す】` instead, both fire and the heading renders as
  `[R3 button press]`.

### Known limitation: small white-on-red tags

The `指令不可` tag reads as `'有イ司'` at confidence 0.004 -- detected, but the
recognition is wrong, so the low-confidence rescue cannot help: admitting
3-character readings would let brush artwork back in and gain nothing. Red
callout *sentences* on this page read correctly; it is only the short tags.


## Training pass: manual page 07/30 (2026-11-28)

The HUD guide (`画面の見方`): a diagram page, not prose. Thirteen short labels
scattered around a screenshot, every one of them **white on a black brush
block**, plus the 合戦図 legend. The first three pages in the regression set
are all dark-on-light body text, so nothing had exercised inverted text until
this page went in. It scored **13.80%** against 0.00-0.52% for the others.

### Light-on-dark headings were the whole gap

Every heading was detected -- the detector is polarity-agnostic -- but the
recognition model is trained on dark ink over light paper, so inverted crops
are out of domain. Two separate failures followed:

- **Dropped.** `撃破数` read correctly but at 0.095 confidence, under the 0.15
  floor, and at 3 characters it was too short for the low-confidence rescue.
  `連撃数`, `達成目標`, `天貨メダル` and `粋ゲージ` went the same way. The page
  lost those labels entirely.
- **Garbled.** `体力ゲージ` came back as `体カゲーシ`, `戦友の体力` as
  `勲あの体力`.

`EasyReader.reread_inverted` re-reads such a detection from an inverted, 2x
upscaled crop, which puts it back in the model's domain. `撃破数` goes 0.10 ->
0.89 and survives the filter; `天貨メダル` and `連撃数` come back correct.

### Confidence cannot arbitrate a polarity flip

The obvious design -- read both polarities, keep the more confident -- is
worse than doing nothing. The recognizer reports **0.98 for the wrong
`ハサラゲージ` and 0.48 for the correct `バサラゲージ`**, and 0.17 for a wrong
`連聖数` against 0.16 for the right `連撃数`. Confidence is calibrated within a
polarity, not across one. So the inverted read *replaces* the upright one
outright, and the decision of whether to re-read at all is made before either
text is compared.

### Two guards, both found by regression, not by reasoning

Replacing every light-on-dark detection scored 8.42% on page 07 but broke
pages 04-06, which had been perfect: it rewrites confident, already-correct
reads, turning `戦友が指令` (0.94) into `戦友か指令` and `指令円を合わせて`
(0.96) into `指令円を合わせてー`. Two gates fix that, both tuned by sweeping
`score.py`:

- `INVERT_BELOW` (0.35) -- only re-read when the upright read was weak. The
  damage above was all in the 0.5-1.0 confidence band.
- `INVERT_MAX_ASPECT` (8) -- only re-read short labels. Re-detecting inside a
  wide crop re-segments it, and on page 04's dense button rows that merged
  neighbouring labels and destroyed a paragraph boundary. Stable anywhere in
  5-10; breaks at 12.

Override either with `JAOCR_INVERT_BELOW` / `JAOCR_INVERT_MAX_ASPECT` to
re-tune. Raising `INVERT_BELOW` to 0.8 buys another 1.3 points on page 07 and
gives them straight back on 04 and 06 -- total error across the set is flat
from 0.35 to 1.0, so 0.35 wins on the tiebreak of regressing nothing.

Cost is ~1% of page-mode wall time (12.17s -> 12.33s): the gates mean only a
handful of boxes are ever re-read.

### It also fixed the page 06 white-on-red tag

The `指令不可` limitation recorded above is gone -- it re-reads as `指令不可`
and page 06 went 0.52% -> 0.00%. The note is kept for the reasoning, but the
conclusion that the rescue "cannot help" was wrong: it could not help *in the
upright polarity*.

### Scores

| page | before | after |
|------|--------|-------|
| 04   | 0.00%  | 0.00% |
| 05   | 0.00%  | 0.00% |
| 06   | 0.52%  | 0.00% |
| 07   | 13.80% | 6.06% |

(Superseded by the 08/30 pass below, which replaced the polarity test and took
page 07 to 3.70%. The reasoning here still holds; the thresholds moved.)

9.76% of page 07 is the pipeline fix alone; the remaining step to 6.06% comes
from nine map entries for headings the inversion does not reach (`体カゲーシ`
was confident enough to keep, and both polarities agree on `ハ` for `バ`).
Those entries are a wordlist, so **6.06% is not a generalisation estimate** --
9.76% is the honest number for an unseen page of this kind.

### What is left on page 07

All 13 headings are now correct. The residue is body text and the tiny HUD
labels inside the embedded screenshot: `類得` for `獲得`, `浪つていき` for
`減っていき`, `撃磁した` for `撃破した`, and the `気絶します` line dropping out
of its block. The in-screenshot gameplay text (`武田が心得ひとつ！`...) is
excluded from `page07.txt` -- it is far below the resolution either engine
reads, and manga-ocr hallucinates fluent nonsense at it.


## Training pass: manual page 08/30 (2026-11-28)

The player-info page: four white-on-dark section bars, five **gold** label
chips, six small mark tags, and two screenshot captions. Captured to test the
inverted-heading fix from the 07/30 pass against a page it had never seen.

### The fix barely generalised, and the page said why

11.94% -> 11.71%. One character. The 07/30 fix keyed on an explicit
`_is_light_on_dark` test, and page 08 labels its sections with **white text on
a bright gold chip**: the background is not dark, so the test returned False
and the re-read never ran. Inverting those crops fixes them outright --
`取得技` reads as `町得す` at 0.014 upright and `取得技` at 0.68 inverted.

Three polarity predicates were tried and all of them failed on some real
label:

- dark-background majority -- misses the gold chips entirely.
- Otsu class means -- the chips are *three* levels (dark outline, gold ground,
  white glyph), so Otsu splits outline-vs-rest and calls gold+white the
  background.
- border ring vs interior -- rejects plain white-on-black headings such as
  `撃破数`.

### So the polarity test was deleted

What replaced it asks nothing about polarity: re-read any weak detection, and
keep the inverted read only when the model becomes **much** more confident --
`INVERT_GAIN` (2.0) times the upright confidence and `INVERT_MIN_LIFT` (0.05)
above it. A large jump is itself the evidence that the crop was out of domain
upright.

This is not the "keep whichever is more confident" rule the 07/30 pass ruled
out, and the distinction matters. That rule compares two *plausible* reads and
fails, because confidence is calibrated within a polarity: 0.98 for the wrong
`ハサラゲージ` against 0.48 for the right `バサラゲージ`. This one only ever
fires when the upright read is already weak, and asks for a jump rather than a
win. Tuned over both gates on all five pages; `INVERT_BELOW` no longer changes
any score and is kept only as a cheap early-out that skips a second OCR call
on confident boxes.

### A rescued detection must still look like text, not artwork

The permissive gate let page 05's brush heading back in: 318px tall against a
32px median, it reads as `妙動バ坐香` at 0.000 upright and is dropped, but
inverted it invents a 31-character line at 0.48 and cleared the floor. The
low-confidence rescue already refuses artwork on height; the re-read now
refuses it on the same ground, or it hands the rescue a laundered confidence.
Caught only because `score.py` reports the character delta -- the CER was
0.00% either way, since extra text is free under infix scoring.

### Scores

| page | before this pass | after |
|------|------------------|-------|
| 04   | 0.00%            | 0.00% |
| 05   | 0.00%            | 0.00% |
| 06   | 0.00%            | 0.00% |
| 07   | 6.06%            | 3.70% |
| 08   | 11.94%           | 5.41% |

Page 08 attribution, measured with the map disabled -- it is the one page the
map was not built from, so this is the honest read on how far each piece
carries:

| page 08 | CER |
|---------|-----|
| raw pipeline | 14.19% |
| + the inversion fix | 12.61% |
| + the 150-entry map built on pages 04-07 | 10.36% |
| + 19 map entries from this page | 5.41% |

The middle row is the part that transfers: a wordlist built on four earlier
pages took 1.6 points off a page it had never seen. The last row does not
transfer, so **12.61% is the number to expect on an unseen page**, and the
pipeline-only share of this pass is 14.19% -> 12.61%.

Page-mode wall time is unchanged (~11-12s); the gates keep the second OCR call
rare.

### What is left on page 08

`各種マーク説明` and the `！印` tag are still missed, and the two screenshot
captions (`発動OK！`, `発動中！`) are never detected -- all three are small
text over busy artwork rather than a polarity problem. The in-screenshot HUD
strings (`戦国大将軍`, `砥石 30個`, `無間之加`) are excluded from
`page08.txt`, as on page 07.


## Engine bake-off: MeikiOCR added (2026-11-29)

`--ocr meiki` runs [MeikiOCR](https://github.com/rtr46/meikiocr), the OCR that
the [Interpreter](https://github.com/bquenin/interpreter) screen translator
ships with: an ONNX model trained on Japanese *video-game* text rather than on
documents or manga panels. `MeikiReader` implements the same two methods as
`EasyReader`, so page mode and the live panel both take it without a special
case, and `score.py --ocr {easy,manga,meiki}` scores any of them.

Install: `pip install meikiocr` (numpy, opencv-python-headless,
huggingface-hub, onnxruntime -- all already present in the jaocr env at the
versions it wants, so nothing else moved). The wheel is the CPU-only ONNX
build; there is no CUDA provider installed, and it still reads a 1080p page in
~0.9s.

### Results over the whole regression set

| page | easy raw | **meiki raw** | manga raw | easy+map | meiki+map |
|------|----------|---------------|-----------|----------|-----------|
| 04   |  9.92%   |  **5.98%**    |  —        | **0.00%** | 4.33% |
| 05   | 11.50%   |  **6.78%**    |  —        | **0.00%** | 6.57% |
| 06   |  7.85%   |  **2.36%**    |  —        | **0.00%** | 2.09% |
| 07   |  8.75%   |  **7.41%**    |  —        | **3.70%** | 7.07% |
| 08   | 12.61%   |  **9.46%**    |  —        | **5.41%** | 8.78% |
| all  | 10.27%   |  **6.39%**    |  —        | **1.46%** | 5.59% |

With the map, `manga` scores 24.94 / 27.52 / 23.56 / 11.45 / 62.39% -- it
collapses on page 08, where it hallucinates fluent text over the small HUD
strings and loses 186 characters against the transcription. It stays only for
the single-line panel case it was built for.

### Two findings that point opposite ways

**MeikiOCR is the better reader.** It wins on all five pages raw, 153 errors
against 246 -- 38% fewer -- on CPU, against EasyOCR on the 3060. It reads the
white-on-dark and white-on-gold headings that the 07/30 and 08/30 passes spent
their effort on, with no inversion machinery at all.

**EasyOCR still produces the better final text, today.** 1.46% against 5.59%,
because the 169-entry correction map was built from EasyOCR's specific
misreads -- `ハサラゲージ`, `体カゲーシ`, `実緩ランク`. MeikiOCR does not make
those mistakes, so the map barely fires for it: it takes MeikiOCR only from
6.39% to 5.59%, against EasyOCR's 10.27% to 1.46%.

So the default stays `easy`. The honest reading is that ~8.8 of EasyOCR's 8.81
point advantage is a wordlist hand-fitted to these five pages, which is worth
nothing on page 09. On an unseen page the order reverses: expect ~6.4% from
meiki against ~10.3% from easy. Rebuilding the map against MeikiOCR's error
profile is the obvious next experiment, and would likely make it the default.

### Measuring this wrong first

The first benchmark scored MeikiOCR at **44% CER** and that was the harness,
not the engine. MeikiOCR returns line detections in page order; on a
two-column manual page the columns interleave, and `score.py` charges every
line spliced into the middle of a truth paragraph as insertions. `group_blocks`
is what keeps that from happening to the easy path, and it is a *layout* stage,
not an OCR one. Both engines now go through the same `merge_row_runs` +
`group_blocks` assembly, which is what makes the numbers above comparable --
a reminder that this scorer measures the pipeline, not the model.

## Fine-tuning the recogniser: japanese_g2 -> sb4_g2 (2026-11-29)

> Numbers in this section use the **old** metric, which stripped `、` and `。`
> before scoring. They are kept as written for the record. The section after
> it re-measures everything under the current metric.

Every pass up to here left the weights alone and grew a correction map around
them. That map is now 169 entries hand-fitted to five pages, and the bake-off
above put a number on what it is worth on page 09: nothing. This pass changes
the weights instead. `--ocr sb4` is the result; `--ocr easy` still loads stock
japanese_g2, so the two stay comparable.

### What the map was actually working around

japanese_g2 has **2214 character classes**, and `□ △ ○ × ＋ ↑ ↓ ← →` are not
among them. Neither are `粋`, `獲`, `携`, `況`, `握`, `殴`, or fullwidth
`！（）／`. The model cannot emit those characters at all, so `□→ロ`, `×→メ`
and `粋ゲージ→耕ゲージ` were never misreads it could learn to fix -- `ロ` and
`耕` are simply the nearest characters it owns.

Measured over the five transcriptions: **2.80% of all characters on those
pages are unreachable**, a CER floor that no amount of training touches. `粋`
alone appears 9 times, and page 05 is the 粋の至り page.

So the first half of this pass is surgery, not training: the Prediction layer
goes from 2215 to **2974** classes (2973 characters + CTC blank). The new
charset is the old one with characters appended, so rows 0..2214 keep their
trained weights at unchanged indices and only the new rows start fresh (small
normal init, bias -4 so they begin unlikely).

### Training data: the game's own text in the game's own fonts

Two things turned out to be sitting on disk already.

- `nativePS3/rom/**/*.arc` are MT Framework archives (PS3 big-endian, magic
  `\0CRA`). `finetune/arc.py` unpacks them; the message files inside are GMD
  (`\0DMG`). **35,943 unique Japanese strings, 638k characters** out of 3,146
  archives -- the exact in-domain vocabulary, no transcription by hand.
- RPCS3's `dev_flash/data/font/` holds the real PS3 system fonts
  (`SCE-PS3-NR-R-JPN`, `NR-B`, `SR-R`), so synthetic lines are drawn in the
  typeface the console actually renders with rather than a lookalike.

`finetune/synth.py` renders those strings through four regimes matching the
failure classes earlier passes documented -- `paper` (04-06 body text),
`brush` (07's white-on-black labels), `chip` (08's white-on-gold bars),
`callout` (06's red tags) -- then puts each line through the capture path:
blur, non-native rescale, gamma and contrast jitter, noise, JPEG ringing.
Button glyphs are drawn as geometry, because that is what they are on screen.

Mixed in at 25%: **106 real labelled crops** from pages 04, 06 and 07, cut by
`finetune/harvest.py`. The label never comes from the model being trained --
MeikiOCR reads each crop only to *locate* it inside the hand transcription,
and the label is the matched span of that transcription. Crops that cannot be
placed confidently are dropped (106 kept of 149 detections) rather than
guessed, since a wrong label here teaches the exact mistake being removed.

**Pages 05 and 08 are never trained on**, neither as crops nor as text. They
are one light-on-dark page and one dark-on-light page, which keeps page 08 in
the role the 08/30 pass gave it: a page the work has never seen.

### Results

8000 steps, batch 32, ~15 minutes on the 3060 Laptop (6 GB). Recognition CER
over fixed crops -- no detection, no layout, so not comparable to the page
numbers below:

| crops | stock | fine-tuned |
|-------|-------|------------|
| pages 04/06/07 (in training) | 8.75% | 0.57% |
| **pages 05/08 (held out)**   | **11.62%** | **3.76%** |

Page CER through `score.py`, which is the pipeline end to end:

| | all 5 pages | held-out 05+08 |
|---|---|---|
| stock, no map              | 10.27% | 12.03% |
| stock + 169-entry map      |  1.46% |  2.58% |
| **fine-tuned, no map**     |  **2.59%** |  **4.40%** |
| fine-tuned + map           |  2.34% |  4.30% |

### Reading these honestly

**Stock+map still wins on these five pages, and that is the wrong comparison.**
The map was fitted to these exact pages -- including the two held out from
training, which earlier passes added entries for. Its 1.46% is a number about
five screenshots, not about the game.

The comparison that generalises is stock raw against fine-tuned raw: **10.27%
-> 2.59%**, and on pages the model has never seen, **12.03% -> 4.40%**. The
README's own estimate for stock on an unseen page was ~10.3%; the equivalent
estimate is now ~4.4%.

**The map has mostly done its job and can go.** It took stock from 10.27% to
1.46% -- 8.81 points. It takes the fine-tuned model from 2.59% to 2.34%: 0.25
points. Most of what it encoded is now in the weights, and the remainder is
worth keeping only until the next unseen page says otherwise.

**The corpus and the eval set are disjoint.** None of the 25 truth lines on
pages 05 and 08 appear in the 35,943-string training corpus, verbatim or as
sub/superstrings -- the manual is not stored as GMD text. The model did not
train on the sentences it is scored on.

### What is left

`ロック` still reads as `口ック` (katakana ロ against kanji 口 -- a genuine
shape collision this charset cannot disambiguate without context), and the
worst held-out crop, `強力な連携必殺技!`, is small text over busy artwork.
Page 07 and 08 now report +30 and +20 characters against their transcriptions
with more blocks than before: the model has started reading the in-screenshot
HUD strings those transcriptions deliberately exclude. That is correct output
being counted as surplus, not a regression.

### Files

    finetune/arc.py      MT Framework ARC unpacker (PS3 big-endian)
    finetune/gmd.py      Japanese strings out of GMD message files
    finetune/synth.py    synthetic lines, real PS3 fonts, 4 style regimes
    finetune/harvest.py  real labelled crops, transcription-anchored
    finetune/train.py    charset surgery + CTC fine-tune
    finetune/bench.py    recognition-only CER (crops, not pages)
    finetune/install.py  installs as an EasyOCR user network
    finetune/recog.py    shared loader, preprocessing copied from EasyOCR

Rebuild end to end:

    $ENV finetune/train.py --steps 8000     # ~15 min, writes japanese_g2_sb4.pth
    $ENV finetune/install.py                # -> ~/.EasyOCR/{model,user_network}
    $ENV score.py --ocr sb4 --no-fixes      # model alone, no correction map

## Closing the ® and mixed-script gaps (2026-11-30)

The 11-29 pass claimed a ~2.6% page CER and an honest-looking held-out number.
Pointing it at a page captured live -- which turned out to be **09/30 of the
same manual**, the literal "page 09" earlier sections kept using as shorthand
for *unseen* -- showed it reading `オート` as `はート` and `セーブ` as
`セープ` where stock EasyOCR got both right. That page is now
`testdata/page09.{png,txt}`, 23 paragraphs and 769 scored characters,
transcribed by eye like the others.

### The metric was not just lenient, it was teaching the model to be wrong

`score.py` stripped `、` and `。` before scoring, so dropped punctuation was
invisible in every number this project ever reported. That alone would only be
a reporting gap. The damage was that `harvest.py` labels each real crop with
`norm(truth)` -- the same function -- so **44 of 105 training labels had their
punctuation deleted**, and a quarter of every training batch was actively
teaching the recogniser to omit `。`. The metric was feeding the training set.

`norm()` now strips whitespace only. NFKC still folds fullwidth forms, so `（`
and `，` score the same as `(` and `,`.

### Three fixes to the synthesiser

- **Random character soup removed.** 8% of samples were strings of unrelated
  characters, drawn to give the new charset rows gradient. They taught the
  BiLSTM that any character may follow any other, which is precisely how
  `オート` decodes as `はート`. New characters are still oversampled, but only
  through real corpus lines that contain them.
- **Blur tied to glyph height.** Was a flat 0.2-0.9px sigma; that is mild on a
  34px glyph and erases the dakuten stroke on a 15px one, which cost `ブ`/`プ`
  across the board. Now 0.012-0.030 x the rendered size.
- **Mixed script generated.** The game's own GMD strings are 99.2% pure
  Japanese and contain **no `®` at all**, so a charset row for `®` had no
  training data behind it -- the first retrain produced it 0 times out of 5 on
  page 09. `_latin()` now emits generic platform tokens (`DLC`, `HDD`, `START`,
  `Brand®N`, `5,000KB`, `P.12`, invented uppercase words) and `_mixed()`
  splices them into real corpus sentences at random positions.

Splicing rather than writing sentences by hand is the point: hand-authored
mixed-script phrases would mean copying the scored page's own wording into the
training set, which is the correction map's mistake wearing a different hat.
The Japanese stays natural and in-domain; only the script boundary -- the part
that was failing -- is synthetic.

### Results, all under the current metric

| | pages 04-08 | **page 09 (unseen)** | all six |
|---|---|---|---|
| stock, no map | 12.88% | 20.42% | 14.65% |
| stock + 181-entry map | 4.31% | 20.29% | 8.06% |
| fine-tuned v2 (punctuation + blur + soup), no map | 3.71% | 18.99% | 7.29% |
| **fine-tuned v3 (+ mixed script), no map** | **3.35%** | **15.86%** | **6.29%** |
| fine-tuned v3 + map | 2.95% | 14.82% | 5.74% |

`®` now reads correctly in `PlayStation®3本体のHDDに` and `PlayStation®4版`
(2 of 5, against 0 before); the three misses are in low-contrast red-on-pink
note text.

### What page 09 settled

**The correction map is worth 8.57 points on the five pages it was fitted to
and 0.13 points on page 09.** Earlier sections predicted the map was worth
roughly nothing on an unseen page. That is now measured rather than argued.

**The fine-tuned model needs no map.** At 3.35% with the map switched off it
beats stock-plus-map (4.31%) on the very pages the map was built for, and by
4.4 points on the page neither was tuned for (15.86% against 20.29%).

### A caution about the crop metric

Held-out *crop* CER went the wrong way across this pass (3.72% -> 4.14%) while
every *page* number improved. The crop set is 67 images from pages 05 and 08
only, so it contains almost no Latin and under-weights exactly what this pass
fixed. `bench.py` is a fast training signal; `score.py` is the verdict.

### Still open on page 09

`PlayStation恩3` (one `®` read as `恩`) and the red-on-pink `※` notes, which
are a contrast-and-size problem rather than a script one. Page 09 at 15.86%
remains far above pages 04-08 at 3.35%, so one genuinely unseen page is still
worth about five times the error of the tuned ones -- a useful reminder of
what these numbers mean before another page joins the set.
