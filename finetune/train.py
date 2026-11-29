#!/usr/bin/env python
"""Fine-tune japanese_g2 on Sengoku Basara 4 text, with a widened charset.

The stock recogniser has 2214 character classes and cannot emit 粋, 獲, ！, or
any PS button glyph -- a hard CER floor on this game's text regardless of how
well it reads. So the Prediction layer is widened to the extended charset:
rows 0..2214 keep their trained weights (identical indices, since the new
charset is the old one with characters appended), the new rows start small.

Training data is synthetic lines rendered from the game's own GMD strings in
the real PS3 system fonts (synth.py), mixed with the real labelled crops
harvested from pages 04/06/07. Pages 05 and 08 are never trained on.
"""
import argparse, json, math, random, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import recog
from recog import IMG_H, build, out_width, prep

HERE = Path(__file__).resolve().parent


# ------------------------------------------------------------------ surgery
def widen(stock_path, base_chars, full_chars, device):
    """Load stock weights into a model with the extended output layer."""
    sd = torch.load(stock_path, map_location="cpu")
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    assert full_chars.startswith(base_chars), "extended charset must extend the base"
    net = build(len(full_chars) + 1, device)
    old_w, old_b = sd.pop("Prediction.weight"), sd.pop("Prediction.bias")
    missing = net.load_state_dict(sd, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    with torch.no_grad():
        n = old_w.shape[0]                       # 1 blank + len(base_chars)
        net.Prediction.weight[:n] = old_w.to(device)
        net.Prediction.bias[:n] = old_b.to(device)
        net.Prediction.weight[n:].normal_(0, 0.01)
        net.Prediction.bias[n:].fill_(-4.0)       # new classes start unlikely
    return net, n


# --------------------------------------------------------------------- data
class Batcher:
    def __init__(self, chars, real_dir, seed=0, real_frac=0.25, max_w=1000):
        from synth import Synth
        self.synth = Synth(seed=seed)
        self.rng = random.Random(seed)
        self.max_w = max_w
        self.stoi = {c: i + 1 for i, c in enumerate(chars)}
        self.real = []
        if real_dir and Path(real_dir, "labels.json").exists():
            items = json.loads(Path(real_dir, "labels.json").read_text(encoding="utf-8"))
            for it in items:
                im = Image.open(Path(real_dir, it["file"])).convert("L")
                if all(c in self.stoi for c in it["text"]):
                    self.real.append((im, it["text"]))
        self.real_frac = real_frac if self.real else 0.0

    def _aug_real(self, im):
        """Light only -- there are ~100 of these and they are ground truth."""
        rng = self.rng
        if rng.random() < 0.7:
            im = self.synth.degrade(im)
        else:
            w = max(8, int(im.width * IMG_H / im.height))
            im = im.resize((w, IMG_H), Image.BICUBIC)
        return im

    def sample(self):
        if self.rng.random() < self.real_frac:
            im, txt = self.rng.choice(self.real)
            return self._aug_real(im), txt
        return self.synth.render()

    def batch(self, n):
        items = []
        while len(items) < n:
            im, txt = self.sample()
            if not txt or im.width > self.max_w:
                continue
            if im.width // 4 < len(txt) + 1:          # CTC needs T > L
                continue
            items.append((im, txt))
        max_w = max(im.width for im, _ in items)
        x = torch.cat([prep(im, max_w).unsqueeze(0) for im, _ in items])
        targets = torch.cat([torch.tensor([self.stoi[c] for c in t],
                                          dtype=torch.long) for _, t in items])
        lengths = torch.tensor([len(t) for _, t in items], dtype=torch.long)
        return x, targets, lengths, [t for _, t in items]


# --------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(net, chars, items, device, bs=24):
    from bench import cer
    net.eval()
    d = n = 0
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        max_w = max(out_width(im) for im, _ in chunk)
        x = torch.cat([prep(im, max_w).unsqueeze(0) for im, _ in chunk]).to(device)
        idx = net(x, None).softmax(2).argmax(2).cpu().numpy()
        for row, (_, label) in zip(idx, chunk):
            out, prev = [], 0
            for k in row:
                k = int(k)
                if k != prev and k != 0:
                    out.append(chars[k - 1])
                prev = k
            e, ln = cer(label, "".join(out))
            d += e; n += ln
    net.train()
    return d / max(n, 1) * 100


def load_eval(d):
    items = json.loads(Path(d, "labels.json").read_text(encoding="utf-8"))
    return [(Image.open(Path(d, it["file"])).convert("L"), it["text"]) for it in items]


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--new-lr", type=float, default=2e-3,
                    help="learning rate for the newly added output rows")
    ap.add_argument("--real-frac", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--out", type=Path, default=HERE / "japanese_g2_sb4.pth")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = recog.base_charset()
    full = (HERE / "charset_full.txt").read_text(encoding="utf-8")
    net, n_old = widen(recog.STOCK, base, full, device)
    net.train()
    print(f"charset {len(base)} -> {len(full)}  (num_class {len(full)+1}), "
          f"{sum(p.numel() for p in net.parameters())/1e6:.2f}M params on {device}")

    # the untrained rows need a much larger step than the pretrained body
    new_rows = {"params": [], "lr": a.new_lr}
    body = {"params": [], "lr": a.lr}
    for name, p in net.named_parameters():
        (new_rows if name.startswith("Prediction") else body)["params"].append(p)
    opt = torch.optim.AdamW([body, new_rows], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[a.lr, a.new_lr], total_steps=a.steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    data = Batcher(full, HERE / "real", seed=a.seed, real_frac=a.real_frac)
    print(f"real crops in the mix: {len(data.real)} (frac {data.real_frac})")
    ev_real = load_eval(HERE / "eval_real")
    ev_train = load_eval(HERE / "real")

    best, t0 = 1e9, time.time()
    for step in range(1, a.steps + 1):
        x, targets, lengths, _ = data.batch(a.batch)
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            logits = net(x, None)
            logp = logits.float().log_softmax(2).permute(1, 0, 2)
            T = torch.full((x.size(0),), logp.size(0), dtype=torch.long)
            loss = F.ctc_loss(logp, targets, T, lengths, blank=0,
                              zero_infinity=True)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        scaler.step(opt); scaler.update(); sched.step()

        if step % 100 == 0:
            print(f"  step {step:5d}  loss {loss.item():6.3f}  "
                  f"{(time.time()-t0)/step:.2f}s/step", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            held = evaluate(net, full, ev_real, device)
            seen = evaluate(net, full, ev_train, device)
            flag = ""
            if held < best:
                best = held
                torch.save({"model": net.state_dict(), "charset": full},
                           a.out)
                flag = "  <- saved"
            print(f"step {step:5d}  held-out(05,08) {held:6.2f}%  "
                  f"train-pages(04,06,07) {seen:6.2f}%{flag}", flush=True)
    print(f"best held-out CER {best:.2f}%  -> {a.out}")


if __name__ == "__main__":
    main()
