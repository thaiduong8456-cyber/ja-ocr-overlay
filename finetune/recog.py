#!/usr/bin/env python
"""Load japanese_g2 (stock or fine-tuned) and read a crop, matching EasyOCR.

Preprocessing is copied from easyocr.recognition.AlignCollate/NormalizePAD so
a stock-weight run here reproduces EasyOCR's own output: grey, bicubic resize
to height 64 keeping ratio, scale to [-1,1], right-pad by edge replication.
CTC blank is index 0, characters 1..N, as in easyocr.utils.CTCLabelConverter.
"""
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
STOCK = Path.home() / ".EasyOCR/model/japanese_g2.pth"
IMG_H, IMG_W = 64, 1200


def base_charset():
    from easyocr.config import recognition_models
    return recognition_models["gen2"]["japanese_g2"]["characters"]


def build(num_class, device):
    # japanese_g2 is the VGG-backbone recogniser, not the ResNet one in
    # easyocr.model.model -- its checkpoint keys are a flat ConvNet Sequential.
    from easyocr.model.vgg_model import Model
    m = Model(input_channel=1, output_channel=256, hidden_size=256,
              num_class=num_class)
    return m.to(device)


def out_width(img):
    """Width `prep` will produce. Callers sizing a batch must use this, not
    their own floor-divide, or the padded tensors differ by a pixel."""
    w, h = (img.size if hasattr(img, "size") else (img.shape[1], img.shape[0]))
    return min(IMG_W, max(1, math.ceil(IMG_H * (w / float(h)))))


def prep(img, max_w=None):
    """One crop -> (1, 64, W) float tensor in [-1, 1]."""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    img = img.convert("L")
    rw = out_width(img)
    img = img.resize((rw, IMG_H), Image.BICUBIC)
    t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
    t = t.sub_(0.5).div_(0.5).unsqueeze(0)
    if max_w and max_w > rw:                       # pad by edge replication
        pad = t[:, :, -1:].expand(1, IMG_H, max_w - rw)
        t = torch.cat([t, pad], dim=2)
    return t


class Recognizer:
    def __init__(self, model=None, charset=None, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if charset:
            chars = Path(charset).read_text(encoding="utf-8")
        elif model:
            chars = (HERE / "charset_full.txt").read_text(encoding="utf-8")
        else:
            chars = base_charset()
        self.chars = chars
        self.net = build(len(chars) + 1, self.device)
        sd = torch.load(model or STOCK, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "model" in sd:      # our training checkpoint
            self.chars = chars = sd.get("charset", chars)
            sd = sd["model"]
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        self.net.load_state_dict(sd)
        self.net.eval()

    def decode(self, idx):
        out, prev = [], 0
        for i in idx:
            i = int(i)
            if i != prev and i != 0:
                out.append(self.chars[i - 1])
            prev = i
        return "".join(out)

    @torch.no_grad()
    def read(self, img):
        return self.read_batch([img])[0]

    @torch.no_grad()
    def read_batch(self, imgs):
        tensors = [prep(i) for i in imgs]
        max_w = max(t.shape[2] for t in tensors)
        batch = torch.cat([prep(i, max_w).unsqueeze(0) for i in imgs]).to(self.device)
        logits = self.net(batch, None)
        idx = logits.softmax(2).argmax(2).cpu().numpy()
        return [self.decode(row) for row in idx]
