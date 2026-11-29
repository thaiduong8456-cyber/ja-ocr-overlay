#!/usr/bin/env python
"""Install the fine-tuned recogniser as an EasyOCR custom network.

EasyOCR takes a user model as three files: <name>.pth in the model directory,
plus <name>.py (defining Model) and <name>.yaml in user_network/. Then
easyocr.Reader(..., recog_network='<name>') picks it up, so the overlay needs
no fork of the recognition path.

Two details that silently break this if missed:
  * on GPU, get_recognizer loads into a DataParallel wrapper, so the keys in
    the .pth must carry the "module." prefix (on CPU it strips key[:7]);
  * setLanguageList intersects nothing but UNIONS lang_char with
    character_list, and every one of the 759 added characters is absent from
    easyocr's own ja_char.txt -- so character_list must be written and
    `symbols` must be left out, or the new classes are filtered at decode.
"""
import argparse
from pathlib import Path

import torch
import yaml

NAME = "sb4_g2"
MODEL_DIR = Path.home() / ".EasyOCR/model"
NET_DIR = Path.home() / ".EasyOCR/user_network"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path,
                    default=Path(__file__).resolve().parent / "japanese_g2_sb4.pth")
    ap.add_argument("--name", default=NAME)
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd, charset = ck["model"], ck["charset"]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    NET_DIR.mkdir(parents=True, exist_ok=True)

    out = {("module." + k if not k.startswith("module.") else k): v
           for k, v in sd.items()}
    torch.save(out, MODEL_DIR / f"{a.name}.pth")

    (NET_DIR / f"{a.name}.py").write_text(
        "# Fine-tuned japanese_g2: same VGG recogniser, wider output layer.\n"
        "from easyocr.model.vgg_model import Model  # noqa: F401\n", encoding="utf-8")

    cfg = {"imgH": 64,
           "lang_list": ["ja", "en"],
           "character_list": charset,
           "network_params": {"input_channel": 1, "output_channel": 256,
                              "hidden_size": 256}}
    (NET_DIR / f"{a.name}.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    print(f"installed {a.name}: {len(charset)} chars, num_class {len(charset)+1}")
    print(f"  {MODEL_DIR / (a.name + '.pth')}")
    print(f"  {NET_DIR / (a.name + '.yaml')}")


if __name__ == "__main__":
    main()
