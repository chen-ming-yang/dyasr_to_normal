#!/usr/bin/env python3
"""Run the text-conditioned dysarthric onset aligner on one wav + transcript."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from train_onset_text import (
    HOP,
    OUT_DEFAULT,
    WaveOnsetText,
    decode_onsets,
    read_16k,
)

HANZI = re.compile(r"[\u4e00-\u9fff]")


def han_chars(text: str) -> list[str]:
    return HANZI.findall(text)


def load_bundle(ckpt: Path, vocab_path: Path, device):
    vocab_obj = json.loads(vocab_path.read_text())
    char_to_id = vocab_obj["char_to_id"]
    unk = int(vocab_obj.get("unk", 1))
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = WaveOnsetText(n_chars=int(ck.get("vocab_size", max(char_to_id.values()) + 1)))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), char_to_id, unk, int(ck.get("hop", HOP))


@torch.no_grad()
def align(model, char_to_id, unk, wav_path: Path, text: str, device) -> dict:
    chars = han_chars(text)
    wav = read_16k(wav_path)
    ids = [char_to_id.get(c, unk) for c in chars]
    x = torch.from_numpy(wav).unsqueeze(0).to(device)
    ci = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    mask = torch.ones(1, len(ids), device=device)
    lens = torch.tensor([len(wav)], dtype=torch.long, device=device)
    logp = model(x, ci, lens, mask)
    onsets = decode_onsets(logp, mask, lens)[0].tolist()
    return {
        "audio": str(wav_path),
        "text": text,
        "chars": chars,
        "onsets": [round(t, 4) for t in onsets],
        "n_char": len(chars),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", type=Path, required=True)
    ap.add_argument("--text", type=str, required=True, help="reference or ASR transcript")
    ap.add_argument("--ckpt", type=Path, default=OUT_DEFAULT / "best.pt")
    ap.add_argument("--vocab", type=Path, default=OUT_DEFAULT / "char_vocab.json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char_to_id, unk, _hop = load_bundle(args.ckpt, args.vocab, device)
    rec = align(model, char_to_id, unk, args.wav, args.text, device)
    text = json.dumps(rec, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print("wrote", args.out, flush=True)
    else:
        print(text, flush=True)


if __name__ == "__main__":
    main()
