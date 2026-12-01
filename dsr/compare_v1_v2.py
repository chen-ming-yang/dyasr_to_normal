#!/usr/bin/env python3
"""A/B the previous default converter against the v2-trained checkpoints.

Reuses the already-cloned normals in vc_listen_text_more so TTS variation
does not confound the comparison.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import soundfile as sf
import torch

ROOT = Path("/cmy/cmy/dysa")
sys.path.insert(0, str(ROOT / "index-tts-full"))
sys.path.insert(0, str(ROOT / "dsr"))

from duration import CharDuration, Vocab
from infer_from_normal import BIGVGAN_DIR, convert_chars, peak_norm
from indextts.s2mel.modules.bigvgan import bigvgan
from vc_model import MelVC

SRC = ROOT / "runs/dsr/vc_listen_text_more"
OUT = ROOT / "runs/dsr/vc_listen_v2_compare"
CKPTS = {
    "v1": {
        "dur": ROOT / "runs/dsr/train_duration/best.pt",
        "vc": ROOT / "runs/dsr/train_vc_wsola_stft/best.pt",
    },
    "v2": {
        "dur": ROOT / "runs/dsr/train_duration_v2/best.pt",
        "vc": ROOT / "runs/dsr/train_vc_wsola_stft_v2/best.pt",
    },
}


def load_pair(dur_path: Path, vc_path: Path, device):
    dur_ck = torch.load(dur_path, map_location="cpu", weights_only=False)
    vocab = Vocab.from_dict(dur_ck["vocab"])
    dur_model = CharDuration(vocab.size).to(device).eval()
    dur_model.load_state_dict(dur_ck["model"])
    vc_ck = torch.load(vc_path, map_location="cpu", weights_only=False)
    vc = MelVC(
        channels=vc_ck.get("args", {}).get("channels", 192),
        dropout=vc_ck.get("args", {}).get("dropout", 0.1),
    ).to(device).eval()
    vc.load_state_dict(vc_ck["model"])
    return dur_model, vocab, vc


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bv = bigvgan.BigVGAN.from_pretrained(str(BIGVGAN_DIR), use_cuda_kernel=False)
    bv.remove_weight_norm()
    bv = bv.eval().to(device)
    folders = sorted(p for p in SRC.iterdir() if p.is_dir() and (p / "normal_chars.json").exists())
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for tag, ck in CKPTS.items():
        dur_model, vocab, vc = load_pair(ck["dur"], ck["vc"], device)
        for folder in folders:
            rec = json.loads((folder / "normal_chars.json").read_text())
            wav, sr = sf.read(str(folder / "normal.wav"), dtype="float32")
            dest = OUT / folder.name
            dest.mkdir(parents=True, exist_ok=True)
            sf.write(dest / "normal.wav", wav, sr)
            stretched, pred, pred_dur = convert_chars(
                wav, sr, rec["chars"], dur_model, vocab, vc, bv, device,
            )
            sf.write(dest / f"stretch_{tag}.wav", stretched, 22050)
            sf.write(dest / f"pred_{tag}.wav", peak_norm(pred), 22050)
            item = {
                "id": folder.name,
                "text": rec.get("text"),
                "tag": tag,
                "pred_dur": round(pred_dur, 3),
            }
            summary.append(item)
            print(f"{tag} {folder.name} {rec.get('text')} {pred_dur:.2f}s", flush=True)
        del dur_model, vc
        torch.cuda.empty_cache()
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print("done ->", OUT, flush=True)


if __name__ == "__main__":
    main()
