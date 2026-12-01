#!/usr/bin/env python3
"""Compare mel+BiLSTM vs waveform CNN onset models on the same splits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from train_onset import (
    build_model,
    hungarian_mae,
    load_split,
    peak_mae,
    peak_times,
    radius_frames,
    read_16k,
)

ROOT = Path("/cmy/cmy/dysa")
ALIGN = ROOT / "data/char_align/s06_v2"
CKPTS = {
    "mel_lstm": ROOT / "runs/char_align/small_wave_v2/best.pt",
    "wave_cnn": ROOT / "runs/char_align/small_wave_cnn_v2/best.pt",
    "wave_ctx": ROOT / "runs/char_align/small_wave_cnn_ctx/best.pt",
}


def load_model(arch: str, path: Path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck.get("arch", arch))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck.get("dev")


@torch.no_grad()
def scores(model, rows, device) -> dict:
    ordered, hung, within50, within100 = [], [], [], []
    for row in rows:
        wav = read_16k(Path(row["audio"]))
        logit = model(torch.from_numpy(wav).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
        prob = 1 / (1 + np.exp(-logit))
        n = len(row["onsets"])
        radius = radius_frames(len(prob), len(wav))
        ordered.append(peak_mae(prob, row["onsets"], n, wav_len=len(wav), radius=radius))
        pred = peak_times(prob, n, len(wav), radius=radius)
        hung.append(hungarian_mae(pred, row["onsets"]))
        gold = np.array(row["onsets"], dtype=np.float64)
        if len(pred) and len(gold):
            err = np.abs(pred[: min(len(pred), len(gold))] - gold[: min(len(pred), len(gold))])
            within50.append(float((err < 0.05).mean()))
            within100.append(float((err < 0.10).mean()))
        else:
            within50.append(0.0)
            within100.append(0.0)
    return {
        "n": len(rows),
        "mae_ordered": float(np.mean(ordered)),
        "mae_hungarian": float(np.mean(hung)),
        "within_50ms": float(np.mean(within50)),
        "within_100ms": float(np.mean(within100)),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {"models": {}}
    for arch, path in CKPTS.items():
        if not path.exists():
            print("missing", path, flush=True)
            continue
        model, train_dev = load_model(arch, path, device)
        rec = {"ckpt": str(path), "train_best_dev": train_dev}
        for split in ("dev", "test"):
            rec[split] = scores(model, load_split(ALIGN, split), device)
            print(
                f"{arch:9s} {split:4s} ordered {rec[split]['mae_ordered']:.3f}s  "
                f"hungarian {rec[split]['mae_hungarian']:.3f}s  "
                f"<50ms {rec[split]['within_50ms']:.2%}  <100ms {rec[split]['within_100ms']:.2%}",
                flush=True,
            )
        out["models"][arch] = rec
        del model
        torch.cuda.empty_cache()
    dest = ROOT / "runs/char_align/onset_compare_v2.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("wrote", dest, flush=True)


if __name__ == "__main__":
    main()
