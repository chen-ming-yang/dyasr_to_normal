#!/usr/bin/env python3
"""Decode side: one wav per normal pronunciation, concatenated at inference.

Each sample in syllable_lib_v2 is already a slice of a cloned normal wav
(a0, a1). This cuts those slices once. Decoding a pinyin sequence only
reads and joins the files. No codec, s2mel, or BigVGAN.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path("/cmy/cmy/dysa")
LIB = ROOT / "runs/dsr/syllable_lib_v2/meta.jsonl"
BANK = ROOT / "runs/dsr/pron_wav_v2"
SR = 24000
FADE_MS = 8


def _fade(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 0 or len(x) < 2 * n:
        return x
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    y = x.copy()
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def build_bank(lib: Path = LIB, bank: Path = BANK) -> dict:
    bank.mkdir(parents=True, exist_ok=True)
    index = {"sr": SR, "fade_ms": FADE_MS, "pinyin": {}}
    n_ok = n_skip = 0
    cache: dict[str, tuple[np.ndarray, int]] = {}
    for line in open(lib):
        row = json.loads(line)
        py = row["pinyin"]
        paths = []
        for i, s in enumerate(row["samples"]):
            src = s["normal_wav"]
            if src not in cache:
                wav, sr = sf.read(src, dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(1)
                cache[src] = (wav, sr)
            wav, sr = cache[src]
            if sr != SR:
                raise SystemExit(f"unexpected sr {sr} in {src}")
            a = max(0, int(round(float(s["a0"]) * SR)))
            b = min(len(wav), int(round(float(s["a1"]) * SR)))
            if b - a < int(0.02 * SR):
                n_skip += 1
                continue
            rel = f"{py}/{i:03d}.wav"
            dest = bank / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            sf.write(dest, wav[a:b], SR)
            paths.append(rel)
            n_ok += 1
        if paths:
            index["pinyin"][py] = paths
    with open(bank / "index.json", "w") as f:
        json.dump(index, f, ensure_ascii=False)
    print(f"bank {n_ok} wavs, skipped {n_skip}, pinyin {len(index['pinyin'])} -> {bank}")
    return index


class PronBank:
    def __init__(self, bank: Path = BANK):
        self.bank = bank
        self.index = json.loads((bank / "index.json").read_text())
        self.sr = int(self.index["sr"])
        self.fade = int(self.sr * self.index.get("fade_ms", FADE_MS) / 1000)

    def piece(self, pinyin: str, which: int = 0) -> np.ndarray | None:
        paths = self.index["pinyin"].get(pinyin)
        if not paths:
            return None
        which = min(which, len(paths) - 1)
        wav, sr = sf.read(self.bank / paths[which], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(1)
        if sr != self.sr:
            raise SystemExit(f"bank sr {sr} != {self.sr}")
        return wav

    def concat(self, pinyins: list[str], which: int = 0) -> tuple[np.ndarray, list[str]]:
        parts = []
        missing = []
        for p in pinyins:
            wav = self.piece(p, which=which)
            if wav is None:
                missing.append(p)
                continue
            parts.append(_fade(wav, self.fade))
        if not parts:
            return np.zeros(int(0.1 * self.sr), dtype=np.float32), missing
        return np.concatenate(parts), missing


def main():
    build_bank()


if __name__ == "__main__":
    main()
