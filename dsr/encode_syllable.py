#!/usr/bin/env python3
"""Encode side: dysarthric wav + gold char onsets -> pinyin sequence.

Classifier top-10 plus the syllable 4-gram. No vocoder and no waveform bank.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from pypinyin import Style, lazy_pinyin

from infer_lm import NgramLM, beam_search, frame_span
from semantic_frontend import SemanticFrontend, resample_to_16k
from train_syllable_cls import SyllableClassifier

ROOT = Path("/cmy/cmy/dysa")


def read_mono(path: Path):
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    return resample_to_16k(y, sr)


class SyllableEncoder:
    def __init__(self, cls_path: Path, ngram_path: Path, device: str = "cuda"):
        self.device = torch.device(device)
        self.fe = SemanticFrontend(device)
        ckpt = torch.load(str(cls_path), map_location="cpu", weights_only=False)
        self.id_to_pinyin = {int(k): v for k, v in ckpt["id_to_pinyin"].items()}
        self.cls = SyllableClassifier(d_in=1024, d_h=512, n_class=ckpt["n_class"]).to(self.device)
        self.cls.load_state_dict(ckpt["model"])
        self.cls.eval()
        self.lm = NgramLM(ngram_path)

    @torch.no_grad()
    def encode(self, wav_16k: np.ndarray, onsets: list[float], lm_weight: float = 0.3) -> tuple[list[str], list[str]]:
        dur = len(wav_16k) / 16000.0
        feat = self.fe.features(wav_16k)
        n = feat.shape[0]
        ends = list(onsets[1:]) + [dur]
        cands = []
        for start, end in zip(onsets, ends):
            a, b = frame_span(start, end, dur, n)
            if b - a < 2:
                continue
            seg = feat[a:b].unsqueeze(0)
            mask = torch.ones(1, seg.shape[1], dtype=torch.bool, device=self.device)
            logits = self.cls(seg.to(self.device), mask)
            probs = torch.softmax(logits, dim=-1)[0]
            top = torch.topk(probs, k=min(10, probs.shape[0]))
            cands.append([
                (self.id_to_pinyin[int(i)], float(np.log(max(float(p), 1e-12))))
                for i, p in zip(top.indices.cpu().numpy(), top.values.cpu().numpy())
            ])
        if not cands:
            return [], []
        seq = beam_search(cands, self.lm, beam_width=8, top_k=10, lm_weight=lm_weight)
        return list(seq), [c[0][0] for c in cands]


def gold_pinyin(chars: str) -> list[str]:
    return lazy_pinyin(chars, style=Style.TONE3)
