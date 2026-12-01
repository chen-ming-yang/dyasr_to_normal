#!/usr/bin/env python3
"""Train a frame-level character-onset detector on S06 v2 annotations.

Input is 16 kHz dysarthric audio. Target is a Gaussian bump at each manual
character onset. Decode by taking the n_char strongest local peaks.

Default arch is wave_ctx: a waveform CNN at 5 ms frames, an utterance
summary, and a bidirectional LSTM over the whole sentence. wave_cnn (10 ms,
local only) and mel_lstm stay available for comparison.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset

ROOT = Path("/cmy/cmy/dysa")
SR = 16000
N_MELS = 64
N_FFT = 400
HOP = 160  # 10 ms, used by mel_lstm and the local wave_cnn
HOP_CTX = 80  # 5 ms, used by wave_ctx
SIGMA = 2.0  # frames at HOP; 20 ms
SIGMA_SEC = SIGMA * HOP / SR
DEFAULT_DIR = {
    "wave_ctx": "small_wave_cnn_ctx",
    "wave_cnn": "small_wave_cnn_v2",
    "mel_lstm": "small_wave_v2",
}


def load_split(align: Path, split: str) -> list[dict]:
    return [json.loads(line) for line in open(align / f"{split}.jsonl")]


def read_16k(path: Path) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        y = torchaudio.functional.resample(
            torch.from_numpy(y).unsqueeze(0), sr, SR
        ).squeeze(0).numpy()
    return np.ascontiguousarray(y, dtype=np.float32)


def onset_target(
    n_frames: int,
    onsets: list[float],
    hop: int = HOP,
    sr: int = SR,
    sigma: float = SIGMA,
) -> np.ndarray:
    t = np.zeros(n_frames, dtype=np.float32)
    frames = np.arange(n_frames)
    for onset in onsets:
        c = onset * sr / hop
        t = np.maximum(t, np.exp(-0.5 * ((frames - c) / sigma) ** 2))
    return t


class OnsetSet(Dataset):
    def __init__(
        self,
        rows: list[dict],
        crop_sec: float | None,
        frame_mode: str = "mel",
        hop: int = HOP,
        sigma: float = SIGMA,
    ):
        self.items = []
        self.crop = None if crop_sec is None else int(crop_sec * SR)
        self.frame_mode = frame_mode
        self.hop = hop
        self.sigma = sigma
        for row in rows:
            wav = read_16k(Path(row["audio"]))
            self.items.append((wav, [float(x) for x in row["onsets"]]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        wav, onsets = self.items[idx]
        onsets = list(onsets)
        if self.crop is not None and len(wav) > self.crop:
            max_on = max(onsets) if onsets else 0.0
            hi = max(1, len(wav) - self.crop)
            start = random.randint(0, hi)
            # keep at least one onset in crop when possible
            if max_on * SR > self.crop:
                start = random.randint(0, max(1, int(max_on * SR) - self.crop // 2))
                start = min(start, hi)
            wav = wav[start : start + self.crop]
            shift = start / SR
            onsets = [t - shift for t in onsets if 0.02 <= t - shift < len(wav) / SR]
        if self.frame_mode == "wave":
            pad = (self.hop - len(wav) % self.hop) % self.hop
            if pad:
                wav = np.pad(wav, (0, pad))
            n_frames = max(1, len(wav) // self.hop)
            target = onset_target(n_frames, onsets, hop=self.hop, sigma=self.sigma)
        else:
            n_frames = 1 + max(0, (len(wav) - N_FFT) // HOP)
            target = onset_target(n_frames, onsets)
        return torch.from_numpy(wav.astype(np.float32)), torch.from_numpy(target), len(onsets)


def collate(batch):
    wavs, targets, nchars = zip(*batch)
    max_w = max(w.numel() for w in wavs)
    max_t = max(t.numel() for t in targets)
    bw = wavs[0].new_zeros(len(wavs), max_w)
    bt = targets[0].new_zeros(len(targets), max_t)
    mask = torch.zeros(len(targets), max_t)
    for i, (w, t) in enumerate(zip(wavs, targets)):
        bw[i, : w.numel()] = w
        bt[i, : t.numel()] = t
        mask[i, : t.numel()] = 1.0
    lengths = torch.tensor([w.numel() for w in wavs], dtype=torch.long)
    return bw, bt, mask, torch.tensor(nchars), lengths


class WaveOnsetCNN(nn.Module):
    """1D CNN on the raw 16 kHz waveform, 10 ms frames (total stride 160)."""

    def __init__(self):
        super().__init__()
        layers: list[nn.Module] = []
        ch = 1
        for w in (32, 32, 64, 64, 128):
            layers += [
                nn.Conv1d(ch, w, kernel_size=8, stride=2, padding=3),
                nn.GELU(),
            ]
            ch = w
        layers += [nn.Conv1d(ch, 128, kernel_size=5, stride=5, padding=0), nn.GELU()]
        self.front = nn.Sequential(*layers)
        self.body = nn.Sequential(
            nn.Conv1d(128, 128, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(128, 128, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(128, 128, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(128, 1, 1),
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = wav.unsqueeze(1)
        pad = (HOP - x.size(-1) % HOP) % HOP
        if pad:
            x = F.pad(x, (0, pad))
        return self.body(self.front(x)).squeeze(1)


class WaveOnsetCtx(nn.Module):
    """Waveform CNN at 5 ms, plus an utterance vector and a BiLSTM.

    The CNN sees the waveform. The BiLSTM and the mean vector see the whole
    sentence, so a frame is scored with the rhythm of the rest of the utterance.
    """

    def __init__(self, hop: int = HOP_CTX):
        super().__init__()
        self.hop = hop
        layers: list[nn.Module] = []
        ch = 1
        for w in (32, 64, 128, 128):
            layers += [
                nn.Conv1d(ch, w, kernel_size=8, stride=2, padding=3),
                nn.GELU(),
            ]
            ch = w
        layers += [nn.Conv1d(ch, 128, kernel_size=5, stride=5), nn.GELU()]
        self.front = nn.Sequential(*layers)
        self.local = nn.Sequential(
            nn.Conv1d(128, 128, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(128, 128, 5, padding=4, dilation=2),
            nn.GELU(),
            nn.Conv1d(128, 128, 5, padding=8, dilation=4),
            nn.GELU(),
        )
        self.utt = nn.Linear(128, 128)
        self.rnn = nn.LSTM(128, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.head = nn.Linear(256, 1)

    def forward(self, wav: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        x = wav.unsqueeze(1)
        pad = (self.hop - x.size(-1) % self.hop) % self.hop
        if pad:
            x = F.pad(x, (0, pad))
        h = self.local(self.front(x)).transpose(1, 2)  # [B, F, C]
        frames = h.size(1)
        if lengths is None:
            frame_lens = torch.full((h.size(0),), frames, dtype=torch.long, device=h.device)
        else:
            frame_lens = torch.div(lengths, self.hop, rounding_mode="floor").clamp(min=1, max=frames)
        idx = torch.arange(frames, device=h.device)
        m = (idx.unsqueeze(0) < frame_lens.unsqueeze(1)).unsqueeze(-1).to(h.dtype)
        g = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
        h = h + self.utt(g).unsqueeze(1)
        packed = nn.utils.rnn.pack_padded_sequence(
            h, frame_lens.detach().cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=frames)
        return self.head(h).squeeze(-1)


class OnsetNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel = torchaudio_mel()
        self.conv = nn.Sequential(
            nn.Conv1d(N_MELS, 128, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(128, 128, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(128, 128, 5, padding=2),
            nn.GELU(),
        )
        self.rnn = nn.LSTM(128, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.head = nn.Linear(256, 1)

    def _mel(self, wav: torch.Tensor) -> torch.Tensor:
        return torch.log(self.mel(wav).clamp_min(1e-5))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        mel = self._mel(wav)  # [B, M, T]
        h = self.conv(mel).transpose(1, 2)
        h, _ = self.rnn(h)
        return self.head(h).squeeze(-1)


def torchaudio_mel():
    import torchaudio

    return torchaudio.transforms.MelSpectrogram(
        sample_rate=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, center=False,
    )


def nms_peaks(prob: np.ndarray, n: int, radius: int = 3) -> np.ndarray:
    x = prob.copy()
    peaks = []
    for _ in range(max(n, 0)):
        i = int(x.argmax())
        if x[i] <= 0:
            break
        peaks.append(i)
        lo, hi = max(0, i - radius), min(len(x), i + radius + 1)
        x[lo:hi] = 0
    return np.array(sorted(peaks), dtype=np.int32)


def parabolic_delta(prob: np.ndarray, i: int) -> float:
    if i <= 0 or i >= len(prob) - 1:
        return float(i)
    y0, y1, y2 = float(prob[i - 1]), float(prob[i]), float(prob[i + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-8:
        return float(i)
    return float(i) + float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))


def radius_frames(n_frames: int, wav_len: int, min_sep: float = 0.04) -> int:
    hop_sec = (wav_len / SR) / max(n_frames, 1)
    return max(1, int(round(min_sep / hop_sec)))


def peak_times(
    prob: np.ndarray,
    n_char: int,
    wav_len: int,
    radius: int = 3,
    refine: bool = False,
) -> np.ndarray:
    peaks = nms_peaks(prob, n_char, radius=radius)
    if len(peaks) == 0 or len(prob) == 0:
        return np.zeros(0)
    if refine:
        loc = np.array([parabolic_delta(prob, int(i)) for i in peaks], dtype=np.float64)
    else:
        loc = peaks.astype(np.float64)
    hop_sec = (wav_len / SR) / len(prob)
    return loc * hop_sec


def peak_mae(
    prob: np.ndarray,
    gold: list[float],
    n_char: int,
    wav_len: int | None = None,
    radius: int = 3,
    refine: bool = False,
) -> float:
    if wav_len is None:
        pred = nms_peaks(prob, n_char, radius=radius).astype(np.float64) * HOP / SR
    else:
        pred = peak_times(prob, n_char, wav_len, radius=radius, refine=refine)
    if len(pred) == 0 or n_char == 0:
        return 1.0
    gold = np.array(gold, dtype=np.float64)
    n = min(len(pred), len(gold))
    return float(np.abs(pred[:n] - gold[:n]).mean())


def hungarian_mae(pred: np.ndarray, gold: list[float]) -> float:
    gold = np.array(gold, dtype=np.float64)
    if len(pred) == 0 or len(gold) == 0:
        return 1.0
    cost = np.abs(pred[:, None] - gold[None, :])
    from scipy.optimize import linear_sum_assignment

    ri, ci = linear_sum_assignment(cost)
    return float(cost[ri, ci].mean())


def build_model(arch: str) -> nn.Module:
    if arch == "wave_ctx":
        return WaveOnsetCtx()
    if arch == "wave_cnn":
        return WaveOnsetCNN()
    return OnsetNet()


@torch.no_grad()
def evaluate(model, rows, device, min_sep: float = 0.04, refine: bool = False) -> dict:
    model.eval()
    ordered, hung, within50, within100 = [], [], [], []
    for row in rows:
        wav = read_16k(Path(row["audio"]))
        x = torch.from_numpy(wav).unsqueeze(0).to(device)
        logit = model(x).squeeze(0).cpu().numpy()
        prob = 1 / (1 + np.exp(-logit))
        n = len(row["onsets"])
        radius = radius_frames(len(prob), len(wav), min_sep)
        ordered.append(peak_mae(prob, row["onsets"], n, wav_len=len(wav), radius=radius, refine=refine))
        pred = peak_times(prob, n, len(wav), radius=radius, refine=refine)
        hung.append(hungarian_mae(pred, row["onsets"]))
        gold = np.asarray(row["onsets"], dtype=np.float64)
        if len(pred) and len(gold):
            err = np.abs(pred[: min(len(pred), len(gold))] - gold[: min(len(pred), len(gold))])
            within50.append(float((err < 0.05).mean()))
            within100.append(float((err < 0.10).mean()))
        else:
            within50.append(0.0)
            within100.append(0.0)
    return {
        "mae": float(np.mean(ordered)),
        "n": len(ordered),
        "mae_hungarian": float(np.mean(hung)),
        "within_50ms": float(np.mean(within50)),
        "within_100ms": float(np.mean(within100)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--align", type=Path, default=ROOT / "data/char_align/s06_v2")
    ap.add_argument("--arch", choices=("mel_lstm", "wave_cnn", "wave_ctx"), default="wave_ctx")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=8)
    args = ap.parse_args()
    if args.out is None:
        args.out = ROOT / "runs/char_align" / DEFAULT_DIR[args.arch]

    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    train_rows = load_split(args.align, "train")
    dev_rows = load_split(args.align, "dev")
    if args.arch == "wave_ctx":
        hop, sigma, crop = HOP_CTX, SIGMA_SEC * SR / HOP_CTX, None
        frame_mode = "wave"
    elif args.arch == "wave_cnn":
        hop, sigma, crop = HOP, SIGMA, 6.0
        frame_mode = "wave"
    else:
        hop, sigma, crop = HOP, SIGMA, 6.0
        frame_mode = "mel"
    train_ds = OnsetSet(train_rows, crop_sec=crop, frame_mode=frame_mode, hop=hop, sigma=sigma)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate, num_workers=0)

    model = build_model(args.arch).to(device)
    if args.arch == "wave_ctx":
        with torch.no_grad():
            for n in (800, 16000, 16080, 13 * SR):
                y = model(torch.zeros(1, n, device=device))
                expect = (n + (hop - n % hop) % hop) // hop
                if y.size(1) != expect:
                    raise RuntimeError(f"frame mismatch n={n} got {y.size(1)} expect {expect}")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"arch={args.arch} hop={hop} sigma={sigma:.2f}f crop={crop} params={n_params/1e6:.2f}M "
        f"train {len(train_rows)} dev {len(dev_rows)} device={device}",
        flush=True,
    )

    best = 1e9
    bad = 0
    log_path = args.out / "train_log.jsonl"
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        steps = 0
        for wav, target, mask, _n, lengths in train_loader:
            wav = wav.to(device)
            target = target.to(device)
            mask = mask.to(device)
            lengths = lengths.to(device)
            logit = model(wav, lengths) if args.arch == "wave_ctx" else model(wav)
            t = min(logit.size(1), target.size(1))
            logit = logit[:, :t]
            target = target[:, :t]
            mask = mask[:, :t]
            loss = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
            pos = (target > 0.3).float()
            w = 1.0 + 9.0 * pos
            loss = (loss * w * mask).sum() / mask.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item()
            steps += 1
        dev = evaluate(model, dev_rows, device)
        row = {"epoch": epoch, "train_loss": running / max(steps, 1), "dev_mae": dev["mae"]}
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"epoch {epoch:03d} train {row['train_loss']:.4f} dev_mae {dev['mae']:.3f}s "
            f"<50ms {dev['within_50ms']:.1%} <100ms {dev['within_100ms']:.1%}",
            flush=True,
        )
        ckpt = {"model": model.state_dict(), "arch": args.arch, "hop": hop, "epoch": epoch, "dev": dev}
        torch.save(ckpt, args.out / "last.pt")
        if dev["mae"] < best - 1e-4:
            best = dev["mae"]
            bad = 0
            torch.save(ckpt, args.out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {epoch}, best mae {best:.3f}s", flush=True)
                break
    best_ck = torch.load(args.out / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["model"])
    model.to(device)
    test_rows = load_split(args.align, "test")
    summary = {
        "arch": args.arch,
        "hop": hop,
        "best_epoch": best_ck.get("epoch"),
        "dev": evaluate(model, dev_rows, device),
        "dev_refined": evaluate(model, dev_rows, device, refine=True),
        "test": evaluate(model, test_rows, device),
        "test_refined": evaluate(model, test_rows, device, refine=True),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        f"best epoch {summary['best_epoch']} dev {summary['dev']['mae']:.3f}s "
        f"test {summary['test']['mae']:.3f}s <50ms {summary['test']['within_50ms']:.1%} "
        f"refined test {summary['test_refined']['mae']:.3f}s -> {args.out / 'best.pt'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
