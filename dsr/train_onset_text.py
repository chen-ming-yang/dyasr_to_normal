#!/usr/bin/env python3
"""Text-conditioned character-onset aligner for dysarthric speech.

Input: 16 kHz dysarthric wav + reference / ASR character sequence.
Output: one onset time per character.

The audio frontend matches wave_ctx (5 ms frames). Each character queries the
frame sequence with cross-attention; training uses a soft Gaussian target at
the manual onset. Decode is monotonic expectation over the remaining frames.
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
HOP = 80  # 5 ms
SIGMA_SEC = 0.02
PAD, UNK = 0, 1
OUT_DEFAULT = ROOT / "runs/char_align/small_wave_text_v2"
CTX_INIT = ROOT / "runs/char_align/small_wave_cnn_ctx/best.pt"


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


def build_char_vocab(rows: list[dict]) -> dict[str, int]:
    chars = sorted({c for r in rows for c in r["chars"]})
    return {c: i + 2 for i, c in enumerate(chars)}


def encode_chars(chars: list[str], vocab: dict[str, int]) -> list[int]:
    return [vocab.get(c, UNK) for c in chars]


class TextOnsetSet(Dataset):
    def __init__(self, rows: list[dict], vocab: dict[str, int], crop_sec: float | None = None):
        self.vocab = vocab
        self.crop = None if crop_sec is None else int(crop_sec * SR)
        self.items = []
        for row in rows:
            wav = read_16k(Path(row["audio"]))
            chars = list(row["chars"])
            onsets = [float(x) for x in row["onsets"]]
            self.items.append((wav, chars, onsets))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        wav, chars, onsets = self.items[idx]
        chars = list(chars)
        onsets = list(onsets)
        if self.crop is not None and len(wav) > self.crop:
            # keep a contiguous char span that fits the crop when possible
            max_on = max(onsets) if onsets else 0.0
            hi = max(1, len(wav) - self.crop)
            start = random.randint(0, hi)
            if max_on * SR > self.crop:
                start = random.randint(0, max(1, int(max_on * SR) - self.crop // 2))
                start = min(start, hi)
            wav = wav[start : start + self.crop]
            shift = start / SR
            kept = [(c, t - shift) for c, t in zip(chars, onsets) if 0.02 <= t - shift < len(wav) / SR]
            if not kept:
                # fall back to full utterance if crop emptied the labels
                wav, chars, onsets = self.items[idx]
            else:
                chars = [c for c, _ in kept]
                onsets = [t for _, t in kept]
        pad = (HOP - len(wav) % HOP) % HOP
        if pad:
            wav = np.pad(wav, (0, pad))
        n_frames = max(1, len(wav) // HOP)
        ids = encode_chars(chars, self.vocab)
        frames = [min(n_frames - 1, max(0, int(round(t * SR / HOP)))) for t in onsets]
        return (
            torch.from_numpy(wav.astype(np.float32)),
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(frames, dtype=torch.long),
            torch.tensor(onsets, dtype=torch.float32),
            len(wav),
        )


def collate(batch):
    wavs, ids, frames, onsets, wav_lens = zip(*batch)
    max_w = max(w.numel() for w in wavs)
    max_n = max(x.numel() for x in ids)
    bw = wavs[0].new_zeros(len(wavs), max_w)
    bi = torch.full((len(ids), max_n), PAD, dtype=torch.long)
    bf = torch.zeros(len(frames), max_n, dtype=torch.long)
    bo = torch.zeros(len(onsets), max_n, dtype=torch.float32)
    char_mask = torch.zeros(len(ids), max_n)
    for i, (w, x, f, o) in enumerate(zip(wavs, ids, frames, onsets)):
        bw[i, : w.numel()] = w
        bi[i, : x.numel()] = x
        bf[i, : f.numel()] = f
        bo[i, : o.numel()] = o
        char_mask[i, : x.numel()] = 1.0
    return bw, bi, bf, bo, char_mask, torch.tensor(wav_lens, dtype=torch.long)


class WaveOnsetText(nn.Module):
    """Waveform CNN + character cross-attention forced aligner."""

    def __init__(self, n_chars: int, d_model: int = 128):
        super().__init__()
        self.hop = HOP
        self.d_model = d_model
        layers: list[nn.Module] = []
        ch = 1
        for w in (32, 64, 128, 128):
            layers += [
                nn.Conv1d(ch, w, kernel_size=8, stride=2, padding=3),
                nn.GELU(),
            ]
            ch = w
        layers += [nn.Conv1d(ch, d_model, kernel_size=5, stride=5), nn.GELU()]
        self.front = nn.Sequential(*layers)
        self.local = nn.Sequential(
            nn.Conv1d(d_model, d_model, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, 5, padding=4, dilation=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, 5, padding=8, dilation=4),
            nn.GELU(),
        )
        self.audio_rnn = nn.LSTM(
            d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1
        )
        self.char_emb = nn.Embedding(n_chars, d_model, padding_idx=PAD)
        self.pos_emb = nn.Embedding(64, d_model)
        self.char_rnn = nn.LSTM(
            d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1
        )
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.scale = d_model ** -0.5

    def encode_audio(self, wav: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = wav.unsqueeze(1)
        pad = (self.hop - x.size(-1) % self.hop) % self.hop
        if pad:
            x = F.pad(x, (0, pad))
        h = self.local(self.front(x)).transpose(1, 2)
        frames = h.size(1)
        frame_lens = torch.div(lengths, self.hop, rounding_mode="floor").clamp(min=1, max=frames)
        packed = nn.utils.rnn.pack_padded_sequence(
            h, frame_lens.detach().cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.audio_rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=frames)
        return h, frame_lens

    def forward(
        self,
        wav: torch.Tensor,
        char_ids: torch.Tensor,
        wav_lens: torch.Tensor,
        char_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return log-probabilities [B, N, T] over frames for each character."""
        h, frame_lens = self.encode_audio(wav, wav_lens)
        b, n = char_ids.shape
        t = h.size(1)
        pos = torch.arange(n, device=char_ids.device).unsqueeze(0).expand(b, -1).clamp(max=63)
        q = self.char_emb(char_ids) + self.pos_emb(pos)
        char_lens = char_mask.sum(1).long().clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            q, char_lens.detach().cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.char_rnn(packed)
        q, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=n)
        q = self.q_proj(q)
        k = self.k_proj(h)
        scores = torch.matmul(q, k.transpose(1, 2)) * self.scale  # [B, N, T]
        idx = torch.arange(t, device=wav.device)
        frame_ok = idx.unsqueeze(0) < frame_lens.unsqueeze(1)
        scores = scores.masked_fill(~frame_ok.unsqueeze(1), -1e4)
        scores = scores.masked_fill(char_mask.unsqueeze(-1) <= 0, -1e4)
        return F.log_softmax(scores, dim=-1)


def soft_target(n_frames: int, centers: torch.Tensor, sigma_frames: float) -> torch.Tensor:
    """Gaussian target [N, T] for one utterance."""
    t = torch.arange(n_frames, device=centers.device, dtype=torch.float32)
    dist = (t.unsqueeze(0) - centers.unsqueeze(1).float()) / sigma_frames
    y = torch.exp(-0.5 * dist ** 2)
    y = y / y.sum(-1, keepdim=True).clamp_min(1e-8)
    return y


def alignment_loss(
    logp: torch.Tensor,
    gold_frames: torch.Tensor,
    char_mask: torch.Tensor,
    frame_lens: torch.Tensor,
    sigma_frames: float,
) -> torch.Tensor:
    b, n, t = logp.shape
    losses = []
    for i in range(b):
        m = int(char_mask[i].sum().item())
        if m == 0:
            continue
        tf = int(frame_lens[i].item())
        tgt = soft_target(t, gold_frames[i, :m], sigma_frames)
        tgt[:, tf:] = 0
        tgt = tgt / tgt.sum(-1, keepdim=True).clamp_min(1e-8)
        losses.append(-(tgt * logp[i, :m]).sum(-1).mean())
    if not losses:
        return logp.sum() * 0.0
    return torch.stack(losses).mean()


@torch.no_grad()
def decode_onsets(
    logp: torch.Tensor,
    char_mask: torch.Tensor,
    wav_lens: torch.Tensor,
) -> list[np.ndarray]:
    """Monotonic expectation decode → seconds per character."""
    b, n, t = logp.shape
    out = []
    for i in range(b):
        m = int(char_mask[i].sum().item())
        tf = max(1, int(wav_lens[i].item() // HOP))
        tf = min(tf, t)
        hop_sec = float(wav_lens[i].item()) / SR / max(tf, 1)
        times = []
        prev = 0
        for j in range(m):
            row = logp[i, j, :tf].clone()
            if prev > 0:
                row[:prev] = -1e4
            p = torch.softmax(row, dim=0)
            exp = float((p * torch.arange(tf, device=p.device).float()).sum().item())
            # also keep a hard peak for stability when mass is flat
            hard = int(p.argmax().item())
            # blend: use expectation, but clamp not before prev
            use = max(exp, float(prev))
            use = min(use, float(tf - 1))
            # if expectation collapsed left of hard peak under mask, prefer hard
            if hard >= prev:
                use = 0.5 * use + 0.5 * hard
            times.append(use * hop_sec)
            prev = max(prev + 1, hard)
        out.append(np.asarray(times, dtype=np.float64))
    return out


@torch.no_grad()
def evaluate(model: WaveOnsetText, rows: list[dict], vocab: dict[str, int], device) -> dict:
    model.eval()
    ordered, within50, within100 = [], [], []
    for row in rows:
        wav = read_16k(Path(row["audio"]))
        ids = encode_chars(list(row["chars"]), vocab)
        x = torch.from_numpy(wav).unsqueeze(0).to(device)
        ci = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        mask = torch.ones(1, len(ids), device=device)
        lens = torch.tensor([len(wav)], dtype=torch.long, device=device)
        logp = model(x, ci, lens, mask)
        pred = decode_onsets(logp, mask, lens)[0]
        gold = np.asarray(row["onsets"], dtype=np.float64)
        n = min(len(pred), len(gold))
        if n == 0:
            ordered.append(1.0)
            within50.append(0.0)
            within100.append(0.0)
            continue
        err = np.abs(pred[:n] - gold[:n])
        ordered.append(float(err.mean()))
        within50.append(float((err < 0.05).mean()))
        within100.append(float((err < 0.10).mean()))
    return {
        "mae": float(np.mean(ordered)),
        "n": len(ordered),
        "within_50ms": float(np.mean(within50)),
        "within_100ms": float(np.mean(within100)),
    }


def maybe_init_frontend(model: WaveOnsetText, path: Path) -> str:
    if not path.exists():
        return "none"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    src = ck.get("model", {})
    dst = model.state_dict()
    loaded = []
    for key in ("front", "local"):
        prefix = key + "."
        chunk = {k[len(prefix) :]: v for k, v in src.items() if k.startswith(prefix)}
        if not chunk:
            continue
        try:
            getattr(model, key).load_state_dict(chunk, strict=False)
            loaded.append(key)
        except Exception:
            pass
    # front channel widths match wave_ctx; local ends at 128→128 same as here
    _ = dst
    return ",".join(loaded) if loaded else "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--align", type=Path, default=ROOT / "data/char_align/s06_v2")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--init-ctx", type=Path, default=CTX_INIT)
    ap.add_argument("--no-init", action="store_true")
    args = ap.parse_args()

    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    train_rows = load_split(args.align, "train")
    dev_rows = load_split(args.align, "dev")
    test_rows = load_split(args.align, "test")
    vocab = build_char_vocab(train_rows)
    (args.out / "char_vocab.json").write_text(
        json.dumps({"pad": PAD, "unk": UNK, "char_to_id": vocab}, ensure_ascii=False, indent=2)
    )

    train_ds = TextOnsetSet(train_rows, vocab, crop_sec=None)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate, num_workers=0)

    model = WaveOnsetText(n_chars=max(vocab.values()) + 1).to(device)
    init_msg = "skipped" if args.no_init else maybe_init_frontend(model, args.init_ctx)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sigma_frames = SIGMA_SEC * SR / HOP
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"arch=wave_text hop={HOP} vocab={len(vocab)} params={n_params/1e6:.2f}M "
        f"init_frontend={init_msg} train {len(train_rows)} dev {len(dev_rows)} device={device}",
        flush=True,
    )

    # sanity: frames match hop
    with torch.no_grad():
        for n in (800, 16000, 13 * SR):
            ids = torch.tensor([[2, 3, 4]], device=device)
            mask = torch.ones(1, 3, device=device)
            lens = torch.tensor([n], device=device)
            y = model(torch.zeros(1, n, device=device), ids, lens, mask)
            expect = (n + (HOP - n % HOP) % HOP) // HOP
            if y.size(-1) != expect:
                raise RuntimeError(f"frame mismatch n={n} got {y.size(-1)} expect {expect}")

    best = 1e9
    bad = 0
    log_path = args.out / "train_log.jsonl"
    if log_path.exists():
        log_path.unlink()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        steps = 0
        for wav, char_ids, gold_frames, _onsets, char_mask, wav_lens in train_loader:
            wav = wav.to(device)
            char_ids = char_ids.to(device)
            gold_frames = gold_frames.to(device)
            char_mask = char_mask.to(device)
            wav_lens = wav_lens.to(device)
            logp = model(wav, char_ids, wav_lens, char_mask)
            frame_lens = torch.div(wav_lens, HOP, rounding_mode="floor").clamp(min=1, max=logp.size(-1))
            loss = alignment_loss(logp, gold_frames, char_mask, frame_lens, sigma_frames)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += float(loss.item())
            steps += 1
        dev = evaluate(model, dev_rows, vocab, device)
        row = {"epoch": epoch, "train_loss": running / max(steps, 1), "dev_mae": dev["mae"], **{f"dev_{k}": v for k, v in dev.items() if k != "mae"}}
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"epoch {epoch:03d} train {row['train_loss']:.4f} dev_mae {dev['mae']:.3f}s "
            f"<50ms {dev['within_50ms']:.1%} <100ms {dev['within_100ms']:.1%}",
            flush=True,
        )
        ckpt = {
            "model": model.state_dict(),
            "arch": "wave_text",
            "hop": HOP,
            "epoch": epoch,
            "dev": dev,
            "vocab_size": max(vocab.values()) + 1,
        }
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
    summary = {
        "arch": "wave_text",
        "hop": HOP,
        "best_epoch": best_ck.get("epoch"),
        "init_frontend": init_msg,
        "vocab": len(vocab),
        "dev": evaluate(model, dev_rows, vocab, device),
        "test": evaluate(model, test_rows, vocab, device),
        "audio_only_wave_ctx_test_mae": 0.243,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        f"best epoch {summary['best_epoch']} dev {summary['dev']['mae']:.3f}s "
        f"test {summary['test']['mae']:.3f}s <50ms {summary['test']['within_50ms']:.1%} "
        f"<100ms {summary['test']['within_100ms']:.1%} -> {args.out / 'best.pt'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
