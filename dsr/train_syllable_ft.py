#!/usr/bin/env python3
"""Fine-tune a classifier-only copy of Wav2Vec2-BERT.

The syllable head reads hidden_states[17], i.e. the output of encoder block 16
(0-indexed). Unfreezing the top of the 24-block stack would not move that
feature, so only blocks 15 and 16 are trained. The synthesis frontend is not
loaded and its weights on disk stay untouched.

Head is initialized from train_syllable_cls_v2/best.pt.
Encoder lr 1e-5, head lr 1e-4. Early stop on dev top-1 with the same gold-onset
slice as eval_syllable_v2 (no trailing-silence trim).
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from pypinyin import Style, lazy_pinyin
from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertModel

from train_syllable_cls import SyllableClassifier, frame_span, trim_trailing_silence

ROOT = Path("/cmy/cmy/dysa")
ALIGN = ROOT / "data/char_align/s06_v2"
W2V_DIR = ROOT / "w2v-bert-2.0"
STATS_PATH = ROOT / "indextts2/wav2vec2bert_stats.pt"
CLS_INIT = ROOT / "runs/dsr/train_syllable_cls_v2/best.pt"
OUT = ROOT / "runs/dsr/train_syllable_ft_l17"
N_FROZEN = 15  # blocks 0..14 frozen; 15 and 16 trainable
HEAD_LR = 1e-4
ENC_LR = 1e-5
PATIENCE = 4
MAX_EPOCH = 12


def read_mono(path: Path):
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if sr != 16000:
        import torchaudio

        y = torchaudio.functional.resample(torch.from_numpy(y).unsqueeze(0), sr, 16000).squeeze(0).numpy()
    return y


def load_rows(split: str):
    return [json.loads(line) for line in open(ALIGN / f"{split}.jsonl")]


def char_spans(row, n_frames: int, trim: bool):
    """Yield (a, b, pinyin) for each char. trim=True matches training; False matches eval."""
    dur = None
    onsets = row["onsets"]
    # duration filled by caller via row["_dur"] and row["_wav"] when trim is needed
    dur = row["_dur"]
    ends = onsets[1:] + [dur]
    pys = lazy_pinyin(row["chars"], style=Style.TONE3)
    wav = row.get("_wav")
    for i, pinyin in enumerate(pys):
        a, b = frame_span(onsets[i], ends[i], dur, n_frames)
        if b - a < 2:
            continue
        if trim:
            if b - a < 3:
                continue
            a_s = int(onsets[i] * 16000)
            b_s = int(ends[i] * 16000)
            trim_s = trim_trailing_silence(wav[a_s:b_s], 16000)
            new_end = min(ends[i], onsets[i] + trim_s / 16000.0)
            a2, b2 = frame_span(onsets[i], new_end, dur, n_frames)
            if b2 - a2 < 2:
                b2 = min(a2 + 2, b)
            a, b = a2, b2
        yield a, b, pinyin


def encode_layer17(model, feats, attn_in, train_top: bool):
    """Return hidden_states[17] as [1, T, 1024].

    Blocks 0..14 run under no_grad. Blocks 15 and 16 carry grad when train_top.
    """
    enc = model.encoder
    for layer in enc.layers[N_FROZEN : N_FROZEN + 2]:
        layer.train(train_top)

    with torch.no_grad():
        hidden, _ = model.feature_projection(feats)
        hidden = model._mask_hidden_states(hidden, attention_mask=attn_in)
        conv_mask = attn_in
        attn = attn_in
        if attn is not None:
            hidden = hidden.masked_fill(~attn.bool().unsqueeze(-1), 0.0)
            attn = 1.0 - attn[:, None, None, :].to(dtype=hidden.dtype)
            attn = attn * torch.finfo(hidden.dtype).min
            attn = attn.expand(attn.shape[0], 1, attn.shape[-1], attn.shape[-1])
        hidden = enc.dropout(hidden)
        for layer in enc.layers[:N_FROZEN]:
            hidden = layer(
                hidden,
                attention_mask=attn,
                relative_position_embeddings=None,
                output_attentions=False,
                conv_attention_mask=conv_mask,
            )[0]
        hidden = hidden.detach()

    ctx = torch.enable_grad() if train_top else torch.no_grad()
    with ctx:
        for layer in enc.layers[N_FROZEN : N_FROZEN + 2]:
            hidden = layer(
                hidden,
                attention_mask=attn,
                relative_position_embeddings=None,
                output_attentions=False,
                conv_attention_mask=conv_mask,
            )[0]
    return hidden


def prepare(processor, wav, device):
    inputs = processor(wav, sampling_rate=16000, return_tensors="pt")
    feats = inputs.input_features.to(device)
    attn = inputs.attention_mask.to(device) if inputs.get("attention_mask") is not None else None
    return feats, attn


@torch.no_grad()
def sanity_match(model, processor, wav, device):
    feats, attn = prepare(processor, wav, device)
    partial = encode_layer17(model, feats, attn, train_top=False)
    out = model(input_features=feats, attention_mask=attn, output_hidden_states=True)
    ref = out.hidden_states[17]
    err = (partial - ref).abs().max().item()
    return err


def forward_utt(model, head, processor, mean, std, row, pinyin_to_id, device, train_top: bool, trim: bool):
    wav = row["_wav"]
    feats, attn = prepare(processor, wav, device)
    hidden = encode_layer17(model, feats, attn, train_top=train_top)
    feat = (hidden - mean) / std  # [1, T, 1024]
    n = feat.shape[1]
    logits_list = []
    labels = []
    for a, b, pinyin in char_spans(row, n, trim=trim):
        tid = pinyin_to_id.get(pinyin)
        if tid is None:
            continue
        seg = feat[:, a:b, :]
        mask = torch.ones(1, seg.shape[1], dtype=torch.bool, device=device)
        logits_list.append(head(seg, mask))
        labels.append(tid)
    if not logits_list:
        return None, 0, 0
    logits = torch.cat(logits_list, dim=0)
    y = torch.tensor(labels, dtype=torch.long, device=device)
    loss = F.cross_entropy(logits, y)
    hit = int((logits.argmax(-1) == y).sum().item())
    return loss, hit, len(labels)


@torch.no_grad()
def eval_split(model, head, processor, mean, std, rows, pinyin_to_id, id_to_pinyin, device):
    head.eval()
    model.eval()
    top = {1: 0, 10: 0}
    n = 0
    for row in rows:
        wav = read_mono(Path(row["audio"]))
        item = dict(row)
        item["_wav"] = wav
        item["_dur"] = len(wav) / 16000.0
        feats, attn = prepare(processor, wav, device)
        hidden = encode_layer17(model, feats, attn, train_top=False)
        feat = (hidden - mean) / std
        n_frames = feat.shape[1]
        pys = lazy_pinyin(row["chars"], style=Style.TONE3)
        onsets = row["onsets"]
        ends = onsets[1:] + [item["_dur"]]
        for i, pinyin in enumerate(pys):
            tid = pinyin_to_id.get(pinyin)
            a, b = frame_span(onsets[i], ends[i], item["_dur"], n_frames)
            if tid is None or b - a < 2:
                continue
            seg = feat[:, a:b, :]
            mask = torch.ones(1, seg.shape[1], dtype=torch.bool, device=device)
            prob = torch.softmax(head(seg, mask), dim=-1)[0]
            order = torch.argsort(prob, descending=True)
            rank = int((order == tid).nonzero()[0]) + 1
            n += 1
            if rank <= 1:
                top[1] += 1
            if rank <= 10:
                top[10] += 1
    return {"n": n, "top1": top[1] / max(n, 1), "top10": top[10] / max(n, 1)}


def attach_audio(rows):
    out = []
    for row in rows:
        wav = read_mono(Path(row["audio"]))
        item = dict(row)
        item["_wav"] = wav
        item["_dur"] = len(wav) / 16000.0
        out.append(item)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    random.seed(0)
    torch.manual_seed(0)

    ckpt = torch.load(str(CLS_INIT), map_location="cpu", weights_only=False)
    id_to_pinyin = {int(k): v for k, v in ckpt["id_to_pinyin"].items()}
    pinyin_to_id = {v: k for k, v in id_to_pinyin.items()}
    n_class = ckpt["n_class"]

    processor = SeamlessM4TFeatureExtractor.from_pretrained(str(W2V_DIR))
    model = Wav2Vec2BertModel.from_pretrained(str(W2V_DIR)).to(device)
    model.config.layerdrop = 0.0
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    enc_params = []
    for layer in model.encoder.layers[N_FROZEN : N_FROZEN + 2]:
        for p in layer.parameters():
            p.requires_grad = True
            enc_params.append(p)

    stats = torch.load(STATS_PATH, map_location="cpu", weights_only=False)
    mean = stats["mean"].to(device).view(1, 1, -1)
    std = torch.sqrt(stats["var"]).to(device).view(1, 1, -1)

    head = SyllableClassifier(d_in=1024, d_h=512, n_class=n_class).to(device)
    head.load_state_dict(ckpt["model"])

    train_rows = attach_audio(load_rows("train"))
    dev_rows = load_rows("dev")
    test_rows = load_rows("test")

    err = sanity_match(model, processor, train_rows[0]["_wav"], device)
    print(f"layer17 max abs diff vs full forward {err:.3e}", flush=True)
    if err > 1e-4:
        raise SystemExit("partial encoder does not match hidden_states[17]")

    init_dev = eval_split(model, head, processor, mean, std, dev_rows, pinyin_to_id, id_to_pinyin, device)
    print(f"init dev top1={init_dev['top1']:.3f} top10={init_dev['top10']:.3f} n={init_dev['n']}", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": ENC_LR},
            {"params": head.parameters(), "lr": HEAD_LR},
        ],
        weight_decay=1e-4,
    )
    n_enc = sum(p.numel() for p in enc_params)
    print(f"trainable encoder params {n_enc/1e6:.1f}M  head lr {HEAD_LR}  enc lr {ENC_LR}", flush=True)

    history = []
    best = init_dev["top1"]
    best_state = {
        "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        "layers": {
            str(i): {k: v.detach().cpu().clone() for k, v in layer.state_dict().items()}
            for i, layer in enumerate(model.encoder.layers[N_FROZEN : N_FROZEN + 2], start=N_FROZEN)
        },
    }
    bad = 0
    for ep in range(1, MAX_EPOCH + 1):
        t0 = time.time()
        head.train()
        order = list(range(len(train_rows)))
        random.shuffle(order)
        tr_hit = tr_n = 0
        tr_loss = 0.0
        opt.zero_grad(set_to_none=True)
        for j in order:
            row = train_rows[j]
            loss, hit, n = forward_utt(
                model, head, processor, mean, std, row, pinyin_to_id, device, train_top=True, trim=True
            )
            if loss is None:
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc_params, 1.0)
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            tr_hit += hit
            tr_n += n
            tr_loss += float(loss.detach()) * n
        dev = eval_split(model, head, processor, mean, std, dev_rows, pinyin_to_id, id_to_pinyin, device)
        row = {
            "epoch": ep,
            "train_acc": tr_hit / max(tr_n, 1),
            "train_loss": tr_loss / max(tr_n, 1),
            "dev_top1": dev["top1"],
            "dev_top10": dev["top10"],
            "sec": round(time.time() - t0, 1),
        }
        history.append(row)
        print(
            f"epoch {ep:02d}  train_acc={row['train_acc']:.3f}  dev_top1={row['dev_top1']:.3f}  "
            f"dev_top10={row['dev_top10']:.3f}  ({row['sec']}s)",
            flush=True,
        )
        if dev["top1"] > best + 1e-4:
            best = dev["top1"]
            bad = 0
            best_state = {
                "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                "layers": {
                    str(i): {k: v.detach().cpu().clone() for k, v in layer.state_dict().items()}
                    for i, layer in enumerate(model.encoder.layers[N_FROZEN : N_FROZEN + 2], start=N_FROZEN)
                },
            }
            print(f"  ^ best dev top1 {best:.3f}", flush=True)
        else:
            bad += 1
            if bad >= PATIENCE:
                print("early stop", flush=True)
                break

    head.load_state_dict(best_state["head"])
    for key, state in best_state["layers"].items():
        model.encoder.layers[int(key)].load_state_dict(state)
    dev = eval_split(model, head, processor, mean, std, dev_rows, pinyin_to_id, id_to_pinyin, device)
    test = eval_split(model, head, processor, mean, std, test_rows, pinyin_to_id, id_to_pinyin, device)
    torch.save(
        {
            "head": best_state["head"],
            "encoder_layers": best_state["layers"],
            "n_class": n_class,
            "id_to_pinyin": id_to_pinyin,
            "frozen_blocks": N_FROZEN,
            "head_lr": HEAD_LR,
            "enc_lr": ENC_LR,
            "history": history,
            "init_dev": init_dev,
            "dev": dev,
            "test": test,
        },
        OUT / "best.pt",
    )
    summary = {
        "init_dev": init_dev,
        "dev": dev,
        "test": test,
        "frozen_baseline": {"dev_top1": 0.2594594594594595, "test_top1": 0.3009575923392613},
        "history": history,
    }
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"best dev top1={dev['top1']:.3f} top10={dev['top10']:.3f}", flush=True)
    print(f"test top1={test['top1']:.3f} top10={test['top10']:.3f}", flush=True)
    print("saved ->", OUT)


if __name__ == "__main__":
    main()
