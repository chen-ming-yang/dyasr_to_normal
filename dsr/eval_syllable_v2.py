#!/usr/bin/env python3
"""Full-split gold-onset eval: classifier top-K + syllable n-gram beam (no s2mel)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from pypinyin import lazy_pinyin, Style

from semantic_frontend import SemanticFrontend, resample_to_16k
from train_syllable_cls import SyllableClassifier
from infer_lm import NgramLM, beam_search
from train_syllable_ngram import build_ngram, to_pinyin_seq

ROOT = Path("/cmy/cmy/dysa")
ALIGN = ROOT / "data/char_align/s06_v2"
CLS = ROOT / "runs/dsr/train_syllable_cls_v2/best.pt"
NGRAM_LEAK = ROOT / "runs/dsr/syllable_ngram_v2/ngram.json"
OUT = ROOT / "runs/dsr/eval_syllable_v2"
LM_WEIGHTS = [0.0, 0.1, 0.3, 0.5]


def read_mono(path: Path):
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    return resample_to_16k(y, sr), sr


def frame_span(start, end, dur, n):
    a = int(round(start / dur * n))
    b = int(round(end / dur * n))
    return max(0, min(a, n)), max(0, min(b, n))


def ngram_from_seqs(seqs, order=4):
    padded = [("<s>",) + s + ("</s>",) for s in seqs]
    model = build_ngram(padded, order=order)
    out = {}
    for ctx, cnt in model.items():
        key = "\x01".join(ctx) if ctx else "<BOS>"
        out[key] = dict(cnt)
    tmp = OUT / "ngram_train_only.json"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w") as f:
        json.dump(out, f, ensure_ascii=False)
    return NgramLM(tmp)


def acc_table(hit, tot):
    return hit / max(tot, 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    fe = SemanticFrontend("cuda")

    ckpt = torch.load(str(CLS), map_location="cpu", weights_only=False)
    id_to_pinyin = {int(k): v for k, v in ckpt["id_to_pinyin"].items()}
    pinyin_to_id = {v: k for k, v in id_to_pinyin.items()}
    n_class = ckpt["n_class"]
    cls = SyllableClassifier(d_in=1024, d_h=512, n_class=n_class).to(device)
    cls.load_state_dict(ckpt["model"])
    cls.eval()
    print(f"classes {n_class} best_dev_acc {ckpt.get('best_dev_acc')}", flush=True)

    train_seqs = []
    for line in open(ALIGN / "train.jsonl"):
        train_seqs.append(to_pinyin_seq(json.loads(line)["text"]))
    lm_train = ngram_from_seqs(train_seqs)
    lm_leak = NgramLM(NGRAM_LEAK)
    lms = {"train_only": lm_train, "all_text": lm_leak}

    report = {
        "cls": str(CLS),
        "align": str(ALIGN),
        "n_class": n_class,
        "best_dev_acc_trainlog": ckpt.get("best_dev_acc"),
        "lm_weights": LM_WEIGHTS,
        "splits": {},
    }

    for split in ["train", "dev", "test"]:
        topk_hit = {k: 0 for k in [1, 3, 5, 10, 20, 50]}
        n_tok = 0
        n_utt = 0
        n_short = 0
        n_oov = 0
        samples = []
        for line in open(ALIGN / f"{split}.jsonl"):
            r = json.loads(line)
            dys, _ = read_mono(Path(r["audio"]))
            dys_dur = len(dys) / 16000.0
            feat = fe.features(dys)
            Td = feat.shape[0]
            onsets = r["onsets"]
            ends = onsets[1:] + [dys_dur]
            truth_py = lazy_pinyin(r["chars"], style=Style.TONE3)
            cands = []
            ranks = []
            ok = True
            for i in range(len(onsets)):
                a, b = frame_span(onsets[i], ends[i], dys_dur, Td)
                if b - a < 2:
                    n_short += 1
                    ok = False
                    continue
                seg = feat[a:b].unsqueeze(0)
                mask = torch.ones(1, seg.shape[1], dtype=torch.bool, device=device)
                with torch.no_grad():
                    logits = cls(seg.to(device), mask)
                probs = torch.softmax(logits, dim=-1)[0]
                order = torch.argsort(probs, descending=True).cpu().numpy()
                gold = truth_py[i] if i < len(truth_py) else None
                tid = pinyin_to_id.get(gold)
                if tid is None:
                    n_oov += 1
                    ok = False
                else:
                    rank = int(np.where(order == tid)[0][0]) + 1
                    ranks.append(rank)
                    n_tok += 1
                    for k in topk_hit:
                        if rank <= k:
                            topk_hit[k] += 1
                top = torch.topk(probs, k=min(10, n_class))
                cands.append(
                    [
                        (id_to_pinyin[int(pid)], float(np.log(max(float(p), 1e-12))))
                        for pid, p in zip(top.indices.cpu().numpy(), top.values.cpu().numpy())
                    ]
                )
            n_utt += 1
            if ok and len(cands) == len(truth_py) and cands:
                samples.append((tuple(truth_py), cands))
            if n_utt % 100 == 0:
                print(f"  {split} {n_utt}", flush=True)

        split_rep = {
            "n_utt": n_utt,
            "n_tok": n_tok,
            "n_utt_beam": len(samples),
            "n_short": n_short,
            "n_oov": n_oov,
            "topk": {f"top{k}": acc_table(topk_hit[k], n_tok) for k in topk_hit},
            "beam": {},
        }
        print(
            f"{split}: utt={n_utt} tok={n_tok} beam_utt={len(samples)} "
            + " ".join(f"top{k}={split_rep['topk'][f'top{k}']:.3f}" for k in [1, 3, 5, 10, 20, 50]),
            flush=True,
        )

        for lm_name, lm in lms.items():
            split_rep["beam"][lm_name] = {}
            for lw in LM_WEIGHTS:
                hit = tot = sent_ok = 0
                for truth, cands in samples:
                    seq = beam_search(cands, lm, beam_width=8, top_k=10, lm_weight=lw)
                    seq = tuple(seq)
                    if seq == truth:
                        sent_ok += 1
                    for a, b in zip(truth, seq):
                        tot += 1
                        if a == b:
                            hit += 1
                row = {
                    "syl_acc": acc_table(hit, tot),
                    "sent_acc": acc_table(sent_ok, len(samples)),
                    "n_tok": tot,
                    "n_utt": len(samples),
                }
                split_rep["beam"][lm_name][f"lm_{lw}"] = row
                print(
                    f"  {lm_name} lw={lw:.1f}  syl={row['syl_acc']:.3f}  sent={row['sent_acc']:.3f}",
                    flush=True,
                )
        report["splits"][split] = split_rep

    with open(OUT / "summary.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("saved ->", OUT / "summary.json")


if __name__ == "__main__":
    main()
