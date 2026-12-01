#!/usr/bin/env python3
"""Encode a dysarthric utterance, then concatenate pre-cut normal wavs."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import soundfile as sf

from encode_syllable import SyllableEncoder, gold_pinyin, read_mono
from pron_wav import BANK, PronBank, build_bank

ROOT = Path("/cmy/cmy/dysa")
CLS = ROOT / "runs/dsr/train_syllable_cls_v2/best.pt"
NGRAM = ROOT / "runs/dsr/eval_syllable_v2/ngram_train_only.json"
ALIGN = ROOT / "data/char_align/s06_v2"
OUT = ROOT / "runs/dsr/listen_concat_v2_test6"
IDS = [
    "S006T004E000N00094",
    "S006T004E000N00105",
    "S006T005E000N00082",
    "S006T007E000N00093",
    "S006T009E000N00040",
    "S006T012E000N00034",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=IDS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--which", type=int, default=0, help="which sample inside the pinyin class")
    ap.add_argument("--bank", type=Path, default=BANK)
    args = ap.parse_args()

    if not (args.bank / "index.json").exists():
        build_bank()
    bank = PronBank(args.bank)
    enc = SyllableEncoder(CLS, NGRAM)
    rows = {}
    for line in open(ALIGN / "test.jsonl"):
        r = json.loads(line)
        if r["id"] in set(args.ids):
            rows[r["id"]] = r

    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for i, uid in enumerate(args.ids, 1):
        r = rows[uid]
        wav = read_mono(Path(r["audio"]))
        pred, top1 = enc.encode(wav, r["onsets"])
        gold = gold_pinyin(r["chars"])
        audio, missing = bank.concat(pred, which=args.which)
        folder = args.out / f"test_{i:02d}_{uid}"
        folder.mkdir(parents=True, exist_ok=True)
        sf.write(folder / "dys.wav", wav, 16000)
        sf.write(folder / "concat.wav", audio, bank.sr)
        if r.get("normal_audio") and Path(r["normal_audio"]).exists():
            shutil.copy2(r["normal_audio"], folder / "normal.wav")
        hit = sum(a == b for a, b in zip(gold, pred))
        rec = {
            "id": uid,
            "text": r["text"],
            "gold": gold,
            "pred": pred,
            "top1": top1,
            "hit": f"{hit}/{len(gold)}",
            "missing": missing,
        }
        (folder / "pred.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2))
        summary.append(rec)
        print(f"{uid} {r['text']} {hit}/{len(gold)} missing={missing}", flush=True)
        print(f"  pred={pred}", flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print("done ->", args.out)


if __name__ == "__main__":
    main()
