#!/usr/bin/env python3
"""Build s06_v2 splits, clone missing normal audio, and append listen folders."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path("/cmy/cmy/dysa")
sys.path.insert(0, str(ROOT / "dsr"))
sys.path.insert(0, str(ROOT / "scripts"))

from infer_from_text import ALIGNER_DIR, REF_WAV, TTS_DIR, han_chars, synthesize_normal

V2_AUDIO = ROOT / "同事新标注_06_合并_v2" / "Audio" / "06"
V2_ANN = ROOT / "同事新标注_06_合并_v2" / "Annotation" / "06"
OLD_ALIGN = ROOT / "data" / "char_align" / "s06_part1"
NEW_ALIGN = ROOT / "data" / "char_align" / "s06_v2"
NORMAL_DIR = ROOT / "s06-normal-target" / "wav"
NORMAL_MANIFEST = ROOT / "s06-normal-target" / "manifest.jsonl"
LISTEN = ROOT / "listen_samples_all"


def is_valid_ann(rec: dict, wav: Path) -> bool:
    anns = rec.get("annotations") or []
    times = [a.get("time") for a in anns]
    chars = [a.get("char") for a in anns]
    if not rec.get("text") or not anns:
        return False
    if any(t is None for t in times) or any(not c for c in chars):
        return False
    nums = [t for t in times if isinstance(t, (int, float))]
    if len(nums) >= 2 and any(nums[i] >= nums[i + 1] for i in range(len(nums) - 1)):
        return False
    if nums and nums[0] < 0:
        return False
    if not wav.exists():
        return False
    dur = sf.info(str(wav)).duration
    if nums and nums[-1] >= dur:
        return False
    return True


def load_old() -> dict[str, dict]:
    old = {}
    for split in ("train", "dev", "test"):
        for line in open(OLD_ALIGN / f"{split}.jsonl"):
            row = json.loads(line)
            old[row["id"]] = row
    return old


def write_splits() -> list[dict]:
    old = load_old()
    NEW_ALIGN.mkdir(parents=True, exist_ok=True)
    by_split = {"train": [], "dev": [], "test": []}
    for row in old.values():
        uid = row["id"]
        v2_wav = V2_AUDIO / f"{uid}.wav"
        rec = json.loads((V2_ANN / f"{uid}.json").read_text())
        if is_valid_ann(rec, v2_wav):
            anns = rec["annotations"]
            out = {
                "id": uid,
                "text": rec["text"],
                "split": row["split"],
                "audio": str(v2_wav),
                "sr": 16000,
                "onsets": [float(a["time"]) for a in anns],
                "chars": [a["char"] for a in anns],
                "n_char": len(anns),
                "normal_audio": str(NORMAL_DIR / f"{uid}.wav"),
            }
        else:
            out = dict(row)
            out["normal_audio"] = str(NORMAL_DIR / f"{uid}.wav")
        by_split[out["split"]].append(out)

    new_rows = []
    for p in sorted(V2_ANN.glob("*.json")):
        uid = p.stem
        if uid in old:
            continue
        rec = json.loads(p.read_text())
        wav = V2_AUDIO / f"{uid}.wav"
        if not is_valid_ann(rec, wav):
            print("drop new", uid, flush=True)
            continue
        anns = rec["annotations"]
        row = {
            "id": uid,
            "text": rec["text"],
            "split": "train",
            "audio": str(wav),
            "sr": 16000,
            "onsets": [float(a["time"]) for a in anns],
            "chars": [a["char"] for a in anns],
            "n_char": len(anns),
            "normal_audio": str(NORMAL_DIR / f"{uid}.wav"),
        }
        by_split["train"].append(row)
        new_rows.append(row)

    for split, rows in by_split.items():
        rows.sort(key=lambda r: r["id"])
        with open(NEW_ALIGN / f"{split}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{split} {len(rows)}", flush=True)
    print(f"new train rows {len(new_rows)}", flush=True)
    return new_rows


def next_listen_index() -> int:
    nums = []
    for p in LISTEN.iterdir():
        if not p.is_dir():
            continue
        head = p.name.split("_", 1)[0]
        if head.isdigit():
            nums.append(int(head))
    return (max(nums) + 1) if nums else 1


def write_listen_folder(idx: int, row: dict, chars: list[dict]) -> None:
    folder = LISTEN / f"{idx}_{row['id']}"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(row["audio"], folder / "dys.wav")
    shutil.copy2(row["normal_audio"], folder / "normal.wav")
    dys_dur = sf.info(str(folder / "dys.wav")).duration
    normal_dur = sf.info(str(folder / "normal.wav")).duration
    (folder / "meta.json").write_text(json.dumps({
        "id": row["id"],
        "text": row["text"],
        "split": row["split"],
        "dys_dur": round(dys_dur, 3),
        "normal_dur": round(normal_dur, 3),
        "ratio_dys_over_normal": round(dys_dur / max(normal_dur, 1e-6), 3),
    }, ensure_ascii=False, indent=2))
    (folder / "normal_chars.json").write_text(json.dumps({
        "id": row["id"],
        "text": row["text"],
        "normal_wav": str(folder / "normal.wav"),
        "normal_dur": round(normal_dur, 3),
        "dys_dur": round(dys_dur, 3),
        "aligner": "qwen3-forced-aligner-0.6b",
        "chars": chars,
    }, ensure_ascii=False, indent=2))


def clone_and_align(new_rows: list[dict]) -> None:
    missing = [r for r in new_rows if not Path(r["normal_audio"]).exists()]
    print(f"clone {len(missing)} / {len(new_rows)}", flush=True)
    if missing:
        from qwen_tts import Qwen3TTSModel

        tts = Qwen3TTSModel.from_pretrained(str(TTS_DIR), device_map="cuda:0", dtype=torch.bfloat16)
        NORMAL_DIR.mkdir(parents=True, exist_ok=True)
        with open(NORMAL_MANIFEST, "a") as mf:
            for i, row in enumerate(missing, 1):
                wav, sr = synthesize_normal(tts, row["text"], REF_WAV)
                path = Path(row["normal_audio"])
                sf.write(path, wav, sr)
                mf.write(json.dumps({
                    "id": row["id"],
                    "text": row["text"],
                    "split": "train",
                    "sr": sr,
                    "n_char": row["n_char"],
                    "audio": f"wav/{row['id']}.wav",
                    "audio_sec": round(len(wav) / sr, 3),
                    "mode": "xvec",
                }, ensure_ascii=False) + "\n")
                if i % 20 == 0 or i == len(missing):
                    print(f"tts {i}/{len(missing)} {row['id']}", flush=True)
        del tts
        torch.cuda.empty_cache()

    from qwen_asr import Qwen3ForcedAligner
    from build_listen_samples import align_batch, reconcile_chars

    aligner = Qwen3ForcedAligner.from_pretrained(
        str(ALIGNER_DIR), dtype=torch.bfloat16, device_map="cuda:0",
    )
    idx = next_listen_index()
    existing = {p.name.split("_", 1)[-1] for p in LISTEN.iterdir() if p.is_dir()}
    for i, row in enumerate(new_rows, 1):
        if row["id"] in existing:
            print("listen exists", row["id"], flush=True)
            continue
        text = han_chars(row["text"])
        parsed = align_batch(aligner, [row["normal_audio"]], [text])[0]
        chars = reconcile_chars(text, parsed)
        if len(chars) != len(row["onsets"]):
            print("align mismatch", row["id"], len(chars), len(row["onsets"]), flush=True)
        write_listen_folder(idx, row, chars)
        idx += 1
        if i % 20 == 0 or i == len(new_rows):
            print(f"listen {i}/{len(new_rows)} {row['id']}", flush=True)
    del aligner
    torch.cuda.empty_cache()


def main():
    np.random.seed(7)
    new_rows = write_splits()
    clone_and_align(new_rows)
    print("ingest done", flush=True)


if __name__ == "__main__":
    main()
