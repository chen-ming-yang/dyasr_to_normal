#!/usr/bin/env python3
"""One isolated normal syllable per pinyin, same S06 voice as the sentence clones.

Qwen3-TTS 12Hz 0.6B, x_vector_only, reference is the S06 prompt used for
s06-normal-target. Each item is a single character whose isolated reading is
that pinyin, then leading and trailing silence is trimmed. Concat uses these
files and does not cut words out of a sentence.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from pypinyin import Style, lazy_pinyin

ROOT = Path("/cmy/cmy/dysa")
LIB = ROOT / "runs/dsr/syllable_lib_v2/meta.jsonl"
TTS_DIR = ROOT / "Qwen3-TTS-12Hz-0.6B-Base"
REF_WAV = Path("/cmy/cmy/dysa/同事新标注_06_part1_合并/Audio/06/S006T004E000N00019.wav")
OUT = ROOT / "runs/dsr/pron_wav_iso"
BATCH = 16
MAX_NEW_TOKENS = 48


def choose_chars() -> list[tuple[str, str]]:
    rows = [json.loads(line) for line in open(LIB)]
    char_py = {}
    by_py = {}
    for row in rows:
        cnt = Counter(s["char"] for s in row["samples"])
        by_py[row["pinyin"]] = cnt
        for ch in cnt:
            char_py.setdefault(ch, lazy_pinyin(ch, style=Style.TONE3)[0])
    inv: dict[str, list[str]] = {}
    for ch, py in char_py.items():
        inv.setdefault(py, []).append(ch)
    chosen = []
    for row in rows:
        py = row["pinyin"]
        hit = next((ch for ch, _ in by_py[py].most_common() if char_py[ch] == py), None)
        if hit is None:
            hit = inv[py][0]
        chosen.append((py, hit))
    return chosen


def trim_silence(wav: np.ndarray, sr: int, rel: float = 0.06, pad_ms: int = 40) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(1)
    frame = max(1, int(sr * 0.02))
    nf = max(1, len(wav) // frame)
    rms = np.array([
        np.sqrt(np.mean(wav[i * frame:(i + 1) * frame] ** 2)) for i in range(nf)
    ])
    peak = float(rms.max()) + 1e-8
    voiced = np.where(rms > rel * peak)[0]
    if len(voiced) == 0:
        return wav
    pad = int(sr * pad_ms / 1000)
    a = max(0, int(voiced[0]) * frame - pad)
    b = min(len(wav), int(voiced[-1] + 1) * frame + pad)
    return wav[a:b]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = choose_chars()
    done = {}
    man_path = OUT / "manifest.jsonl"
    if man_path.exists():
        for line in open(man_path):
            r = json.loads(line)
            done[r["pinyin"]] = r
    todo = [(py, ch) for py, ch in pairs if py not in done]
    print(f"syllables {len(pairs)} todo {len(todo)}", flush=True)

    if todo:
        from qwen_tts import Qwen3TTSModel

        tts = Qwen3TTSModel.from_pretrained(str(TTS_DIR), device_map="cuda:0", dtype=torch.bfloat16)
        prompt = tts.create_voice_clone_prompt(ref_audio=str(REF_WAV), x_vector_only_mode=True)
        with open(man_path, "a") as man:
            for i in range(0, len(todo), BATCH):
                batch = todo[i:i + BATCH]
                texts = [ch for _, ch in batch]
                wavs, sr = tts.generate_voice_clone(
                    text=texts,
                    language=["Chinese"] * len(texts),
                    voice_clone_prompt=prompt,
                    max_new_tokens=MAX_NEW_TOKENS,
                )
                for (py, ch), wav in zip(batch, wavs):
                    y = trim_silence(np.asarray(wav, dtype=np.float32), int(sr))
                    rel = f"{py}.wav"
                    sf.write(OUT / rel, y, int(sr))
                    rec = {
                        "pinyin": py,
                        "char": ch,
                        "wav": rel,
                        "sr": int(sr),
                        "dur": round(len(y) / int(sr), 3),
                    }
                    man.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    man.flush()
                    done[py] = rec
                print(f"tts {min(i+BATCH, len(todo))}/{len(todo)}", flush=True)
        del tts
        torch.cuda.empty_cache()

    index = {"sr": 24000, "fade_ms": 8, "pinyin": {}}
    for py, _ in pairs:
        rec = done[py]
        index["sr"] = rec["sr"]
        index["pinyin"][py] = [rec["wav"]]
    (OUT / "index.json").write_text(json.dumps(index, ensure_ascii=False))
    durs = [done[py]["dur"] for py, _ in pairs]
    print(
        f"bank {len(index['pinyin'])} dur median {float(np.median(durs)):.3f} "
        f"min {min(durs):.3f} max {max(durs):.3f} -> {OUT}",
        flush=True,
    )


if __name__ == "__main__":
    main()
