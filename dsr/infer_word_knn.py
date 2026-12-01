#!/usr/bin/env python3
"""Word-span retrieval: cut with jieba, pool dys features, kNN to train word templates.

Oracle word boundaries from gold text (same role as gold char onsets). Retrieval
does not see the word identity.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import jieba
import numpy as np
import soundfile as sf
import torch
import torchaudio
from omegaconf import OmegaConf

ROOT = Path("/cmy/cmy/dysa")
sys.path.insert(0, str(ROOT / "index-tts-full"))
sys.path.insert(0, str(ROOT / "dsr"))
sys.path.insert(0, str(ROOT / "dsr" / "stubs"))

from semantic_frontend import SemanticFrontend, resample_to_16k
from indextts.s2mel.modules.audio import mel_spectrogram
from indextts.s2mel.modules.bigvgan import bigvgan
from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus
from indextts.s2mel.modules.commons import MyModel, load_checkpoint2

ALIGN = ROOT / "data/char_align/s06_v2"
LISTEN = ROOT / "listen_samples_all"
OUT = ROOT / "runs/dsr/listen_word_knn"
MEL_SR = 22050
LIB_PATH = ROOT / "runs/dsr/word_lib_v2"

TEST_IDS = [
    "S006T004E000N00011",  # 生活中
    "S006T004E000N00033",  # 文明的重要标志
    "S006T004E000N00048",  # 中心小学的一员
    "S006T004E000N00079",  # 从身边的
    "S006T048E000N00035",  # 嗯今天我站在这里
    "S006T014E000N00004",  # 今天我讲话的内容是
]


def load_all_rows() -> list[dict]:
    rows = []
    for split in ("train", "dev", "test"):
        for line in open(ALIGN / f"{split}.jsonl"):
            r = json.loads(line)
            r["_split"] = split
            rows.append(r)
    return rows


def han_words(text: str) -> list[str]:
    out = []
    for w in jieba.lcut(text):
        w = "".join(c for c in w if "\u4e00" <= c <= "\u9fff")
        if w:
            out.append(w)
    return out


def word_spans(chars: list[str], text: str) -> list[tuple[int, int, str]]:
    words = han_words(text)
    joined = "".join(chars)
    if "".join(words) != joined:
        return [(i, i + 1, chars[i]) for i in range(len(chars))]
    spans = []
    i = 0
    for w in words:
        spans.append((i, i + len(w), w))
        i += len(w)
    return spans


def listen_dir(uid: str) -> Path | None:
    hits = list(LISTEN.glob(f"*_{uid}"))
    return hits[0] if hits else None


def frame_span(start, end, dur, n):
    a = int(round(start / dur * n))
    b = int(round(end / dur * n))
    return max(0, min(a, n)), max(0, min(max(b, a + 1), n))


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def build_lib(fe) -> dict:
    if (LIB_PATH / "meta.jsonl").exists() and (LIB_PATH / "keys.npy").exists():
        keys = np.load(LIB_PATH / "keys.npy")
        meta = [json.loads(l) for l in open(LIB_PATH / "meta.jsonl")]
        print(f"loaded word lib {len(meta)}", flush=True)
        return {"keys": keys, "meta": meta}

    rows = [r for r in load_all_rows() if r["_split"] == "train"]
    keys = []
    meta = []
    for i, r in enumerate(rows, 1):
        folder = listen_dir(r["id"])
        if folder is None or not (folder / "normal_chars.json").exists():
            continue
        nchars = json.loads((folder / "normal_chars.json").read_text())["chars"]
        if len(nchars) != len(r["chars"]):
            continue
        dys, sr = sf.read(str(folder / "dys.wav"), dtype="float32")
        if dys.ndim > 1:
            dys = dys.mean(1)
        dys16 = resample_to_16k(dys, sr)
        feat = fe.features(dys16).numpy()
        Td = feat.shape[0]
        dys_dur = len(dys16) / 16000.0
        nor, nsr = sf.read(str(folder / "normal.wav"), dtype="float32")
        if nor.ndim > 1:
            nor = nor.mean(1)
        nor16 = resample_to_16k(nor, nsr)
        codes = fe.codes(nor16)
        nor_dur = len(nor16) / 16000.0
        onsets = r["onsets"]
        ends = onsets[1:] + [dys_dur]
        for a, b, w in word_spans(r["chars"], r["text"]):
            d0, d1 = frame_span(onsets[a], ends[b - 1], dys_dur, Td)
            if d1 - d0 < 2:
                continue
            n0, n1 = frame_span(float(nchars[a]["start"]), float(nchars[b - 1]["end"]), nor_dur, len(codes))
            seq = codes[n0:n1]
            if len(seq) == 0:
                continue
            key = unit(feat[d0:d1].mean(0))
            keys.append(key)
            meta.append({"word": w, "uid": r["id"], "n_char": b - a, "codes": seq.astype(np.int16).tolist()})
        if i % 100 == 0 or i == len(rows):
            print(f"lib {i}/{len(rows)} items={len(meta)}", flush=True)
        torch.cuda.empty_cache()
    keys = np.stack(keys).astype(np.float32)
    LIB_PATH.mkdir(parents=True, exist_ok=True)
    np.save(LIB_PATH / "keys.npy", keys)
    with open(LIB_PATH / "meta.jsonl", "w") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"saved word lib {len(meta)} types={len({m['word'] for m in meta})}", flush=True)
    return {"keys": keys, "meta": meta}


@torch.no_grad()
def build_reference(fe, s2mel, campplus, cfg, ref16, ref22, device):
    inputs = fe.processor(ref16, sampling_rate=16000, return_tensors="pt")
    spk = fe.model(
        input_features=inputs.input_features.to(device),
        attention_mask=inputs.attention_mask.to(device),
        output_hidden_states=True,
    ).hidden_states[17]
    spk = (spk - fe.mean) / fe.std
    _, S_ref = fe.codec.quantize(spk)
    ref_mel = mel_spectrogram(
        torch.from_numpy(ref22).to(device).float().unsqueeze(0),
        n_fft=1024, num_mels=80, sampling_rate=MEL_SR, hop_size=256, win_size=1024, fmin=0, fmax=None, center=False,
    )
    ref_len = torch.LongTensor([ref_mel.size(2)]).to(device)
    fb = torchaudio.compliance.kaldi.fbank(
        torch.from_numpy(ref16).to(device).float().unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000,
    )
    fb = fb - fb.mean(dim=0, keepdim=True)
    style = campplus(fb.unsqueeze(0))
    prompt_cond = s2mel.models["length_regulator"](S_ref, ylens=ref_len, n_quantizers=3, f0=None)[0]
    return style, prompt_cond, ref_mel


def retrieve(keys, meta, query, exclude_uid: str):
    q = unit(query)
    sims = keys @ q
    order = np.argsort(-sims)
    for idx in order:
        if meta[int(idx)]["uid"] != exclude_uid:
            return meta[int(idx)], float(sims[int(idx)])
    return meta[int(order[0])], float(sims[int(order[0])])


def synth(fe, s2mel, style, prompt_cond, ref_mel, bv, codes, device):
    codes = np.asarray(codes, dtype=np.int64)
    if len(codes) == 0:
        codes = np.zeros(1, dtype=np.int64)
    codes_t = torch.from_numpy(codes).to(device).unsqueeze(0)
    S_infer = fe.codec.quantizer.vq2emb(codes_t.unsqueeze(1)).transpose(1, 2)
    target_lengths = (torch.LongTensor([len(codes)]) * 1.72).long().to(device)
    cond = s2mel.models["length_regulator"](S_infer, ylens=target_lengths, n_quantizers=3, f0=None)[0]
    cat = torch.cat([prompt_cond, cond], dim=1)
    with torch.no_grad():
        vc = s2mel.models["cfm"].inference(cat, torch.LongTensor([cat.size(1)]).to(device), ref_mel, style, None, 25, inference_cfg_rate=0.7)
        vc = vc[:, :, ref_mel.size(-1):]
        return bv(vc.float()).squeeze().float().detach().cpu().numpy()


def main():
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    fe = SemanticFrontend("cuda")
    lib = build_lib(fe)
    cfg = OmegaConf.load(str(ROOT / "indextts2/config.yaml"))
    s2mel = MyModel(cfg.s2mel, use_gpt_latent=True)
    s2mel, *_ = load_checkpoint2(s2mel, None, str(ROOT / "indextts2/s2mel.pth"), load_only_params=True)
    s2mel = s2mel.to(device).eval()
    for p in s2mel.parameters():
        p.requires_grad = False
    s2mel.models["cfm"].estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
    campplus = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus.load_state_dict(torch.load(str(ROOT / "campplus/campplus_cn_common.bin"), map_location="cpu"))
    campplus = campplus.to(device).eval()
    bv = bigvgan.BigVGAN.from_pretrained(str(ROOT / "bigvgan_v2_22khz_80band_256x"), use_cuda_kernel=False)
    bv.remove_weight_norm()
    bv = bv.eval().to(device)

    ref, sr = sf.read(str(ROOT / "listen_samples_all/0001_S006T004E000N00000/normal.wav"), dtype="float32")
    if ref.ndim > 1:
        ref = ref.mean(1)
    ref16 = resample_to_16k(ref, sr)
    ref22 = torchaudio.functional.resample(torch.from_numpy(ref.astype("float32")).unsqueeze(0), sr, MEL_SR).squeeze(0).numpy()
    style, prompt_cond, ref_mel = build_reference(fe, s2mel, campplus, cfg, ref16, ref22, device)

    by_id = {r["id"]: r for r in load_all_rows()}
    summary = []
    n_hit = n_all = n_hit2 = n_all2 = 0
    for uid in TEST_IDS:
        r = by_id[uid]
        folder_src = listen_dir(uid)
        dys, dsr = sf.read(str(Path(r["audio"])), dtype="float32")
        if dys.ndim > 1:
            dys = dys.mean(1)
        dys16 = resample_to_16k(dys, dsr)
        feat = fe.features(dys16).numpy()
        Td = feat.shape[0]
        dys_dur = len(dys16) / 16000.0
        onsets = r["onsets"]
        ends = onsets[1:] + [dys_dur]
        spans = word_spans(r["chars"], r["text"])
        pred_words = []
        gold_words = []
        code_parts = []
        details = []
        for a, b, w in spans:
            d0, d1 = frame_span(onsets[a], ends[b - 1], dys_dur, Td)
            if d1 - d0 < 2:
                pred_words.append("?")
                gold_words.append(w)
                continue
            hit, sim = retrieve(lib["keys"], lib["meta"], feat[d0:d1].mean(0), uid)
            pred_words.append(hit["word"])
            gold_words.append(w)
            code_parts.append(np.asarray(hit["codes"], dtype=np.int64))
            details.append({"gold": w, "pred": hit["word"], "sim": round(sim, 3), "n_char": b - a})
            n_all += 1
            n_hit += int(hit["word"] == w)
            if b - a >= 2:
                n_all2 += 1
                n_hit2 += int(hit["word"] == w)
        codes = np.concatenate(code_parts) if code_parts else np.zeros(1, dtype=np.int64)
        wav = synth(fe, s2mel, style, prompt_cond, ref_mel, bv, codes, device)
        dest = OUT / f"{r['_split']}_{uid}"
        dest.mkdir(parents=True, exist_ok=True)
        sf.write(dest / "dys.wav", dys16, 16000)
        sf.write(dest / "word_knn.wav", wav, MEL_SR)
        if folder_src and (folder_src / "normal.wav").exists():
            shutil.copy2(folder_src / "normal.wav", dest / "normal.wav")
        char_pred = ROOT / "runs/dsr/listen_dys2normal_v2"
        # copy char-level output if this uid was exported
        for p in char_pred.glob(f"*_{uid}"):
            if (p / "lm_corrected.wav").exists():
                shutil.copy2(p / "lm_corrected.wav", dest / "char_lm.wav")
        item = {
            "id": uid,
            "text": r["text"],
            "gold_words": gold_words,
            "pred_words": pred_words,
            "details": details,
            "dir": str(dest),
        }
        summary.append(item)
        print(f"{uid} {r['text']}", flush=True)
        print(f"  gold={gold_words}", flush=True)
        print(f"  pred={pred_words}", flush=True)

    acc = n_hit / max(n_all, 1)
    acc2 = n_hit2 / max(n_all2, 1)
    rec = {"word_acc": acc, "word_acc_len2": acc2, "n": n_all, "n_len2": n_all2, "items": summary}
    (OUT / "summary.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2))
    print(f"word acc {acc:.3f} ({n_hit}/{n_all})  len>=2 {acc2:.3f} ({n_hit2}/{n_all2})", flush=True)
    print("done ->", OUT, flush=True)


if __name__ == "__main__":
    main()
