#!/usr/bin/env python3
"""Dysarthric→normal by continuous-vector retrieval.

Each character span is pooled to a unit 1024-d Wav2Vec2-BERT vector. Nearest
train instance (same space) donates its normal RepCodec sequence. That copies
a nearby real production instead of looking up one frozen code string per pinyin.

--mode top1     copy the single nearest neighbor's codes
--mode topk-lm  neighbors propose pinyin; sentence n-gram picks the path;
                codes still come from the best neighbor of the chosen pinyin
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from omegaconf import OmegaConf
from pypinyin import Style, lazy_pinyin

ROOT = Path("/cmy/cmy/dysa")
sys.path.insert(0, str(ROOT / "index-tts-full"))
sys.path.insert(0, str(ROOT / "dsr"))
sys.path.insert(0, str(ROOT / "dsr" / "stubs"))

from indextts.s2mel.modules.audio import mel_spectrogram
from indextts.s2mel.modules.bigvgan import bigvgan
from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus
from indextts.s2mel.modules.commons import MyModel, load_checkpoint2
from infer_lm import NgramLM, beam_search
from semantic_frontend import SemanticFrontend, resample_to_16k

ALIGN = ROOT / "data/char_align/s06_v2"
LISTEN = ROOT / "listen_samples_all"
LIB = ROOT / "runs/dsr/vec_instance_lib_v2"
NGRAM = ROOT / "runs/dsr/syllable_ngram_v2/ngram.json"
MEL_SR = 22050

TEST_IDS = [
    "S006T004E000N00011",
    "S006T004E000N00033",
    "S006T004E000N00048",
    "S006T004E000N00079",
    "S006T048E000N00035",
    "S006T014E000N00004",
]


def frame_span(start, end, dur, n):
    a = int(round(start / dur * n))
    b = int(round(end / dur * n))
    return max(0, min(a, n)), max(0, min(max(b, a + 1), n))


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def listen_dir(uid: str) -> Path | None:
    hits = list(LISTEN.glob(f"*_{uid}"))
    return hits[0] if hits else None


def load_rows(split: str | None = None) -> list[dict]:
    rows = []
    for sp in ("train", "dev", "test"):
        if split and sp != split:
            continue
        for line in open(ALIGN / f"{sp}.jsonl"):
            r = json.loads(line)
            r["_split"] = sp
            rows.append(r)
    return rows


def build_lib(fe) -> dict:
    if (LIB / "keys.npy").exists() and (LIB / "meta.jsonl").exists():
        keys = np.load(LIB / "keys.npy")
        meta = [json.loads(l) for l in open(LIB / "meta.jsonl")]
        print(f"loaded instance lib {len(meta)} dim={keys.shape}", flush=True)
        return {"keys": keys, "meta": meta}

    keys, meta = [], []
    rows = load_rows("train")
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
        feat = fe.features(dys16)
        if torch.is_tensor(feat):
            feat = feat.numpy()
        Td = feat.shape[0]
        dys_dur = len(dys16) / 16000.0
        nor, nsr = sf.read(str(folder / "normal.wav"), dtype="float32")
        if nor.ndim > 1:
            nor = nor.mean(1)
        codes = fe.codes(resample_to_16k(nor, nsr))
        nor_dur = len(resample_to_16k(nor, nsr)) / 16000.0
        onsets = r["onsets"]
        ends = onsets[1:] + [dys_dur]
        py = lazy_pinyin(r["chars"], style=Style.TONE3)
        for j, ch in enumerate(r["chars"]):
            a, b = frame_span(onsets[j], ends[j], dys_dur, Td)
            if b - a < 2:
                continue
            n0, n1 = frame_span(float(nchars[j]["start"]), float(nchars[j]["end"]), nor_dur, len(codes))
            seq = codes[n0:n1]
            if len(seq) == 0:
                continue
            keys.append(unit(feat[a:b].mean(0)))
            meta.append({
                "uid": r["id"],
                "char": ch,
                "pinyin": py[j],
                "codes": seq.astype(np.int16).tolist(),
            })
        if i % 100 == 0 or i == len(rows):
            print(f"lib {i}/{len(rows)} n={len(meta)}", flush=True)
        torch.cuda.empty_cache()
    keys = np.stack(keys).astype(np.float32)
    LIB.mkdir(parents=True, exist_ok=True)
    np.save(LIB / "keys.npy", keys)
    with open(LIB / "meta.jsonl", "w") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"saved instance lib {len(meta)}", flush=True)
    return {"keys": keys, "meta": meta}


def neighbors(keys, meta, query, exclude_uid: str, k: int):
    q = unit(query)
    sims = keys @ q
    order = np.argsort(-sims)
    out = []
    for idx in order:
        m = meta[int(idx)]
        if m["uid"] == exclude_uid:
            continue
        out.append((m, float(sims[int(idx)])))
        if len(out) >= k:
            break
    return out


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
        vc = s2mel.models["cfm"].inference(
            cat, torch.LongTensor([cat.size(1)]).to(device), ref_mel, style, None, 25, inference_cfg_rate=0.7,
        )
        vc = vc[:, :, ref_mel.size(-1):]
        return bv(vc.float()).squeeze().float().detach().cpu().numpy()


def decode_top1(neighs):
    hit, sim = neighs[0]
    return hit["pinyin"], np.asarray(hit["codes"], dtype=np.int64), sim, hit["char"]


def decode_topk_lm(all_neighs, lm):
    cands = []
    by_pos_py = []
    for neighs in all_neighs:
        seen = {}
        for m, sim in neighs:
            p = m["pinyin"]
            if p not in seen or sim > seen[p][1]:
                seen[p] = (m, sim)
        ranked = sorted(seen.values(), key=lambda x: -x[1])[:10]
        by_pos_py.append({m["pinyin"]: (m, sim) for m, sim in ranked})
        cands.append([(m["pinyin"], float(np.log(max((sim + 1.0) / 2.0, 1e-6)))) for m, sim in ranked])
    seq = beam_search(cands, lm, beam_width=8, top_k=10, lm_weight=0.3)
    pys, codes = [], []
    for p, store in zip(seq, by_pos_py):
        m, sim = store.get(p, next(iter(store.values())))
        pys.append(m["pinyin"])
        codes.append(np.asarray(m["codes"], dtype=np.int64))
    return pys, codes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("top1", "topk-lm"), default="top1")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    out = args.out or (ROOT / "runs/dsr" / f"listen_vec_knn_{args.mode.replace('-', '_')}")
    device = torch.device("cuda")
    out.mkdir(parents=True, exist_ok=True)

    fe = SemanticFrontend("cuda")
    lib = build_lib(fe)
    keys, meta = lib["keys"], lib["meta"]
    lm = NgramLM(NGRAM) if args.mode == "topk-lm" else None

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

    ref, sr = sf.read(str(LISTEN / "0001_S006T004E000N00000/normal.wav"), dtype="float32")
    if ref.ndim > 1:
        ref = ref.mean(1)
    ref16 = resample_to_16k(ref, sr)
    ref22 = torchaudio.functional.resample(
        torch.from_numpy(ref.astype("float32")).unsqueeze(0), sr, MEL_SR,
    ).squeeze(0).numpy()
    style, prompt_cond, ref_mel = build_reference(fe, s2mel, campplus, cfg, ref16, ref22, device)

    by_id = {r["id"]: r for r in load_rows()}
    n_hit = n_tot = 0
    summary = []
    for uid in TEST_IDS:
        r = by_id[uid]
        dys, dsr = sf.read(str(Path(r["audio"])), dtype="float32")
        if dys.ndim > 1:
            dys = dys.mean(1)
        dys16 = resample_to_16k(dys, dsr)
        feat = fe.features(dys16)
        if torch.is_tensor(feat):
            feat = feat.numpy()
        Td = feat.shape[0]
        dys_dur = len(dys16) / 16000.0
        onsets = r["onsets"]
        ends = onsets[1:] + [dys_dur]
        gold = lazy_pinyin(r["chars"], style=Style.TONE3)
        neigh_pos = []
        for t0, t1 in zip(onsets, ends):
            a, b = frame_span(t0, t1, dys_dur, Td)
            if b - a < 2:
                b = min(a + 2, Td)
            neigh_pos.append(neighbors(keys, meta, feat[a:b].mean(0), uid, args.k))
        if args.mode == "top1":
            pred, parts = [], []
            details = []
            for gold_p, neighs in zip(gold, neigh_pos):
                p, seq, sim, ch = decode_top1(neighs)
                pred.append(p)
                parts.append(seq)
                details.append({"gold": gold_p, "pred": p, "sim": round(sim, 3), "nn_char": ch})
            codes = np.concatenate(parts) if parts else np.zeros(1, dtype=np.int64)
        else:
            pred, parts = decode_topk_lm(neigh_pos, lm)
            codes = np.concatenate(parts) if parts else np.zeros(1, dtype=np.int64)
            details = [{"gold": g, "pred": p} for g, p in zip(gold, pred)]
        hit = sum(a == b for a, b in zip(pred, gold))
        n_hit += hit
        n_tot += len(gold)
        wav = synth(fe, s2mel, style, prompt_cond, ref_mel, bv, codes, device)
        dest = out / f"{r['_split']}_{uid}"
        dest.mkdir(parents=True, exist_ok=True)
        sf.write(dest / "dys.wav", dys16, 16000)
        sf.write(dest / "vec_knn.wav", wav, MEL_SR)
        src = listen_dir(uid)
        if src and (src / "normal.wav").exists():
            shutil.copy2(src / "normal.wav", dest / "normal.wav")
        for p in (ROOT / "runs/dsr/listen_dys2normal_v2").glob(f"*_{uid}"):
            if (p / "lm_corrected.wav").exists():
                shutil.copy2(p / "lm_corrected.wav", dest / "char_lm.wav")
        item = {
            "id": uid,
            "text": r["text"],
            "gold": gold,
            "pred": pred,
            "hit": hit,
            "n": len(gold),
            "details": details,
            "dir": str(dest),
        }
        summary.append(item)
        print(f"{uid} {r['text']} {hit}/{len(gold)}", flush=True)
        print(f"  gold={gold}", flush=True)
        print(f"  pred={pred}", flush=True)

    rec = {"mode": args.mode, "syl_acc": n_hit / max(n_tot, 1), "n": n_tot, "items": summary}
    (out / "summary.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2))
    print(f"{args.mode} syllable acc {rec['syl_acc']:.3f} ({n_hit}/{n_tot})", flush=True)
    print("done ->", out, flush=True)


if __name__ == "__main__":
    main()
