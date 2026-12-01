#!/usr/bin/env python3
"""Cut words with jieba, then decode a syllable sequence inside each word.

Each character is still classified acoustically. The word only constrains the
joint pinyin path (lexicon of train-word pronunciations). Synthesis looks up
each syllable in the syllable library, not a whole-word code dump.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import jieba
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
from semantic_frontend import SemanticFrontend, resample_to_16k
from train_syllable_cls import SyllableClassifier

ALIGN = ROOT / "data/char_align/s06_v2"
LISTEN = ROOT / "listen_samples_all"
CLS = ROOT / "runs/dsr/train_syllable_cls_v2/best.pt"
LIB = ROOT / "runs/dsr/syllable_lib_v2"
OUT = ROOT / "runs/dsr/listen_word_syllable"
MEL_SR = 22050
TOPK = 8
BEAM = 8
LEX_WEIGHT = 2.0

TEST_IDS = [
    "S006T004E000N00011",
    "S006T004E000N00033",
    "S006T004E000N00048",
    "S006T004E000N00079",
    "S006T048E000N00035",
    "S006T014E000N00004",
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
    if "".join(words) != "".join(chars):
        return [(i, i + 1, chars[i]) for i in range(len(chars))]
    spans, i = [], 0
    for w in words:
        spans.append((i, i + len(w), w))
        i += len(w)
    return spans


def pinyin_of(word: str) -> tuple[str, ...]:
    return tuple(lazy_pinyin(word, style=Style.TONE3))


def build_lexicon(rows: list[dict]) -> Counter:
    lex: Counter = Counter()
    for r in rows:
        if r["_split"] != "train":
            continue
        for w in han_words(r["text"]):
            lex[pinyin_of(w)] += 1
    return lex


def listen_dir(uid: str) -> Path | None:
    hits = list(LISTEN.glob(f"*_{uid}"))
    return hits[0] if hits else None


def frame_span(start, end, dur, n):
    a = int(round(start / dur * n))
    b = int(round(end / dur * n))
    return max(0, min(a, n)), max(0, min(b, n))


def char_topk(cls, feat, onsets, ends, dys_dur, Td, id_to_pinyin, device, k=TOPK):
    cands = []
    for t0, t1 in zip(onsets, ends):
        a, b = frame_span(t0, t1, dys_dur, Td)
        if b - a < 2:
            b = min(a + 2, Td)
        if b <= a:
            cands.append([("∅", -20.0)])
            continue
        seg = torch.from_numpy(feat[a:b]).unsqueeze(0).to(device)
        mask = torch.ones(1, seg.size(1), dtype=torch.bool, device=device)
        with torch.no_grad():
            logits = cls(seg, mask)
        probs = torch.softmax(logits, dim=-1)[0]
        top = torch.topk(probs, k=min(k, probs.numel()))
        cands.append(
            [
                (id_to_pinyin[int(i)], float(np.log(max(float(p), 1e-12))))
                for i, p in zip(top.indices.cpu().numpy(), top.values.cpu().numpy())
            ]
        )
    return cands


def decode_word(cands, lex: Counter, lex_weight: float = LEX_WEIGHT):
    """Beam over per-char top-k; add lexicon bonus on the finished pinyin tuple."""
    beams = [((), 0.0)]
    for cand in cands:
        nxt = []
        for seq, score in beams:
            for syll, ac in cand:
                nxt.append((seq + (syll,), score + ac))
        nxt.sort(key=lambda x: -x[1])
        beams = nxt[:BEAM]
    scored = []
    for seq, score in beams:
        bonus = lex_weight * np.log(lex[seq] + 1.0) if seq in lex else 0.0
        scored.append((seq, score + bonus, seq in lex))
    scored.sort(key=lambda x: -x[1])
    seq, _, in_lex = scored[0]
    return list(seq), bool(in_lex)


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


def main():
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_all_rows()
    lex = build_lexicon(rows)
    print(f"lexicon pinyin-types {len(lex)}", flush=True)

    fe = SemanticFrontend("cuda")
    ckpt = torch.load(str(CLS), map_location="cpu", weights_only=False)
    id_to_pinyin = {int(k): v for k, v in ckpt["id_to_pinyin"].items()}
    cls = SyllableClassifier(d_in=1024, d_h=512, n_class=ckpt["n_class"]).to(device)
    cls.load_state_dict(ckpt["model"])
    cls.eval()
    syll_meta = [json.loads(l) for l in open(LIB / "meta.jsonl")]
    py_to_sample = {sm["pinyin"]: sm["samples"][0] for sm in syll_meta}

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

    by_id = {r["id"]: r for r in rows}
    n_syl = n_hit = n_word = n_word_ok = 0
    summary = []
    for uid in TEST_IDS:
        r = by_id[uid]
        dys, dsr = sf.read(str(Path(r["audio"])), dtype="float32")
        if dys.ndim > 1:
            dys = dys.mean(1)
        dys16 = resample_to_16k(dys, dsr)
        feat = fe.features(dys16).numpy()
        Td = feat.shape[0]
        dys_dur = len(dys16) / 16000.0
        onsets = r["onsets"]
        ends = onsets[1:] + [dys_dur]
        gold_py = lazy_pinyin(r["chars"], style=Style.TONE3)
        pred_all = []
        details = []
        for a, b, w in word_spans(r["chars"], r["text"]):
            cands = char_topk(
                cls, feat, onsets[a:b], ends[a:b], dys_dur, Td, id_to_pinyin, device,
            )
            seq, in_lex = decode_word(cands, lex)
            pred_all.extend(seq)
            gold = list(pinyin_of(w))
            hit = sum(x == y for x, y in zip(seq, gold))
            n_syl += len(gold)
            n_hit += hit
            ok = seq == gold
            n_word += 1
            n_word_ok += int(ok)
            details.append({"word": w, "gold": gold, "pred": seq, "in_lex": in_lex, "ok": ok})
        code_parts = []
        for p in pred_all:
            samp = py_to_sample.get(p)
            if samp is not None:
                code_parts.append(np.asarray(samp["codes"], dtype=np.int64))
        codes = np.concatenate(code_parts) if code_parts else np.zeros(1, dtype=np.int64)
        wav = synth(fe, s2mel, style, prompt_cond, ref_mel, bv, codes, device)
        dest = OUT / f"{r['_split']}_{uid}"
        dest.mkdir(parents=True, exist_ok=True)
        sf.write(dest / "dys.wav", dys16, 16000)
        sf.write(dest / "word_syllable.wav", wav, MEL_SR)
        src = listen_dir(uid)
        if src and (src / "normal.wav").exists():
            shutil.copy2(src / "normal.wav", dest / "normal.wav")
        for p in (ROOT / "runs/dsr/listen_dys2normal_v2").glob(f"*_{uid}"):
            if (p / "lm_corrected.wav").exists():
                shutil.copy2(p / "lm_corrected.wav", dest / "char_lm.wav")
        for p in (ROOT / "runs/dsr/listen_word_knn").glob(f"*_{uid}"):
            if (p / "word_knn.wav").exists():
                shutil.copy2(p / "word_knn.wav", dest / "word_knn.wav")
        item = {
            "id": uid,
            "text": r["text"],
            "gold_py": gold_py,
            "pred_py": pred_all,
            "syl_hit": sum(x == y for x, y in zip(pred_all, gold_py)),
            "n": len(gold_py),
            "details": details,
            "dir": str(dest),
        }
        summary.append(item)
        print(f"{uid} {r['text']}  {item['syl_hit']}/{item['n']}", flush=True)
        print(f"  gold={gold_py}", flush=True)
        print(f"  pred={pred_all}", flush=True)
        for d in details:
            print(f"    {d['word']}: {d['gold']} -> {d['pred']} lex={d['in_lex']}", flush=True)

    rec = {
        "syl_acc": n_hit / max(n_syl, 1),
        "word_exact": n_word_ok / max(n_word, 1),
        "n_syl": n_syl,
        "n_word": n_word,
        "items": summary,
    }
    (OUT / "summary.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2))
    print(f"syllable acc {rec['syl_acc']:.3f}  word-exact {rec['word_exact']:.3f}", flush=True)
    print("done ->", OUT, flush=True)


if __name__ == "__main__":
    main()
