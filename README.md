# 构音 ↔ 正常（S06）

实验机工作目录在 `/cmy/cmy/dysa`。本仓库同步脚本与文档；不含录音、特征和预训练权重。

当前默认数据划分：`data/char_align/s06_v2/`（train 1455 / dev 128 / test 130）。

## 文档（三类模型分开记）

| 文档 | 内容 |
|---|---|
| [`S06_构音标注模型.md`](S06_构音标注模型.md) | 构音字起点：仅音频 v14 / 音频+文本 v15 |
| [`S06_构音到正常转换.md`](S06_构音到正常转换.md) | 构音 → 正常：单字分类器 + 句级 n-gram |
| [`S06_正常到构音转换.md`](S06_正常到构音转换.md) | 正常 → 构音：字长 + WSOLA + MelVC |
| [`S06_构音标注数据集_版本记录.md`](S06_构音标注数据集_版本记录.md) | 标注数据包 v1 / v2 |
| [`normal_to_dysarthric.md`](normal_to_dysarthric.md) | 正常→构音的短入口（指向上面专篇） |

## 当前默认链路（摘要）

**构音 → 正常**

```text
构音 wav → 字起点切段 → Wav2Vec2-BERT 第 17 层
  → 音节分类器 top-10 → 4-gram beam
  → 音节库 / 预生成正常 wav 拼接（或 s2mel + BigVGAN）
```

权重默认：`train_syllable_cls_v2`、`ngram_train_only`、`syllable_lib_v2`。脚本：`dsr/encode_syllable.py`、`dsr/infer_lm.py`、`dsr/infer_concat.py`。全量金标 onset、train-only LM：dev 29.8%，test 33.0%。

**正常 → 构音**

```text
文本/正常音 → 字长 train_duration_v2 → WSOLA
  → MelVC train_vc_wsola_stft_v2（残差 0.6，energy_freq）→ BigVGAN
```

**构音标注**

- 仅音频：`small_wave_cnn_ctx`（v14，test 0.243 s）
- 有参考转录：`small_wave_text_v2`（v15，test 0.141 s）

## 代码

实现在 `dsr/`。路径多为实验机绝对路径。运行前把 `dsr/stubs` 放进 `PYTHONPATH`（绕过 IndexTTS 的 DAC 训练依赖）。

| 文件 | 作用 |
|---|---|
| `dsr/infer_lm.py` | 构音→正常：分类器 + n-gram + s2mel |
| `dsr/encode_syllable.py` / `infer_concat.py` | 编码 + 预生成 wav 拼接 |
| `dsr/train_syllable_cls.py` / `train_syllable_ngram.py` | 判音与音级 LM |
| `dsr/train_onset.py` / `train_onset_text.py` / `infer_onset_text.py` | 构音切点 |
| `dsr/infer_from_text.py` / `infer_from_normal.py` | 正常→构音 |
| `dsr/train_duration.py` / `train_vc.py` / `train_vc_stft.py` | 字长与 MelVC |
