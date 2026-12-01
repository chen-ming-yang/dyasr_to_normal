# 正常音 → 构音

详细迭代与当前默认见 [`S06_正常到构音转换.md`](S06_正常到构音转换.md)。

默认链路（s06_v2 权重）：

```text
文本 / 正常音
  →（文本时）Qwen3-TTS 克隆 + ForcedAligner
  → 字长模型 train_duration_v2
  → WSOLA
  → MelVC train_vc_wsola_stft_v2（残差 0.6，energy_freq 门）
  → BigVGAN
```

脚本：`dsr/infer_from_text.py`、`dsr/infer_from_normal.py`。
