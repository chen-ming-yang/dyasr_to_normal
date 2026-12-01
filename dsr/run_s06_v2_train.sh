#!/usr/bin/env bash
set -euo pipefail
source /cmy/cmy/activate_ms.sh
cd /cmy/cmy/dysa/dsr
export PYTHONUNBUFFERED=1
export TORCH_DISABLE_NATIVE_JIT=1
export TORCHDYNAMO_DISABLE=1
LOG=/cmy/cmy/dysa/runs/dsr/train_v2.log
mkdir -p /cmy/cmy/dysa/runs/dsr

{
  echo "==== ingest $(date) ===="
  python ingest_s06_v2.py

  echo "==== duration $(date) ===="
  python train_duration.py --out /cmy/cmy/dysa/runs/dsr/train_duration_v2 --align /cmy/cmy/dysa/data/char_align/s06_v2

  echo "==== wsola cache $(date) ===="
  python build_vc_cache_wsola.py --out /cmy/cmy/dysa/runs/dsr/vc_cache_wsola_v2 --align /cmy/cmy/dysa/data/char_align/s06_v2

  echo "==== melvc $(date) ===="
  python train_vc.py --cache /cmy/cmy/dysa/runs/dsr/vc_cache_wsola_v2 --out /cmy/cmy/dysa/runs/dsr/train_vc_wsola_v2

  echo "==== stft $(date) ===="
  python train_vc_stft.py \
    --cache /cmy/cmy/dysa/runs/dsr/vc_cache_wsola_v2 \
    --out /cmy/cmy/dysa/runs/dsr/train_vc_wsola_stft_v2 \
    --resume /cmy/cmy/dysa/runs/dsr/train_vc_wsola_v2/best.pt \
    --stft-weight 0.5 \
    --batch 4 \
    --accum 2

  echo "==== compare $(date) ===="
  python compare_v1_v2.py
  echo "==== done $(date) ===="
} 2>&1 | tee -a "$LOG"
