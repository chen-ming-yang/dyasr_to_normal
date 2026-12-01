#!/usr/bin/env bash
# Resume after syllable_lib OOM: skip finished ingest/onset/ngram/classifier.
set -euo pipefail
source /cmy/cmy/activate_ms.sh
cd /cmy/cmy/dysa/dsr
export PYTHONUNBUFFERED=1
export TORCH_DISABLE_NATIVE_JIT=1
export TORCHDYNAMO_DISABLE=1
LOG=/cmy/cmy/dysa/runs/dsr/train_all_v2.log
STATUS=/cmy/cmy/dysa/runs/dsr/train_all_v2.status

say() {
  echo "$1" | tee "$STATUS"
  echo "==== $1 $(date -u) ===="
}

{
  say "dys_to_normal_syllable_lib"
  python build_syllable_lib.py

  say "normal_to_dys_duration"
  python train_duration.py --out /cmy/cmy/dysa/runs/dsr/train_duration_v2 --align /cmy/cmy/dysa/data/char_align/s06_v2

  say "normal_to_dys_wsola_cache"
  python build_vc_cache_wsola.py --out /cmy/cmy/dysa/runs/dsr/vc_cache_wsola_v2 --align /cmy/cmy/dysa/data/char_align/s06_v2

  say "normal_to_dys_melvc"
  python train_vc.py --cache /cmy/cmy/dysa/runs/dsr/vc_cache_wsola_v2 --out /cmy/cmy/dysa/runs/dsr/train_vc_wsola_v2

  say "normal_to_dys_stft"
  python train_vc_stft.py \
    --cache /cmy/cmy/dysa/runs/dsr/vc_cache_wsola_v2 \
    --out /cmy/cmy/dysa/runs/dsr/train_vc_wsola_stft_v2 \
    --resume /cmy/cmy/dysa/runs/dsr/train_vc_wsola_v2/best.pt \
    --stft-weight 0.5 \
    --batch 4 \
    --accum 2

  say "compare_listen"
  python compare_v1_v2.py

  say "done"
} >>"$LOG" 2>&1
