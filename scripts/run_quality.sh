#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?Set MODEL to your LLaMA-2 HF ID or local model directory}"
: "${CALIBRATION:?Set CALIBRATION to training .jsonl text}"
: "${EVALUATION:?Set EVALUATION to disjoint evaluation .jsonl text}"
OUT="${OUT:-results/quality}"
mkdir -p "$OUT"
python -m unittest discover -s tests -v
python run.py calibrate --model "$MODEL" --data "$CALIBRATION" --corrections "$OUT/corrections.pt" --output "$OUT/calibration.json"
for mode in fp16 ct ct-corrected; do
  python run.py ppl --model "$MODEL" --data "$EVALUATION" --mode "$mode" --corrections "$OUT/corrections.pt" --output "$OUT/$mode.json"
done
