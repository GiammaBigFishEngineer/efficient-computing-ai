#!/usr/bin/env bash
# Run ON THE RASPBERRY PI from anywhere: profiles every results/*.onnx with --repeat 100
# and collects measurements/pi_results.csv (commit it: the tables and HW2-E2E.ipynb read it).
#
#   ./tools/profile_all_pi.sh                      # all models
#   ./tools/profile_all_pi.sh results/gatekeeper_opt.onnx results/intent_classifier_opt.onnx
set -euo pipefail
cd "$(dirname "$0")/.."

TEXT="${TEXT:-Start sending measurements to cloud storage.}"   # same sentence for every model
REPEAT="${REPEAT:-100}"

[[ -f results/tokenizer.json && -f results/labels.json ]] || {
  echo "results/ must contain tokenizer.json and labels.json (from lab 4)"; exit 1; }

mkdir -p measurements/logs
models=("$@"); [[ ${#models[@]} -gt 0 ]] || models=(results/*.onnx)
for m in "${models[@]}"; do
  name=$(basename "$m" .onnx)
  echo "=== $name"
  python3 profile_onnx_runtime.py "$TEXT" --model-dir results --onnx-path "$m" --repeat "$REPEAT" \
    | tee "measurements/logs/$name.txt"
done
rm -f intent_inference_*.json   # raw ORT traces, the per-node summary is already in the logs
python3 tools/parse_profiles.py measurements/logs --out measurements/pi_results.csv
