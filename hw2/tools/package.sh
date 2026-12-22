#!/usr/bin/env bash
# Build HW2_Group<N>.zip with exactly the files the assignment asks for (flat archive).
#   GROUP=7 ./tools/package.sh
set -euo pipefail
cd "$(dirname "$0")/.."
GROUP="${GROUP:?set GROUP=<group number>}"
NAME="HW2_Group${GROUP}"

files=(
  "report/${NAME}.pdf"
  "HW2-Gatekeeper-Training.ipynb"
  "HW2-Intent-Quantization.ipynb"
  "HW2-E2E.ipynb"
  "voice_monitor.py"
)
missing=0
for f in "${files[@]}"; do [[ -f "$f" ]] || { echo "MISSING: $f"; missing=1; }; done
[[ $missing -eq 0 ]] || exit 1

# Leftovers that cost points ("code must run cleanly").
if grep -l -E "NotImplementedError|TODO|Team notes" "${files[@]:1}"; then
  echo "WARNING: the files above still contain TODO / NotImplementedError / team notes"
fi

rm -f "${NAME}.zip"
zip -j "${NAME}.zip" "${files[@]}"
unzip -l "${NAME}.zip"
