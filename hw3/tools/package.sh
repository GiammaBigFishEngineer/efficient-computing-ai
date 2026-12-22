#!/usr/bin/env bash
# Build HW3_Group<N>.zip with exactly the files the assignment asks for (flat archive).
#   GROUP=7 ./tools/package.sh
set -euo pipefail
cd "$(dirname "$0")/.."
GROUP="${GROUP:?set GROUP=<group number>}"
NAME="HW3_Group${GROUP}"

files=(
  "report/${NAME}.pdf"
  "edge_node.py"
  "bridge.ipynb"
  "rest_server.ipynb"
  "dashboard.ipynb"
)
missing=0
for f in "${files[@]}"; do [[ -f "$f" ]] || { echo "MISSING: $f"; missing=1; }; done
[[ $missing -eq 0 ]] || exit 1

if grep -l -E "NotImplementedError|TODO|Team notes" "${files[@]:1}"; then
  echo "WARNING: the files above still contain TODO / NotImplementedError / team notes"
fi
if grep -l -E 'ECAI_GROUP.{1,3}, .{0,2}N.{0,2}\)' "${files[@]:1}"; then  # also matches JSON-escaped quotes
  echo "WARNING: the files above still default to groupN: set the real group number"
fi

rm -f "${NAME}.zip"
zip -j "${NAME}.zip" "${files[@]}"
unzip -l "${NAME}.zip"
