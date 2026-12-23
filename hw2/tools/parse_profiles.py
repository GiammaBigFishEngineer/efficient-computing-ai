#!/usr/bin/env python3
"""Turn profile_onnx_runtime.py outputs (one .txt per model) into measurements/pi_results.csv.

    python3 tools/parse_profiles.py measurements/logs --out measurements/pi_results.csv

Columns: model (file stem), storage_bytes, median_ms, std_ms, ram_bytes (ORT CPU arena held), log.
HW2-E2E.ipynb reads median_ms of the rows gatekeeper_opt and intent_classifier_opt.
"""

import argparse
import csv
import re
from pathlib import Path

PATTERNS = {
    "storage_bytes": re.compile(r"ONNX file size:\s+([\d,]+) bytes"),
    "median_ms": re.compile(r"Inference median:\s+([\d.]+) ms"),
    "std_ms": re.compile(r"Inference std \(pop\.\):\s+([\d.]+) ms"),
    "ram_bytes": re.compile(r"ORT CPU arena held:\s+([\d,]+) bytes"),
}


def parse(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    row = {"model": path.stem}
    for key, pattern in PATTERNS.items():
        match = pattern.search(text)
        row[key] = match.group(1).replace(",", "") if match else ""
    row["log"] = str(path)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--out", type=Path, default=Path("measurements/pi_results.csv"))
    args = parser.parse_args()

    rows = [parse(p) for p in sorted(args.logs.glob("*.txt"))]
    with open(args.out, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=["model", *PATTERNS, "log"])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        mib = int(row["storage_bytes"]) / 2**20 if row["storage_bytes"] else float("nan")
        print(f"{row['model']:32} {mib:8.2f} MiB  {row['median_ms']:>9} ms  RAM {row['ram_bytes']} B")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
