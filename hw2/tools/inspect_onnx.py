#!/usr/bin/env python3
"""Operator counts and parameter bytes per operator type of one or more ONNX models.

    python tools/inspect_onnx.py results/gatekeeper_fp32.onnx results/intent_classifier.onnx
"""

import sys

import onnx
from onnx import numpy_helper


def breakdown(path: str) -> None:
    model = onnx.load(path)
    sizes = {init.name: numpy_helper.to_array(init).nbytes for init in model.graph.initializer}
    total_params = sum(sizes.values())
    counts, op_bytes = {}, {}
    for node in model.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
        for name in node.input:
            if name in sizes:
                op_bytes[node.op_type] = op_bytes.get(node.op_type, 0) + sizes.pop(name)
    opsets = {o.domain or "ai.onnx": o.version for o in model.opset_import}
    print(f"\n{path}\n  opsets {opsets}, parameters {total_params / 2**20:.2f} MiB")
    print(f"  {'operator':28}{'count':>7}{'param MiB':>12}{'share':>8}")
    for op in sorted(counts, key=lambda o: -op_bytes.get(o, 0)):
        b = op_bytes.get(op, 0)
        print(f"  {op:28}{counts[op]:7d}{b / 2**20:12.2f}{100 * b / max(total_params, 1):7.1f}%")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for model_path in sys.argv[1:]:
        breakdown(model_path)
