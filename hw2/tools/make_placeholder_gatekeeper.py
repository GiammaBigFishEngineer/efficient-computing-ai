#!/usr/bin/env python3
"""Temporary substitute (team use only, not a deliverable).

Exports an UNTRAINED TinyGatekeeperNet with the team ONNX contract, so Davide (voice_monitor.py)
and Filippo (HW2-E2E.ipynb) can work before the trained gatekeeper exists. Its predictions are
meaningless; replace it with Filippo's results/gatekeeper_opt.onnx as soon as it is ready.

    python tools/make_placeholder_gatekeeper.py            # -> results/gatekeeper_opt.onnx
    python tools/make_placeholder_gatekeeper.py --out results/gatekeeper_fp32.onnx

Needs torch, transformers, onnxruntime (Deepnote or a laptop; not needed on the RPi).
"""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from transformers import AutoModel

MODEL_NAME = "huawei-noah/TinyBERT_General_4L_312D"


class TinyGatekeeperNet(nn.Module):
    """Verbatim copy of the starter-kit architecture (do not modify)."""

    def __init__(self, pretrained_model_name, embed_dim=32, hidden_dim=64, num_classes=2):
        super().__init__()
        backbone = AutoModel.from_pretrained(pretrained_model_name)
        static_weights = backbone.embeddings.word_embeddings.weight.detach().clone()
        pad_id = backbone.config.pad_token_id or 0
        del backbone
        self.embedding = nn.Embedding.from_pretrained(static_weights, freeze=True, padding_idx=pad_id)
        self.proj = nn.Linear(static_weights.size(1), embed_dim)
        self.dropout = nn.Dropout(0.3)
        self.conv1d = nn.Conv1d(in_channels=embed_dim, out_channels=hidden_dim, kernel_size=3, padding=1)
        self.act = nn.ReLU()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, input_ids, attention_mask):
        x = self.dropout(self.proj(self.embedding(input_ids)))
        x = self.act(self.conv1d(x.transpose(1, 2)))
        mask = attention_mask.unsqueeze(1).to(x.dtype)
        x_masked = x * mask
        lengths = mask.sum(dim=-1).clamp(min=1.0)
        mean_pool = x_masked.sum(dim=-1) / lengths
        max_pool = x.masked_fill(mask == 0, -1e9).max(dim=-1).values
        return self.classifier(torch.cat([mean_pool, max_pool], dim=-1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("results/gatekeeper_opt.onnx"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    model = TinyGatekeeperNet(MODEL_NAME).eval()
    ids = torch.tensor([[101, 2707, 6016, 102]], dtype=torch.long)
    options = dict(
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "logits": {0: "batch"},
        },
        opset_version=17,
    )
    try:
        torch.onnx.export(model, (ids, torch.ones_like(ids)), str(args.out), dynamo=False, **options)
    except TypeError:  # older torch without the `dynamo` flag
        torch.onnx.export(model, (ids, torch.ones_like(ids)), str(args.out), **options)

    session = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    assert {i.name for i in session.get_inputs()} == {"input_ids", "attention_mask"}
    assert [o.name for o in session.get_outputs()] == ["logits"]
    for length in (3, 17):
        x = np.ones((1, length), dtype=np.int64)
        assert session.run(["logits"], {"input_ids": x, "attention_mask": x})[0].shape == (1, 2)
    print(f"PLACEHOLDER (untrained) gatekeeper written to {args.out} "
          f"({args.out.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
