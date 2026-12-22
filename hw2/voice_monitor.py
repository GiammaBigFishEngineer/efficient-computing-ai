#!/usr/bin/env python3
"""HW2 Exercise 5: temperature/humidity monitor with a staged AI voice user interface.

Run on the Raspberry Pi 4 (DHT-11 on GPIO 4, USB microphone):

    set -a; . ../.env; set +a          # REDIS_HOST, REDIS_PORT, REDIS_USERNAME, REDIS_PASSWORD
    python3 voice_monitor.py --threshold 0.5 --model-dir results --interval 2.0

The model directory must contain tokenizer.json, labels.json, gatekeeper_opt.onnx and
intent_classifier_opt.onnx (inputs input_ids/attention_mask, output logits).
"""

import argparse
import json
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import redis
from tokenizers import Tokenizer

MIN_INTERVAL = 1.0
MAX_INTERVAL = 5.0

# Shared global state between the Moonshine callback and the sensor loop.
cloud_enabled = True
sampling_interval = 2.0
state_lock = threading.Lock()


def get_mac_address() -> str:
    mac = uuid.getnode()
    return ":".join(f"{(mac >> i) & 0xff:02x}" for i in range(40, -1, -8))


class StagedIntentEngine:
    """Gatekeeper first; the intent classifier runs only when p_supp >= threshold."""

    def __init__(self, model_dir: Path, threshold: float):
        self.threshold = threshold
        self.labels = json.loads((model_dir / "labels.json").read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        providers = ["CPUExecutionProvider"]
        # Loaded once at startup, so model initialisation is excluded from per-command latency.
        self.gatekeeper = ort.InferenceSession(str(model_dir / "gatekeeper_opt.onnx"), providers=providers)
        self.classifier = ort.InferenceSession(str(model_dir / "intent_classifier_opt.onnx"), providers=providers)

    def classify(self, text: str) -> tuple[str, float]:
        """Return (intent, p_supp) for a non-empty transcript."""
        # TODO(Ex5): tokenize -> numpy int64 input_ids / attention_mask [1, L]
        # TODO(Ex5): gatekeeper logits -> p_supp = softmax(z)[1]
        # TODO(Ex5): p_supp < threshold -> ("unknown", p_supp)  (early exit, classifier NOT run)
        # TODO(Ex5): otherwise argmax of classifier logits -> self.labels[...]
        raise NotImplementedError


def apply_intent(intent: str) -> None:
    """Deterministic state transitions of the HW2 command table (clamped to [1, 5] s)."""
    global cloud_enabled, sampling_interval
    with state_lock:
        # TODO(Ex5): enable_cloud / disable_cloud (idempotent, print confirmation),
        #            increase_interval / decrease_interval (+-1 s, clamped, print when at the limit),
        #            unknown (no change, print that no action was executed).
        raise NotImplementedError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threshold", type=float, default=0.5, help="gatekeeper threshold tau*")  # TODO: tau* from Ex. 4
    parser.add_argument("--model-dir", type=Path, default=Path("results"))
    parser.add_argument("--interval", type=float, default=2.0, help="initial sampling interval (s)")
    args = parser.parse_args()

    global sampling_interval
    sampling_interval = min(MAX_INTERVAL, max(MIN_INTERVAL, args.interval))

    engine = StagedIntentEngine(args.model_dir, args.threshold)
    mac_address = get_mac_address()

    redis_client = redis.Redis(
        host=os.environ.get("REDIS_HOST", "your-database-host"),
        port=int(os.environ.get("REDIS_PORT", "12345")),
        username=os.environ.get("REDIS_USERNAME", "default"),
        password=os.environ.get("REDIS_PASSWORD", ""),
    )
    print("Redis connected:", redis_client.ping())

    def on_line(line) -> None:
        text = line.text.strip()
        if not text:
            return
        # TODO(Ex5): intent, p_supp = engine.classify(text); print transcript/intent; apply_intent(intent)
        raise NotImplementedError

    # Imported here so the rest of the module can be imported off the RPi (no GPIO / microphone).
    import adafruit_dht
    from board import D4
    from moonshine_voice import MicTranscriber, ModelArch

    mic = MicTranscriber().language("en").model_arch(ModelArch.TINY_STREAMING).on_line(on_line)
    mic.load()
    dht_device = adafruit_dht.DHT11(D4)

    with mic:
        mic.start()  # Moonshine listens in the background before the sensor loop starts
        try:
            while True:
                # TODO(Ex5): read temperature/humidity (try/except, re-init sensor on failure),
                #            print "YYYY-MM-DD HH:MM:SS.ffffff - {mac}:temperature = T" and humidity,
                #            if cloud_enabled: redis_client.ts().add(f"{mac}:temperature", ts_ms, T) (+ humidity)
                #            else print that cloud telemetry is off.
                with state_lock:
                    interval = sampling_interval
                time.sleep(interval)
        except KeyboardInterrupt:
            mic.stop()
            dht_device.exit()


if __name__ == "__main__":
    main()
