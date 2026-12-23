"""Shared helpers for the HW3 development tools (not deliverables).

Configuration comes from environment variables, optionally loaded from the repo-root .env:
ECAI_GROUP, REDIS_HOST, REDIS_PORT, REDIS_USERNAME, REDIS_PASSWORD.
"""

import os
from pathlib import Path

BROKER = "broker.emqx.io"
PORT = 1883
FAKE_MAC = "0xfa4e00000001"  # same format as hex(uuid.getnode()); never a real device


def load_env() -> None:
    """Load KEY=VALUE lines from the repo-root .env without overriding variables already set."""
    env_file = Path(__file__).resolve().parents[2] / ".env"
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def group_id() -> str:
    group = os.environ.get("ECAI_GROUP", "N")
    if group == "N":
        print("WARNING: ECAI_GROUP not set, using 'groupN' (shared with anyone else who forgot it)")
    return group


def telemetry_topic() -> str:
    return f"ecai27/group{group_id()}/telemetry"


def config_topic(mac_address: str) -> str:
    return f"ecai27/group{group_id()}/config/{mac_address}"


def redis_client():
    import redis

    return redis.Redis(
        host=os.environ["REDIS_HOST"],
        port=int(os.environ["REDIS_PORT"]),
        username=os.environ.get("REDIS_USERNAME", "default"),
        password=os.environ["REDIS_PASSWORD"],
        decode_responses=True,
    )


def mqtt_client():
    import paho.mqtt.client as mqtt

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.connect(BROKER, PORT)
    return client
