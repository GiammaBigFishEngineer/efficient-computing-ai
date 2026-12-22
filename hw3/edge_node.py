#!/usr/bin/env python3
"""HW3 Exercise 1: bidirectional edge node on the Raspberry Pi 4.

Publishes DHT-11 telemetry on ecai27/group<N>/telemetry every `sampling_interval` seconds and
applies configuration messages received on ecai27/group<N>/config/<mac_address>.

    ECAI_GROUP=<N> python3 edge_node.py
"""

import json
import os
import threading
import time
import uuid

import paho.mqtt.client as mqtt

GROUP_ID = os.environ.get("ECAI_GROUP", "N")  # TODO: assigned group number
BROKER = "broker.emqx.io"
PORT = 1883
MAC_ADDRESS = hex(uuid.getnode())  # e.g. "0xf0b61e0bfe09"
TELEMETRY_TOPIC = f"ecai27/group{GROUP_ID}/telemetry"
CONFIG_TOPIC = f"ecai27/group{GROUP_ID}/config/{MAC_ADDRESS}"

MIN_INTERVAL, MAX_INTERVAL = 1, 30

# Active configuration, shared between the MQTT network thread and the main loop.
config = {"sampling_interval": 5, "temp_threshold": 25.0}
config_lock = threading.Lock()


def on_connect(client, userdata, flags, reason_code, properties):
    print(f"Connected to {BROKER} ({reason_code}); subscribing to {CONFIG_TOPIC}")
    client.subscribe(CONFIG_TOPIC)  # re-subscribed on every reconnect


def on_message(client, userdata, msg):
    # TODO(Ex1.2): json.loads; validate 1 <= sampling_interval <= 30 (int) and numeric temp_threshold;
    #              update `config` under config_lock; log every change; ignore invalid messages.
    raise NotImplementedError


def read_sensor(dht_device):
    """Return (temperature, humidity) or None when the DHT-11 read fails."""
    # TODO(Ex1.1): try dht_device.temperature / .humidity; on failure re-init the sensor (lab 2)
    raise NotImplementedError


def main() -> None:
    import adafruit_dht  # imported here so the module can be loaded off the RPi
    from board import D4

    dht_device = adafruit_dht.DHT11(D4)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(BROKER, PORT)
    client.loop_start()  # non-blocking background network loop

    try:
        while True:
            with config_lock:
                current = dict(config)
            # TODO(Ex1.1): read the sensor; build {mac_address, timestamp_ms, temperature, humidity,
            #              config: current}; client.publish(TELEMETRY_TOPIC, json.dumps(payload))
            time.sleep(current["sampling_interval"])
    except KeyboardInterrupt:
        pass
    finally:
        client.loop_stop()
        client.disconnect()
        dht_device.exit()


if __name__ == "__main__":
    main()
