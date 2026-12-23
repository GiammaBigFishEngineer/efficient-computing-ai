#!/usr/bin/env python3
"""Fake edge device for HW3 development without the Raspberry Pi (temporary substitute).

--mode redis  writes fake readings, meta and alerts straight into Redis, i.e. what edge_node.py
              plus bridge.ipynb would produce. Lets the REST server and the dashboard be built
              before Davide's parts exist.
--mode mqtt   publishes fake telemetry on ecai27/group<N>/telemetry with the edge_node.py schema.
              Lets the bridge be tested without the RPi.

In both modes it subscribes to ecai27/group<N>/config/<mac> and applies sampling_interval and
temp_threshold like the real node, so /config can be tested end to end.

    python3 hw3/tools/fake_device.py --mode redis                 # default fake MAC 0xfa4e00000001
    python3 hw3/tools/fake_device.py --mode mqtt --interval 2
    python3 hw3/tools/fake_device.py --cleanup                    # delete the fake MAC's keys
"""

import argparse
import json
import random
import threading
import time

from common import FAKE_MAC, config_topic, load_env, mqtt_client, redis_client, telemetry_topic

RETENTION_MS = 7 * 24 * 3600 * 1000  # keep the free Redis Cloud database small
MAX_ALERTS = 50


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["redis", "mqtt"], default="redis")
    parser.add_argument("--mac", default=FAKE_MAC)
    parser.add_argument("--interval", type=int, default=5, help="initial sampling_interval (s)")
    parser.add_argument("--threshold", type=float, default=25.0, help="initial temp_threshold (°C)")
    parser.add_argument("--count", type=int, default=0, help="stop after N samples (0 = forever)")
    parser.add_argument("--cleanup", action="store_true", help="delete this MAC's Redis keys and exit")
    args = parser.parse_args()
    load_env()

    mac = args.mac
    keys = [f"{mac}:temperature", f"{mac}:humidity", f"device:{mac}:meta", f"device:{mac}:alerts"]
    if args.cleanup:
        print("deleted", redis_client().delete(*keys), "keys for", mac)
        return

    config = {"sampling_interval": args.interval, "temp_threshold": args.threshold}
    lock = threading.Lock()

    def on_message(client, userdata, msg):
        try:
            new = json.loads(msg.payload.decode("utf-8"))
            interval = new["sampling_interval"]
            threshold = new["temp_threshold"]
            if isinstance(interval, bool) or not isinstance(interval, int) or not 1 <= interval <= 30:
                raise ValueError(f"sampling_interval {interval!r}")
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
                raise ValueError(f"temp_threshold {threshold!r}")
        except Exception as exc:
            print(f"[config] rejected {msg.payload!r}: {exc}")
            return
        with lock:
            config.update(sampling_interval=interval, temp_threshold=float(threshold))
        print(f"[config] applied {config}")

    mqtt = mqtt_client()
    mqtt.on_message = on_message
    mqtt.on_connect = lambda c, u, f, rc, p: c.subscribe(config_topic(mac))
    mqtt.loop_start()
    r = redis_client() if args.mode == "redis" else None
    print(f"fake device {mac}, mode {args.mode}, listening on {config_topic(mac)}")

    temperature, humidity, sent = 23.5, 50.0, 0
    try:
        while args.count == 0 or sent < args.count:
            with lock:
                current = dict(config)
            temperature = round(min(30.0, max(18.0, temperature + random.uniform(-0.4, 0.5))), 1)
            humidity = round(min(80.0, max(30.0, humidity + random.uniform(-1.0, 1.0))), 1)
            ts = int(time.time() * 1000)

            if args.mode == "mqtt":
                payload = {"mac_address": mac, "timestamp_ms": ts, "temperature": temperature,
                           "humidity": humidity, "config": current}
                mqtt.publish(telemetry_topic(), json.dumps(payload))
            else:
                r.ts().add(f"{mac}:temperature", ts, temperature, retention_msecs=RETENTION_MS)
                r.ts().add(f"{mac}:humidity", ts, humidity, retention_msecs=RETENTION_MS)
                r.hset(f"device:{mac}:meta", mapping={**current, "last_seen_ms": ts})
                if temperature > current["temp_threshold"]:
                    alert = {"timestamp_ms": ts, "temperature": temperature,
                             "threshold": current["temp_threshold"],
                             "excess": round(temperature - current["temp_threshold"], 2)}
                    r.lpush(f"device:{mac}:alerts", json.dumps(alert))
                    r.ltrim(f"device:{mac}:alerts", 0, MAX_ALERTS - 1)
            sent += 1
            print(f"{ts}  T={temperature}  H={humidity}  config={current}")
            time.sleep(current["sampling_interval"])
    except KeyboardInterrupt:
        pass
    finally:
        mqtt.loop_stop()
        mqtt.disconnect()


if __name__ == "__main__":
    main()
