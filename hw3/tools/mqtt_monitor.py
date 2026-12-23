#!/usr/bin/env python3
"""Print every MQTT message of the group (telemetry and config), for debugging.

    python3 hw3/tools/mqtt_monitor.py
"""

import json
from datetime import datetime

from common import group_id, load_env, mqtt_client


def main() -> None:
    load_env()
    topic = f"ecai27/group{group_id()}/#"

    def on_message(client, userdata, msg):
        try:
            body = json.dumps(json.loads(msg.payload), ensure_ascii=False)
        except ValueError:
            body = msg.payload.decode("utf-8", errors="replace")
        print(f"{datetime.now():%H:%M:%S.%f}  {msg.topic}  {body}")

    client = mqtt_client()
    client.on_message = on_message
    client.on_connect = lambda c, u, f, rc, p: (c.subscribe(topic), print(f"subscribed to {topic}"))
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        client.disconnect()


if __name__ == "__main__":
    main()
