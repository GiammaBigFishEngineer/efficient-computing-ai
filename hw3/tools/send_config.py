#!/usr/bin/env python3
"""Publish a configuration message by hand (substitute for PUT /config while the REST server
does not exist yet). Exactly the payload rest_server.ipynb will publish.

    python3 hw3/tools/send_config.py --mac 0xf0b61e0bfe09 --interval 2 --threshold 22.5
"""

import argparse
import json

from common import FAKE_MAC, config_topic, load_env, mqtt_client


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mac", default=FAKE_MAC)
    parser.add_argument("--interval", type=int, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    args = parser.parse_args()
    load_env()

    client = mqtt_client()
    client.loop_start()
    payload = json.dumps({"sampling_interval": args.interval, "temp_threshold": args.threshold})
    info = client.publish(config_topic(args.mac), payload)
    info.wait_for_publish(timeout=10)
    print(f"published {payload} on {config_topic(args.mac)} (published={info.is_published()})")
    client.loop_stop()
    client.disconnect()


if __name__ == "__main__":
    main()
