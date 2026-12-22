"""Publish explicitly synthetic counts to exercise the local displays."""
import argparse
from datetime import datetime, timezone
import json
import math
import random
import time
import urllib.request

from .core import load_station, ZoneState


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/station.json")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--seconds", type=int, default=120)
    a = p.parse_args()
    config = load_station(a.config)
    rng = random.Random(42)
    states = {z["id"]: ZoneState() for z in config["zones"]}
    for t in range(a.seconds):
        for i, zone in enumerate(config["zones"]):
            capacity = zone["capacity"]
            fraction = max(0, .55 + .38*math.sin(t/13+i*.7) + rng.uniform(-.04, .04))
            count, occupancy, level = states[zone["id"]].update(capacity*fraction, capacity)
            event = {"station": config["station"], "zone": zone["id"],
                     "ts": datetime.now(timezone.utc).isoformat(), "count": round(count, 2),
                     "capacity": capacity, "occupancy": round(occupancy, 2), "level": level,
                     "confidence": .8, "mode": "synthetic"}
            req = urllib.request.Request(a.url.rstrip("/")+"/api/events", data=json.dumps(event).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=2) as response:
                response.read()
        time.sleep(1)


if __name__ == "__main__":
    main()
