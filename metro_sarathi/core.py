"""Geometry, occupancy, routing and guidance shared by the edge and core."""
from dataclasses import dataclass
import json
import math
from pathlib import Path


def load_station(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not config.get("station") or not config.get("zones"):
        raise ValueError("Station and zones are required")
    ids = set()
    for z in config["zones"]:
        if z["id"] in ids:
            raise ValueError("Duplicate zone ID: " + z["id"])
        ids.add(z["id"])
        if z["capacity"] <= 0 or z["area_m2"] <= 0:
            raise ValueError("Zone capacity and area must be positive")
        p = z["polygon"]
        if len(p) < 3 or any(len(v) != 2 or not all(0 <= x <= 1 for x in v) for v in p):
            raise ValueError("Polygons must contain at least three normalized points")
        area = abs(sum(p[i][0] * p[(i+1) % len(p)][1] -
                       p[(i+1) % len(p)][0] * p[i][1] for i in range(len(p)))) / 2
        if area < 1e-8:
            raise ValueError("Degenerate polygon: " + z["id"])
    return config


def contains(polygon, x, y):
    """Ray casting with edges included."""
    inside = False
    for i, (ax, ay) in enumerate(polygon):
        bx, by = polygon[(i + 1) % len(polygon)]
        cross = (x-ax)*(by-ay) - (y-ay)*(bx-ax)
        if abs(cross) < 1e-9 and min(ax, bx)-1e-9 <= x <= max(ax, bx)+1e-9 and min(ay, by)-1e-9 <= y <= max(ay, by)+1e-9:
            return True
        if (ay > y) != (by > y) and x < (bx-ax)*(y-ay)/(by-ay)+ax:
            inside = not inside
    return inside


def zone_for(zones, x, y):
    # Shared boundaries and overlapping polygons belong to the first zone.
    return next((z["id"] for z in zones if contains(z["polygon"], x, y)), None)


def level_of(percent, previous=None, low=40, high=75, margin=5):
    if not 0 <= margin < min(low, high-low):
        raise ValueError("Invalid hysteresis thresholds")
    if previous is None:
        return "Less crowded" if percent < low else "Moderate" if percent < high else "Crowded"
    if previous == "Less crowded":
        return "Crowded" if percent > high+margin else "Moderate" if percent > low+margin else previous
    if previous == "Crowded":
        return "Less crowded" if percent < low-margin else "Moderate" if percent < high-margin else previous
    return "Crowded" if percent > high+margin else "Less crowded" if percent < low-margin else "Moderate"


@dataclass
class ZoneState:
    count: float | None = None
    level: str | None = None

    def update(self, count, capacity, alpha=0.3):
        if not math.isfinite(count) or count < 0 or capacity <= 0 or not 0 < alpha <= 1:
            raise ValueError("Invalid count, capacity or smoothing factor")
        self.count = count if self.count is None else alpha*count + (1-alpha)*self.count
        percent = 100*self.count/capacity
        self.level = level_of(percent, self.level)
        return self.count, percent, self.level


class Router:
    def __init__(self, threshold=0.8, margin=0.15, initial="detector"):
        if threshold <= margin or margin < 0:
            raise ValueError("Invalid routing thresholds")
        self.threshold, self.margin, self.mode = threshold, margin, initial

    def update(self, density):
        if density > self.threshold+self.margin:
            self.mode = "density"
        elif density < self.threshold-self.margin:
            self.mode = "detector"
        return self.mode


def effective_capacity(capacity, load, alight_rate):
    if capacity <= 0 or load < 0 or not 0 <= alight_rate <= 1:
        raise ValueError("Invalid coach state")
    return max(0.0, capacity - load + load*alight_rate)


def guidance(coaches, waiting, distances, previous=None, beta=1.0, distance_weight=0.5, eta=0.3):
    """One probability vector per platform zone. Full coaches receive zero advice."""
    if not coaches or not 0 < eta <= 1 or beta <= 0:
        raise ValueError("Invalid guidance parameters")
    ebc = [effective_capacity(c["capacity"], c["load"], c["alight_rate"]) for c in coaches]
    if len(waiting) == len(coaches):
        coach_waiting = [max(0.0, float(w)) for w in waiting]
    elif len(waiting) == len(distances) and distances:
        coach_waiting = [0.0] * len(coaches)
        for z, row in enumerate(distances):
            if len(row) != len(coaches):
                raise ValueError("Distance matrix has wrong width")
            weights = [math.exp(-max(0.0, float(d))) for d in row]
            wsum = sum(weights) or 1.0
            wz = max(0.0, float(waiting[z]))
            for i, w in enumerate(weights):
                coach_waiting[i] += wz * (w / wsum)
    else:
        raise ValueError("Waiting counts must match coaches or platform zones")
    pressure = [coach_waiting[i] / max(v, 1e-6) for i, v in enumerate(ebc)]
    result = []
    for z, row in enumerate(distances):
        if len(row) != len(coaches):
            raise ValueError("Distance matrix has wrong width")
        scores = [-beta*(pressure[i] + distance_weight*row[i]) if ebc[i] > 0 else -math.inf
                  for i in range(len(coaches))]
        if max(scores) == -math.inf:
            probs = [0.0]*len(coaches)
        else:
            peak = max(scores)
            probs = [math.exp(s-peak) if math.isfinite(s) else 0.0 for s in scores]
            total = sum(probs)
            probs = [p/total for p in probs]
            if previous is not None and z < len(previous) and len(previous[z]) == len(probs):
                probs = [(1-eta)*a + eta*b if ebc[i] > 0 else 0.0
                         for i, (a, b) in enumerate(zip(previous[z], probs))]
                total = sum(probs)
                probs = [p/total for p in probs] if total else [0.0]*len(probs)
        result.append(probs)
    return {"effective_capacity": ebc, "pressure": pressure, "probabilities": result}


def error_metrics(actual, predicted):
    if not actual or len(actual) != len(predicted):
        raise ValueError("Nonempty paired values required")
    errors = [float(p)-float(a) for a, p in zip(actual, predicted)]
    return {"mae": sum(abs(e) for e in errors)/len(errors),
            "rmse": math.sqrt(sum(e*e for e in errors)/len(errors))}


def gini(values):
    if not values or any(x < 0 for x in values):
        raise ValueError("Nonnegative values required")
    if sum(values) == 0:
        return 0.0
    s = sorted(values)
    return sum((2*i-len(s)-1)*v for i, v in enumerate(s, 1))/(len(s)*sum(s))
