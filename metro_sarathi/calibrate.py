"""Fit camera and zone specific ridge corrections on manually counted frames."""
import argparse
import csv
import json
from pathlib import Path
import random

from .core import error_metrics

FEATURES = ("raw_det", "raw_density", "foreground")


def apply_calibration(models, station, zone, det, density, foreground):
    model = models.get(station, {}).get(zone)
    if model is None or det is None or density is None or foreground is None:
        return None
    return max(0.0, float(model["intercept"] + sum(w*x for w, x in
               zip(model["weights"], (det, density, foreground)))))


def main():
    import numpy as np
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--out", default="models/calibration.json")
    p.add_argument("--alpha", type=float, default=1.0)
    a = p.parse_args()
    if a.alpha <= 0:
        p.error("alpha must be positive")
    with open(a.csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    buckets = {}
    for r in rows:
        buckets.setdefault((r["station"], r["zone"]), []).append(r)
    models, report = {}, {}
    for (station, zone), rs in buckets.items():
        groups = sorted({r["group"] for r in rs})
        if len(groups) < 2:
            raise ValueError(f"{station}/{zone} needs at least two independent groups")
        random.Random(42).shuffle(groups)
        held = set(groups[:max(1, round(len(groups)*0.2))])
        train = [r for r in rs if r["group"] not in held]
        test = [r for r in rs if r["group"] in held]
        if len(train) < 5 or not test:
            raise ValueError(f"Too few calibration rows for {station}/{zone}")
        def matrix(items):
            return np.array([[float(r[k]) for k in FEATURES]+[1.0] for r in items])
        x, y = matrix(train), np.array([float(r["truth"]) for r in train])
        penalty = np.diag([a.alpha]*len(FEATURES)+[0.0])
        coef = np.linalg.solve(x.T@x+penalty, x.T@y)
        truth = [float(r["truth"]) for r in test]
        predicted = np.maximum(0, matrix(test)@coef).tolist()
        models.setdefault(station, {})[zone] = {"weights": coef[:-1].tolist(), "intercept": float(coef[-1])}
        report[f"{station}/{zone}"] = {"held_out_groups": sorted(held),
            "calibrated": error_metrics(truth, predicted),
            "detector": error_metrics(truth, [float(r["raw_det"]) for r in test]),
            "density": error_metrics(truth, [float(r["raw_density"]) for r in test])}
    if not models:
        raise ValueError("No calibration rows")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(models, indent=2), encoding="utf-8")
    out.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
