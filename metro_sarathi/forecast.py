"""Time-ordered, direct-horizon forecasting from minute-level counts."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
from zoneinfo import ZoneInfo

from .core import error_metrics

LAGS = 12
HORIZONS = (5, 10, 15)


def parse_time(value):
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Timestamps must include a UTC offset")
    return dt.astimezone(timezone.utc)


def minute(dt):
    return dt.replace(second=0, microsecond=0)


def features(counts, timestamp, tz="Asia/Kolkata", headway=None):
    if len(counts) != LAGS:
        raise ValueError(f"Expected {LAGS} consecutive minute values")
    local = timestamp.astimezone(ZoneInfo(tz))
    hour = local.hour + local.minute/60
    day = local.weekday()
    return list(map(float, counts)) + [
        math.sin(2*math.pi*hour/24), math.cos(2*math.pi*hour/24),
        math.sin(2*math.pi*day/7), math.cos(2*math.pi*day/7),
        float(headway or 0), float(headway is None)]


def aggregate(rows):
    """Rows are (aware datetime, station, zone, count, optional headway)."""
    bins = {}
    for dt, station, zone, count, headway in rows:
        if not math.isfinite(count) or count < 0:
            raise ValueError("Counts must be finite and nonnegative")
        key = (station, zone, minute(dt))
        bins.setdefault(key, []).append((count, headway))
    series = {}
    for (station, zone, dt), values in bins.items():
        hw = [v[1] for v in values if v[1] is not None]
        series.setdefault((station, zone), {})[dt] = (
            sum(v[0] for v in values)/len(values), sum(hw)/len(hw) if hw else None)
    return series


def examples(series, horizon, tz):
    for key, values in series.items():
        for dt in sorted(values):
            past = [dt-timedelta(minutes=i) for i in range(LAGS-1, -1, -1)]
            target = dt+timedelta(minutes=horizon)
            if target not in values or any(t not in values for t in past):
                continue
            counts = [values[t][0] for t in past]
            yield dt, target, features(counts, dt, tz, values[dt][1]), values[target][0], counts[-1]


def load_forecaster(path):
    import joblib
    model = joblib.load(path)
    if model.get("version") != 1 or model.get("lags") != LAGS:
        raise ValueError("Incompatible forecast artifact")
    return model


def forecast_latest(series, artifact):
    """Return persistence when a complete recent window or a model is unavailable."""
    if not series:
        return {}
    end = max(series)
    last = series[end][0]
    past = [end-timedelta(minutes=i) for i in range(LAGS-1, -1, -1)]
    ready = artifact is not None and all(t in series for t in past)
    if ready:
        from threadpoolctl import threadpool_limits
        x = features([series[t][0] for t in past], end, artifact["timezone"], series[end][1])
        with threadpool_limits(limits=1, user_api="openmp"):
            return {str(h): {"count": max(0.0, float(m.predict([x])[0])), "method": "gradient_boosting"}
                    for h, m in artifact["models"].items()}
    return {str(h): {"count": last, "method": "persistence"} for h in HORIZONS}


def train(args):
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        rows = [(parse_time(r["timestamp"]), r["station"], r["zone"], float(r["count"]),
                 float(r["headway"]) if r.get("headway") else None) for r in csv.DictReader(f)]
    series = aggregate(rows)
    times = sorted({t for values in series.values() for t in values})
    if len(times) < 60:
        raise ValueError("At least 60 distinct minutes are required")
    cutoff = times[int(len(times)*0.8)]
    models, metrics = {}, {}
    for horizon in HORIZONS:
        ex = list(examples(series, horizon, args.timezone))
        train_set = [e for e in ex if e[1] < cutoff]
        test_set = [e for e in ex if e[0] >= cutoff]
        if len(train_set) < 20 or not test_set:
            raise ValueError(f"Insufficient consecutive data for {horizon}-minute forecast")
        model = HistGradientBoostingRegressor(max_iter=160, max_leaf_nodes=15, l2_regularization=1.0,
                                              early_stopping=False, random_state=42)
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1, user_api="openmp"):
            model.fit([e[2] for e in train_set], [e[3] for e in train_set])
        actual = [e[3] for e in test_set]
        with threadpool_limits(limits=1, user_api="openmp"):
            pred = [max(0.0, float(v)) for v in model.predict([e[2] for e in test_set])]
        metrics[str(horizon)] = {"model": error_metrics(actual, pred),
                                "persistence": error_metrics(actual, [e[4] for e in test_set]),
                                "test_windows": len(test_set)}
        models[horizon] = model
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"version": 1, "lags": LAGS, "timezone": args.timezone, "models": models}, path)
    import json
    report = {"cutoff_utc": cutoff.isoformat(), "metrics": metrics}
    path.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def demo_data(args):
    import random
    rng = random.Random(42)
    start = datetime(2026, 1, 5, tzinfo=timezone.utc)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "station", "zone", "count", "headway"])
        for i in range(args.days*1440):
            dt = start+timedelta(minutes=i)
            local = dt.astimezone(ZoneInfo("Asia/Kolkata"))
            hour = local.hour + local.minute/60
            peak = math.exp(-((hour-9)/2.0)**2) + 0.85*math.exp(-((hour-18)/2.5)**2)
            for z in range(1, 7):
                count = max(0, round(8+z+45*peak*(0.8 if local.weekday() >= 5 else 1)+rng.gauss(0, 2)))
                w.writerow([dt.isoformat(), "DEMO", f"platform_{z}", count, 4])
    print("Wrote synthetic demonstration data:", path)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--csv", required=True)
    t.add_argument("--out", default="models/forecast/forecast.joblib")
    t.add_argument("--timezone", default="Asia/Kolkata")
    t.set_defaults(func=train)
    d = sub.add_parser("demo-data")
    d.add_argument("--out", required=True)
    d.add_argument("--days", type=int, default=7)
    d.set_defaults(func=demo_data)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
