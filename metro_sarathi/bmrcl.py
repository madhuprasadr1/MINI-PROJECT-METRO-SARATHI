"""Train and serve Bengaluru Metro (BMRCL) hourly demand, EBC alighting rate, and herding-aware forecasts."""
import argparse
import csv
from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np

from .core import error_metrics, guidance

DEFAULT_BMRCL_DIR = Path("data/raw/BMRCL/bmrcl-ridership-hourly-main")
DEFAULT_NODES = Path("data/raw/network/bengaluru_metro_nodes.csv")
DEFAULT_EDGES = Path("data/raw/network/bengaluru_metro_edges.csv")
DEFAULT_OUT = Path("models/forecast/bmrcl_forecast.joblib")

PERIOD_LABELS = {
    0: "Early / Late Off-Peak",
    1: "Morning Peak (07–10)",
    2: "Midday (11–16)",
    3: "Evening Peak (17–21)",
    4: "Night (22–23)",
}


def norm_station(name):
    """Normalize Bengaluru Metro station names across BMRCL RTI CSVs and network graph CSVs."""
    s = re.sub(r"[^a-z0-9\s]", " ", str(name or "").lower())
    s = re.sub(r"\b(stn|station)\b", " ", s)
    s = s.replace("yeshwantpur", "yeshwanthpur").replace("jaya prakash", "jayaprakash")
    return re.sub(r"\s+", "", s)


def hour_period(hour):
    h = int(hour) % 24
    if 7 <= h <= 10:
        return 1
    if 11 <= h <= 16:
        return 2
    if 17 <= h <= 21:
        return 3
    if h >= 22:
        return 4
    return 0


def default_headway_min(hour, is_weekend=False):
    h = int(hour) % 24
    if not is_weekend and (h in (8, 9, 10, 17, 18, 19, 20)):
        return 4.0
    if 7 <= h <= 21:
        return 6.0
    return 10.0


def build_station_catalog(nodes_csv):
    """Build normalized alias lookup and metadata from bengaluru_metro_nodes.csv."""
    alias_to_name = {}
    meta = {}
    line_ids = {}
    with Path(nodes_csv).open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            cname = row["station_name"].strip()
            line = row.get("line", "").strip()
            if cname not in meta:
                meta[cname] = {
                    "idx": len(meta),
                    "code": row["station_code"].strip(),
                    "lines": [],
                    "is_interchange": 0,
                }
            if line and line not in meta[cname]["lines"]:
                meta[cname]["lines"].append(line)
            if row.get("is_interchange") == "1" or len(meta[cname]["lines"]) > 1:
                meta[cname]["is_interchange"] = 1
            for cand in [cname, row["station_code"], *row.get("alt_names", "").split("|")]:
                k = norm_station(cand)
                if k:
                    alias_to_name[k] = cname
    for info in meta.values():
        primary_line = info["lines"][0] if info["lines"] else "Unknown"
        info["line_idx"] = line_ids.setdefault(primary_line, len(line_ids))
    return alias_to_name, meta


def _locate_csv(bmrcl_dir, stem):
    root = Path(bmrcl_dir)
    for cand in (
        root / "data" / f"{stem}.csv" / f"{stem}.csv",
        root / "data" / f"{stem}.csv",
        root / f"{stem}.csv",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not find {stem}.csv under {root}")


def load_bmrcl_hourly(bmrcl_dir, alias_to_name):
    """Load hourly station entries and exits into (station, date, hour) -> (entries, exits)."""
    ent_path = _locate_csv(bmrcl_dir, "station-hourly")
    ext_path = _locate_csv(bmrcl_dir, "station-hourly-exits")
    series = {}

    def ingest(path, slot):
        with path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                cname = alias_to_name.get(norm_station(row["Station"]))
                if not cname:
                    continue
                d = date.fromisoformat(row["Date"].strip())
                h = int(row["Hour"])
                val = max(0.0, float(row["Ridership"]))
                bucket = series.setdefault(cname, {})
                pair = bucket.get((d, h))
                if pair is None:
                    pair = [0.0, 0.0]
                    bucket[(d, h)] = pair
                pair[slot] = val

    ingest(ent_path, 0)
    ingest(ext_path, 1)
    return series


def load_od_profiles(bmrcl_dir, alias_to_name):
    """Aggregate stationpair-hourly-enhanced.csv into compact O-D period averages."""
    try:
        path = _locate_csv(bmrcl_dir, "stationpair-hourly-enhanced")
        enhanced = True
    except FileNotFoundError:
        path = _locate_csv(bmrcl_dir, "stationpair-hourly")
        enhanced = False

    sums = {}
    day_types_seen = {0: set(), 1: set()}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f, delimiter=";")
        header = next(reader)
        idx = {col: i for i, col in enumerate(header)}
        i_d, i_h = idx["Date"], idx["Hour"]
        i_o, i_dst, i_r = idx["Origin Station"], idx["Destination Station"], idx["Ridership"]
        i_tr = idx.get("Travelled Stations")
        i_fare = idx.get("Fare")
        for row in reader:
            orig = alias_to_name.get(norm_station(row[i_o]))
            dest = alias_to_name.get(norm_station(row[i_dst]))
            if not orig or not dest:
                continue
            d_str = row[i_d]
            d_obj = date.fromisoformat(d_str)
            wknd = 1 if d_obj.weekday() >= 5 else 0
            day_types_seen[wknd].add(d_str)
            per = hour_period(int(row[i_h]))
            riders = max(0.0, float(row[i_r]))
            fare = float(row[i_fare]) if enhanced and i_fare is not None else 0.0
            stops = int(float(row[i_tr])) if enhanced and i_tr is not None else 0
            key = (orig, dest, wknd, per)
            acc = sums.get(key)
            if acc is None:
                sums[key] = [riders, riders, fare, stops, 1]
            else:
                acc[0] += riders
                if riders > acc[1]:
                    acc[1] = riders
                acc[2] += fare
                acc[3] += stops
                acc[4] += 1

    # Average per hour across all observed hours in each period and day type.
    period_hours = {0: 7, 1: 4, 2: 6, 3: 5, 4: 2}
    od = {}
    for (orig, dest, wknd, per), (s_r, max_r, s_f, s_st, cnt) in sums.items():
        n_days = max(1, len(day_types_seen[wknd]))
        denom = n_days * period_hours[per]
        od[(orig, dest, wknd, per)] = {
            "avg_hourly": round(s_r / denom, 2),
            "peak_hourly": round(max_r, 1),
            "fare": round(s_f / max(1, cnt), 1),
            "stops": round(s_st / max(1, cnt)),
        }
    return od


def _shift_dh(d, h, delta_hours):
    dt = datetime(d.year, d.month, d.day, h) + timedelta(hours=delta_hours)
    return dt.date(), dt.hour


def _feature_row(station_info, d, h, l1, l2, l3, ld1):
    hour = float(h)
    dow = float(d.weekday())
    return [
        float(station_info["idx"]),
        float(station_info["line_idx"]),
        float(station_info["is_interchange"]),
        math.sin(2 * math.pi * hour / 24.0),
        math.cos(2 * math.pi * hour / 24.0),
        math.sin(2 * math.pi * dow / 7.0),
        math.cos(2 * math.pi * dow / 7.0),
        float(1 if d.weekday() >= 5 else 0),
        l1[0], l2[0], l3[0], ld1[0],
        l1[1], l2[1], l3[1], ld1[1],
    ]


def derive_alighting_rate(entries, exits):
    """Fraction of arriving onboard train load expected to alight at this station (Eq. 3.12)."""
    e = max(0.0, float(entries))
    x = max(0.0, float(exits))
    total = e + x
    if total < 1.0:
        return 0.25
    share = x / total
    # Base 0.10 + up to 0.50 scaling with exit dominance & active volume confidence.
    vol_weight = min(1.0, total / 150.0)
    raw = 0.10 + (0.45 * share + 0.05) * (0.55 + 0.45 * vol_weight)
    return round(min(0.65, max(0.10, raw)), 4)


def _r2_score(actual, predicted):
    mean_y = sum(actual) / len(actual)
    ss_tot = sum((a - mean_y) ** 2 for a in actual)
    ss_res = sum((p - a) ** 2 for a, p in zip(actual, predicted))
    return 1.0 - (ss_res / ss_tot) if ss_tot > 1e-9 else 0.0


def _fit_regressor(engine, X_train, y_train, X_val=None, y_val=None):
    chosen = engine
    if chosen == "auto":
        try:
            import lightgbm  # noqa: F401
            chosen = "lightgbm"
        except ImportError:
            chosen = "hgbr"
    x_tr_arr = np.asarray(X_train, dtype=np.float32)
    y_tr_arr = np.asarray(y_train, dtype=np.float32)
    x_va_arr = np.asarray(X_val, dtype=np.float32) if X_val is not None and len(X_val) > 0 else None
    y_va_arr = np.asarray(y_val, dtype=np.float32) if y_val is not None and len(y_val) > 0 else None
    if chosen == "lightgbm":
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(
            n_estimators=450,
            learning_rate=0.05,
            num_leaves=63,
            subsample_for_bin=50000,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
        fit_kw = {"categorical_feature": [0, 1]}
        if x_va_arr is not None:
            import lightgbm as lgb
            fit_kw["eval_set"] = [(x_va_arr, y_va_arr)]
            fit_kw["callbacks"] = [lgb.early_stopping(30, verbose=False)]
        model.fit(x_tr_arr, y_tr_arr, **fit_kw)
        return model, "LightGBM"
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits
    model = HistGradientBoostingRegressor(
        max_iter=300,
        max_leaf_nodes=63,
        l2_regularization=1.0,
        categorical_features=[0, 1],
        early_stopping=bool(x_va_arr is not None and len(x_va_arr) >= 50),
        random_state=42,
    )
    with threadpool_limits(limits=1, user_api="openmp"):
        model.fit(x_tr_arr, y_tr_arr)
    return model, "HistGradientBoosting"


def train_bmrcl(bmrcl_dir=DEFAULT_BMRCL_DIR, nodes_csv=DEFAULT_NODES, out_path=DEFAULT_OUT,
                  engine="auto", include_od=True):
    """Train station-level hourly entry/exit + EBC alighting-rate forecast model on BMRCL RTI data."""
    alias_to_name, station_meta = build_station_catalog(nodes_csv)
    series = load_bmrcl_hourly(bmrcl_dir, alias_to_name)
    if not series:
        raise ValueError(f"No hourly records loaded from {bmrcl_dir}")

    all_dates = sorted({d for bucket in series.values() for (d, _) in bucket})
    if len(all_dates) < 5:
        raise ValueError(f"Expected at least 5 dates in BMRCL dataset, got {len(all_dates)}")
    cutoff = all_dates[max(1, int(len(all_dates) * 0.8))]
    val_cutoff = all_dates[max(1, int(len(all_dates) * 0.65))]

    # Leak-free train-only profile lookup for historical-mean baseline and UI fallback.
    profile_acc = {}
    for st, bucket in series.items():
        for (d, h), (ent, ext) in bucket.items():
            if d >= cutoff:
                continue
            wknd = 1 if d.weekday() >= 5 else 0
            p = profile_acc.setdefault(st, {}).setdefault(wknd, {}).setdefault(h, [0.0, 0.0, 0.0, 0])
            p[0] += ent
            p[1] += ext
            if ent + ext > p[2]:
                p[2] = ent + ext
            p[3] += 1

    station_profiles = {}
    for st, by_wk in profile_acc.items():
        station_profiles[st] = {}
        for wknd, by_h in by_wk.items():
            station_profiles[st][wknd] = {
                h: {
                    "entries": round(s_e / n, 2),
                    "exits": round(s_x / n, 2),
                    "peak_total": round(pk, 1),
                }
                for h, (s_e, s_x, pk, n) in by_h.items()
            }

    X_tr, y_ent_tr, y_ext_tr = [], [], []
    X_val, y_ent_val, y_ext_val = [], [], []
    X_te, y_ent_te, y_ext_te = [], [], []
    pers_ent, pers_ext = [], []
    mean_ent, mean_ext = [], []

    for st, bucket in sorted(series.items()):
        s_info = station_meta[st]
        for (d, h), (ent, ext) in sorted(bucket.items()):
            k1 = _shift_dh(d, h, -1)
            k2 = _shift_dh(d, h, -2)
            k3 = _shift_dh(d, h, -3)
            kd1 = _shift_dh(d, h, -24)
            if any(k not in bucket for k in (k1, k2, k3, kd1)):
                continue
            feat = _feature_row(s_info, d, h, bucket[k1], bucket[k2], bucket[k3], bucket[kd1])
            if d < val_cutoff:
                X_tr.append(feat)
                y_ent_tr.append(ent)
                y_ext_tr.append(ext)
            elif d < cutoff:
                X_val.append(feat)
                y_ent_val.append(ent)
                y_ext_val.append(ext)
            else:
                X_te.append(feat)
                y_ent_te.append(ent)
                y_ext_te.append(ext)
                pers_ent.append(bucket[k1][0])
                pers_ext.append(bucket[k1][1])
                wknd = 1 if d.weekday() >= 5 else 0
                prof = station_profiles.get(st, {}).get(wknd, {}).get(h, {"entries": ent, "exits": ext})
                mean_ent.append(prof["entries"])
                mean_ext.append(prof["exits"])

    if not X_tr or not X_te:
        raise ValueError("Insufficient sequential hourly rows across train/test splits")

    use_lgb = engine == "lightgbm"
    if engine == "auto":
        try:
            import lightgbm  # noqa: F401
            use_lgb = True
        except ImportError:
            use_lgb = False
    resolved_engine = "lightgbm" if use_lgb else "hgbr"
    X_fit = X_tr if resolved_engine == "lightgbm" else (X_tr + X_val)
    y_ent_fit = y_ent_tr if resolved_engine == "lightgbm" else (y_ent_tr + y_ent_val)
    y_ext_fit = y_ext_tr if resolved_engine == "lightgbm" else (y_ext_tr + y_ext_val)

    ent_model, engine_name = _fit_regressor(resolved_engine, X_fit, y_ent_fit, X_val, y_ent_val)
    ext_model, _ = _fit_regressor(resolved_engine, X_fit, y_ext_fit, X_val, y_ext_val)

    X_te_arr = np.asarray(X_te, dtype=np.float32)
    pred_ent = [max(0.0, float(v)) for v in ent_model.predict(X_te_arr)]
    pred_ext = [max(0.0, float(v)) for v in ext_model.predict(X_te_arr)]

    r_true, r_pred = [], []
    for ae, ax, pe, px in zip(y_ent_te, y_ext_te, pred_ent, pred_ext):
        if ae + ax >= 50:
            r_true.append(derive_alighting_rate(ae, ax))
            r_pred.append(derive_alighting_rate(pe, px))

    # Build full-period profiles (combining train+val+test) for serving live future hours cleanly.
    full_acc = {}
    for st, bucket in series.items():
        for (d, h), (ent, ext) in bucket.items():
            wknd = 1 if d.weekday() >= 5 else 0
            p = full_acc.setdefault(st, {}).setdefault(wknd, {}).setdefault(h, [0.0, 0.0, 0.0, 0])
            p[0] += ent
            p[1] += ext
            if ent + ext > p[2]:
                p[2] = ent + ext
            p[3] += 1
    full_profiles = {
        st: {
            wknd: {
                h: {
                    "entries": round(s_e / n, 2),
                    "exits": round(s_x / n, 2),
                    "peak_total": round(pk, 1),
                }
                for h, (s_e, s_x, pk, n) in by_h.items()
            }
            for wknd, by_h in by_wk.items()
        }
        for st, by_wk in full_acc.items()
    }

    od_profiles = load_od_profiles(bmrcl_dir, alias_to_name) if include_od else {}

    metrics = {
        "engine": engine_name,
        "date_range": f"{all_dates[0].isoformat()}..{all_dates[-1].isoformat()}",
        "cutoff_date": cutoff.isoformat(),
        "stations": len(series),
        "train_samples": len(X_tr) + len(X_val),
        "test_samples": len(X_te),
        "od_pairs": len(od_profiles),
        "entries": {
            "model": {**error_metrics(y_ent_te, pred_ent), "r2": round(_r2_score(y_ent_te, pred_ent), 4)},
            "persistence": error_metrics(y_ent_te, pers_ent),
            "hourly_mean": error_metrics(y_ent_te, mean_ent),
        },
        "exits": {
            "model": {**error_metrics(y_ext_te, pred_ext), "r2": round(_r2_score(y_ext_te, pred_ext), 4)},
            "persistence": error_metrics(y_ext_te, pers_ext),
            "hourly_mean": error_metrics(y_ext_te, mean_ext),
        },
        "alight_rate_ebc": error_metrics(r_true, r_pred) if r_true else None,
    }

    artifact = {
        "version": 1,
        "engine": engine_name,
        "entries_model": ent_model,
        "exits_model": ext_model,
        "station_meta": station_meta,
        "alias_to_name": alias_to_name,
        "profiles": full_profiles,
        "od_profiles": od_profiles,
        "metrics": metrics,
    }

    import joblib
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out, compress=3)
    out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_bmrcl_artifact(path=DEFAULT_OUT):
    p = Path(path)
    if not p.is_file():
        return None
    import joblib
    art = joblib.load(p)
    if art.get("version") != 1:
        raise ValueError("Incompatible BMRCL forecast artifact")
    return art


def _profile_pair(profiles, station, wknd, h):
    row = profiles.get(station, {}).get(wknd, {}).get(h % 24)
    if not row:
        return [0.0, 0.0]
    return [float(row["entries"]), float(row["exits"])]


def forecast_station_horizons(artifact, station, target_dt, headway_min=None, live_scale=1.0):
    """Predict hourly entries, exits, and EBC alighting rate for +0h, +1h, +2h, +3h."""
    meta = artifact["station_meta"][station]
    profiles = artifact["profiles"]
    ent_model = artifact["entries_model"]
    ext_model = artifact["exits_model"]

    wknd = 1 if target_dt.weekday() >= 5 else 0
    prev_dt = target_dt - timedelta(days=1)
    wknd_prev = 1 if prev_dt.weekday() >= 5 else 0
    h0 = target_dt.hour
    scale = max(0.5, min(2.0, float(live_scale)))

    # Seed rolling lag history from profile values modulated mildly by live camera activity.
    l_hist = {
        -3: [v * scale for v in _profile_pair(profiles, station, wknd, h0 - 3)],
        -2: [v * scale for v in _profile_pair(profiles, station, wknd, h0 - 2)],
        -1: [v * scale for v in _profile_pair(profiles, station, wknd, h0 - 1)],
    }

    horizons = []
    for step in range(4):
        dt = target_dt + timedelta(hours=step)
        d, h = dt.date(), dt.hour
        w = 1 if d.weekday() >= 5 else 0
        ld1 = _profile_pair(profiles, station, wknd_prev if step == 0 else w, h)
        feat = np.asarray(
            [_feature_row(meta, d, h, l_hist[step - 1], l_hist[step - 2], l_hist[step - 3], ld1)],
            dtype=np.float32,
        )
        p_ent = max(0.0, float(ent_model.predict(feat)[0]))
        p_ext = max(0.0, float(ext_model.predict(feat)[0]))
        l_hist[step] = [p_ent, p_ext]
        hw = headway_min if headway_min is not None else default_headway_min(h, bool(w))
        r_alight = derive_alighting_rate(p_ent, p_ext)
        horizons.append({
            "offset_h": step,
            "label": "Now" if step == 0 else f"+{step}h",
            "hour": h,
            "time_label": f"{h:02d}:00",
            "pred_entries_hr": round(p_ent, 1),
            "pred_exits_hr": round(p_ext, 1),
            "per_train_boarding": round(p_ent * (hw / 60.0), 1),
            "per_train_alighting": round(p_ext * (hw / 60.0), 1),
            "alight_rate": r_alight,
            "headway_min": hw,
        })
    return horizons


def evaluate_passenger_journey(artifact, nodes, edges, config, snapshot, start, end,
                               hour=None, day_type="auto", headway_min=None):
    """Combine live video snapshot, shortest metro route, and BMRCL EBC/anti-herding forecasts."""
    from .network import route

    # Resolve canonical station names cleanly across BMRCL spellings and network CSVs.
    alias_map = {}
    node_lines = {}
    for n in nodes:
        cname = n["station_name"].strip()
        node_lines.setdefault(cname, []).append(n["line"].strip())
        for c in [cname, n["station_code"], *n.get("alt_names", "").split("|")]:
            if c.strip():
                alias_map[norm_station(c)] = cname

    orig = alias_map.get(norm_station(start), start)
    dest = alias_map.get(norm_station(end), end)
    route_info = route(nodes, edges, orig, dest)
    stations = route_info["stations"]
    orig_canon = stations[0]
    dest_canon = stations[-1]

    # Identify interchange stops along path where consecutive nodes change line.
    node_by_id = {n["node_id"]: n for n in nodes}
    interchanges = []
    for i in range(len(route_info["nodes"]) - 1):
        u = node_by_id[route_info["nodes"][i]]
        v = node_by_id[route_info["nodes"][i + 1]]
        if u["station_name"] == v["station_name"] and u["line"] != v["line"]:
            interchanges.append({"station": u["station_name"], "from_line": u["line"], "to_line": v["line"]})

    now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
    if hour is not None:
        h_int = int(hour) % 24
        now_ist = now_ist.replace(hour=h_int, minute=0, second=0, microsecond=0)
    if day_type == "weekday" and now_ist.weekday() >= 5:
        now_ist = now_ist + timedelta(days=7 - now_ist.weekday())
    elif day_type == "weekend" and now_ist.weekday() < 5:
        now_ist = now_ist + timedelta(days=5 - now_ist.weekday())
    is_wknd = 1 if now_ist.weekday() >= 5 else 0

    # Extract live or held metrics from ran video / camera channels until next run.
    zones = snapshot.get("zones", [])
    def _eff(z):
        if not z:
            return None
        if z.get("event") and not z.get("stale"):
            return z["event"]
        return z.get("held_event")
    active_pairs = [(z, _eff(z)) for z in zones if _eff(z) is not None]
    plat_waiting = [ev["count"] for z, ev in active_pairs if z.get("kind") == "platform"]
    stair_sum = sum(ev["count"] for z, ev in active_pairs if z.get("kind") == "staircase")
    exit_sum = sum(ev["count"] for z, ev in active_pairs if z.get("kind") == "corridor")
    live_coaches = [dict(c) for c in snapshot.get("coaches", [])]
    live_cam_count = sum(1 for c in live_coaches if c.get("source") == "camera")

    # Compute live scale factor vs typical per-train station demand if platform video ran.
    orig_forecast = None
    dest_forecast = None
    od_info = None
    alight_rate = live_coaches[0].get("alight_rate", 0.25) if live_coaches else 0.25

    if artifact is not None and orig_canon in artifact["station_meta"] and dest_canon in artifact["station_meta"]:
        hw_eff = headway_min if headway_min is not None else default_headway_min(now_ist.hour, bool(is_wknd))
        base_orig = _profile_pair(artifact["profiles"], orig_canon, is_wknd, now_ist.hour)[0]
        base_wait = max(1.0, base_orig * (hw_eff / 60.0))
        live_scale = (sum(plat_waiting) / base_wait) if plat_waiting else 1.0

        orig_forecast = forecast_station_horizons(artifact, orig_canon, now_ist, headway_min, live_scale=live_scale)
        dest_forecast = forecast_station_horizons(artifact, dest_canon, now_ist, headway_min, live_scale=1.0)
        alight_rate = orig_forecast[0]["alight_rate"]

        per = hour_period(now_ist.hour)
        od_row = artifact.get("od_profiles", {}).get((orig_canon, dest_canon, is_wknd, per))
        if od_row:
            ent_now = max(1.0, orig_forecast[0]["pred_entries_hr"])
            od_info = {
                **od_row,
                "period_label": PERIOD_LABELS[per],
                "share_of_origin_pct": round(min(100.0, 100.0 * od_row["avg_hourly"] / ent_now), 1),
            }

    # Combine Live Ran Video Coach Loads (or scenario loads) with BMRCL-learned alighting rate -> EBC + Anti-Herding.
    g_cfg = config.get("guidance", {})
    p_zones = g_cfg.get("platform_zones", [])
    distances = g_cfg.get("distances", [])
    by_zone = {z["id"]: z for z in zones}
    waiting_vec = [
        (_eff(by_zone.get(pz)) or {}).get(
            "count", orig_forecast[0]["per_train_boarding"] * 0.5 if orig_forecast else 15.0
        )
        for pz in p_zones
    ]

    ebc_coaches = []
    for c in live_coaches:
        c_copy = dict(c)
        c_copy["alight_rate"] = float(alight_rate)
        c_copy["alighting_est"] = round(float(c_copy["load"]) * float(alight_rate), 1)
        c_copy["ebc"] = round(max(0.0, c_copy["capacity"] - c_copy["load"] + c_copy["alighting_est"]), 1)
        ebc_coaches.append(c_copy)

    rec_guidance = None
    best_by_platform = []
    if ebc_coaches and p_zones and distances:
        rec_guidance = guidance(
            ebc_coaches, waiting_vec, distances,
            beta=g_cfg.get("beta", 1.0),
            distance_weight=g_cfg.get("distance_weight", 0.5),
            eta=g_cfg.get("eta", 0.3),
        )
        for idx, pz in enumerate(p_zones):
            probs = rec_guidance["probabilities"][idx]
            peak_p = max(probs)
            best_i = probs.index(peak_p) if peak_p > 0 else None
            # Compare against naive "emptiest-coach-only" herding vs spread quota.
            ranked = sorted(
                [{"coach": ebc_coaches[j]["id"], "share_pct": round(probs[j] * 100), "ebc": ebc_coaches[j]["ebc"]}
                 for j in range(len(ebc_coaches)) if probs[j] > 0],
                key=lambda x: x["share_pct"], reverse=True,
            )
            best_by_platform.append({
                "platform": pz,
                "waiting": round(waiting_vec[idx], 1),
                "recommended_coach": ebc_coaches[best_i]["id"] if best_i is not None else None,
                "recommended_share_pct": round(peak_p * 100) if best_i is not None else 0,
                "distribution": ranked[:3],
            })

    return {
        "bmrcl_model_trained": artifact is not None,
        "bmrcl_engine": artifact.get("engine") if artifact else None,
        "query": {
            "start": orig_canon,
            "end": dest_canon,
            "hour": now_ist.hour,
            "time_label": f"{now_ist.hour:02d}:00 IST",
            "day_type": "Weekend" if is_wknd else "Weekday",
        },
        "route": {**route_info, "interchanges": interchanges},
        "live_inputs": {
            "active_camera_coaches": live_cam_count,
            "total_coaches": len(ebc_coaches),
            "platform_waiting_total": round(sum(plat_waiting), 1) if plat_waiting else None,
            "staircase_total": round(stair_sum, 1) if any(z.get("kind") == "staircase" for z, _ in active_pairs) else None,
            "exit_total": round(exit_sum, 1) if any(z.get("kind") == "corridor" for z, _ in active_pairs) else None,
            "alerts_count": len(snapshot.get("alerts", [])),
        },
        "bmrcl_forecast": {
            "origin": {"station": orig_canon, "horizons": orig_forecast} if orig_forecast else None,
            "destination": {"station": dest_canon, "horizons": dest_forecast} if dest_forecast else None,
            "od_pair": od_info,
            "alighting_rate": round(float(alight_rate), 4),
        },
        "ebc_and_guidance": {
            "coaches": ebc_coaches,
            "probabilities": rec_guidance["probabilities"] if rec_guidance else [],
            "effective_capacity": rec_guidance["effective_capacity"] if rec_guidance else [],
            "recommendations": best_by_platform,
        },
    }


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="Train BMRCL hourly crowd & EBC alighting forecast model")
    t.add_argument("--bmrcl-dir", default=str(DEFAULT_BMRCL_DIR))
    t.add_argument("--nodes", default=str(DEFAULT_NODES))
    t.add_argument("--out", default=str(DEFAULT_OUT))
    t.add_argument("--engine", choices=("auto", "lightgbm", "hgbr"), default="auto")
    t.add_argument("--skip-od", action="store_true", help="Skip indexing 1.27M station-pair rows")
    q = sub.add_parser("predict", help="Test a station-to-station forecast")
    q.add_argument("--model", default=str(DEFAULT_OUT))
    q.add_argument("--nodes", default=str(DEFAULT_NODES))
    q.add_argument("--edges", default=str(DEFAULT_EDGES))
    q.add_argument("--from", dest="start", required=True)
    q.add_argument("--to", dest="end", required=True)
    q.add_argument("--hour", type=int, default=9)
    a = p.parse_args()
    if a.command == "train":
        report = train_bmrcl(a.bmrcl_dir, a.nodes, a.out, a.engine, include_od=not a.skip_od)
        print(json.dumps(report, indent=2))
    else:
        from .core import load_station
        from .network import read_csv
        art = load_bmrcl_artifact(a.model)
        if art is None:
            raise FileNotFoundError(f"Model not found: {a.model}")
        cfg_p = Path("config/station_channels.json") if Path("config/station_channels.json").is_file() else Path("config/station.json")
        cfg = load_station(cfg_p)
        fake_snap = {"zones": [], "coaches": cfg.get("guidance", {}).get("coaches", []), "alerts": []}
        res = evaluate_passenger_journey(art, read_csv(a.nodes), read_csv(a.edges), cfg, fake_snap, a.start, a.end, hour=a.hour)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
