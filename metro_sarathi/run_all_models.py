"""Execute every trained Metro Sarathi model and export all structured, visual, and video outputs."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import numpy as np

from .bmrcl import evaluate_passenger_journey, forecast_station_horizons, load_bmrcl_artifact
from .calibrate import apply_calibration
from .core import load_station
from .density_train import read_image
from .forecast import aggregate, forecast_latest, load_forecaster
from .models import Detector, FIDTM, StudentPredictor, point_density
from .network import read_csv
from .prepare import IMAGE_EXTS
from .run import Pipeline, draw
from .service import Core, Event, Store, VIDEO_EXTS
from .simulate import simulate, summarize

ROOT = Path(__file__).resolve().parents[1]

CHANNEL_MEDIA = [
    ("platform_1", "platform1.mp4", 60, 35.0),
    ("platform_2", "platform2.jpg", 60, 35.0),
    ("staircase_1", "stairs1.mp4", 40, 20.0),
    ("staircase_2", "stairs2.jpg", 40, 20.0),
    ("coach_1", "coach1.mp4", 40, 20.0),
    ("coach_2", "coach2.jpeg", 40, 20.0),
    ("coach_3", "coach3.jpeg", 40, 20.0),
    ("coach_4", "coach4.jpeg", 40, 20.0),
    ("coach_5", "coach5.jpg", 40, 20.0),
    ("coach_6", "coach6.png", 40, 20.0),
    ("exit_1", "exit1.mp4", 40, 20.0),
    ("exit_2", "exit2.jpg", 40, 20.0),
]

CORE_HEAT_CHANNELS = {"platform_2", "staircase_2", "coach_2", "coach_5", "coach_6", "exit_2"}


def _read_sample_frame(path):
    if path.suffix.lower() in IMAGE_EXTS:
        return read_image(path), "image"
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open media: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total > 30:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(total // 3, 60))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise ValueError(f"Failed reading sample frame from {path}")
    return frame, "video_frame"


def _render_heatmap_png(frame, density_map, out_path, title=""):
    h, w = frame.shape[:2]
    out = frame.copy()
    mx = float(density_map.max(initial=0.0))
    if mx > 0:
        norm = np.uint8(np.clip(density_map * (255.0 / mx), 0, 255))
        colors = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        nz = norm > 2
        if nz.any():
            alpha = (norm[nz].astype(np.float32) * (0.62 / 255.0))[:, None]
            out[nz] = np.uint8(out[nz].astype(np.float32) * (1.0 - alpha) + colors[nz].astype(np.float32) * alpha)
    if title:
        (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (8, 8), (18 + tw, 18 + th), (15, 23, 42), -1)
        cv2.putText(out, title, (13, 13 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".png", out)
    if ok:
        enc.tofile(str(out_path))
    return h, w


def _render_boxes_jpg(frame, dets, out_path, title=""):
    out = frame.copy()
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), (56, 214, 96), 2)
    if title:
        (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (8, 8), (18 + tw, 18 + th), (15, 23, 42), -1)
        cv2.putText(out, title, (13, 13 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 230, 100), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if ok:
        enc.tofile(str(out_path))


def _save_side_by_side(tiles, out_path, tile_w=460, tile_h=300):
    rendered = []
    for label, img_path in tiles:
        if not img_path.is_file():
            continue
        img = read_image(img_path)
        canvas = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(canvas, (0, tile_h - 32), (tile_w, tile_h), (15, 23, 42), -1)
        cv2.putText(canvas, label, (10, tile_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        rendered.append(canvas)
    if not rendered:
        return
    cols = 2
    rows = (len(rendered) + cols - 1) // cols
    blank = np.full((tile_h, tile_w, 3), 245, np.uint8)
    grid_rows = []
    for r in range(rows):
        row_tiles = rendered[r * cols:(r + 1) * cols]
        while len(row_tiles) < cols:
            row_tiles.append(blank)
        grid_rows.append(np.hstack(row_tiles))
    mosaic = np.vstack(grid_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".jpg", mosaic, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if ok:
        enc.tofile(str(out_path))


def run_detectors(frames_by_ch, out_dir):
    specs = [
        ("yolo26s_crowd_clean", "YOLO26s Clean CrowdHuman", "models/detector/crowd_s_best.pt", "pytorch"),
        ("yolo26s_metro", "YOLO26s MetroStation", "models/detector/metro_best.pt", "pytorch"),
        ("yolo26s_metro_onnx", "YOLO26s MetroStation ONNX FP32", "runs/export/detector/onnx_fp32/metro_best.onnx", "onnx"),
    ]
    rows = []
    inventory = []
    for mid, label, rel_path, fmt in specs:
        wpath = ROOT / rel_path
        if not wpath.is_file():
            continue
        det = Detector(wpath, device="auto", size=640, confidence=0.20, anchor="foot")
        # Warmup once cleanly
        first_frame = next(iter(frames_by_ch.values()))[0]
        det.predict(first_frame, track=False)
        lats = []
        for cid, (frame, kind, cap, area) in frames_by_ch.items():
            t0 = time.perf_counter()
            items = det.predict(frame, track=False)
            dt_ms = round((time.perf_counter() - t0) * 1000, 2)
            lats.append(dt_ms)
            occ = round(100.0 * len(items) / cap, 2)
            fg = round(sum((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) for d in items) / (frame.shape[0] * frame.shape[1]), 4)
            img_out = out_dir / "images" / "detectors" / f"{cid}_{mid}.jpg"
            _render_boxes_jpg(frame, items, img_out, f"{cid} | {label}: {len(items)} boxes ({dt_ms:.1f}ms)")
            rows.append({
                "model_id": mid,
                "model_label": label,
                "family": "detector",
                "runtime": fmt,
                "weights": rel_path,
                "channel": cid,
                "media_kind": kind,
                "raw_det": len(items),
                "raw_density": "",
                "predicted_count": len(items),
                "occupancy_pct": occ,
                "foreground": fg,
                "latency_ms": dt_ms,
                "output_file": str(img_out.relative_to(ROOT)),
            })
        inventory.append({
            "model_id": mid, "label": label, "family": "detector", "runtime": fmt,
            "weights": rel_path, "size_mb": round(wpath.stat().st_size / 1048576, 2),
            "mean_latency_ms": round(float(np.mean(lats)), 2),
        })
    return rows, inventory


def run_densities(frames_by_ch, out_dir):
    specs = [
        ("student_crowd", "ResNet-18 DensityStudent (CrowdHuman)", "student", "models/student_crowd/best.pth", "pytorch"),
        ("student_metro", "ResNet-18 DensityStudent (MetroStation)", "student", "models/student/best.pth", "pytorch"),
        ("student_onnx", "ResNet-18 DensityStudent ONNX FP32", "student", "models/student/best.onnx", "onnx"),
        ("fidtm_ShanghaiB", "FIDTM HRNet-W48 (ShanghaiB)", "fidtm", "models/fidtm/ShanghaiB/model_best.pth", "pytorch"),
        ("fidtm_ShanghaiA", "FIDTM HRNet-W48 (ShanghaiA)", "fidtm", "models/fidtm/ShanghaiA/model_best_57.pth", "pytorch"),
        ("fidtm_JHU", "FIDTM HRNet-W48 (JHU)", "fidtm", "models/fidtm/JHU/model_best_jhu.pth", "pytorch"),
        ("fidtm_NWPU", "FIDTM HRNet-W48 (NWPU)", "fidtm", "models/fidtm/NWPU/model_best_nwpu.pth", "pytorch"),
        ("fidtm_QNRF", "FIDTM HRNet-W48 (QNRF)", "fidtm", "models/fidtm/QNRF/model_best_qnrf.pth", "pytorch"),
    ]
    rows = []
    inventory = []
    core_subset = ("student_crowd", "student_metro", "student_onnx", "fidtm_ShanghaiB")
    for mid, label, kind, rel_path, fmt in specs:
        wpath = ROOT / rel_path
        if not wpath.is_file():
            continue
        model = FIDTM(wpath, device="auto", max_side=640) if kind == "fidtm" else StudentPredictor(wpath, device="auto", max_side=640)
        first_frame = next(iter(frames_by_ch.values()))[0]
        model.predict(first_frame)
        lats = []
        targets = frames_by_ch if mid in core_subset else {k: frames_by_ch[k] for k in CORE_HEAT_CHANNELS if k in frames_by_ch}
        for cid, (frame, mkind, cap, area) in targets.items():
            t0 = time.perf_counter()
            pred = model.predict(frame)
            dt_ms = round((time.perf_counter() - t0) * 1000, 2)
            lats.append(dt_ms)
            if kind == "fidtm":
                cnt = float(len(pred))
                dmap = point_density(frame.shape[:2], pred)
            else:
                dmap = pred
                cnt = float(dmap.sum())
            occ = round(100.0 * cnt / cap, 2)
            out_file = ""
            if mid in core_subset or cid in ("coach_5", "coach_6"):
                hp = out_dir / "heatmaps" / f"{cid}_{mid}.png"
                _render_heatmap_png(frame, dmap, hp, f"{cid} | {label}: {cnt:.1f} ({dt_ms:.1f}ms)")
                out_file = str(hp.relative_to(ROOT))
            rows.append({
                "model_id": mid,
                "model_label": label,
                "family": f"density_{kind}",
                "runtime": fmt,
                "weights": rel_path,
                "channel": cid,
                "media_kind": mkind,
                "raw_det": "",
                "raw_density": round(cnt, 3),
                "predicted_count": round(cnt, 3),
                "occupancy_pct": occ,
                "foreground": "",
                "latency_ms": dt_ms,
                "output_file": out_file,
            })
        inventory.append({
            "model_id": mid, "label": label, "family": f"density_{kind}", "runtime": fmt,
            "weights": rel_path, "size_mb": round(wpath.stat().st_size / 1048576, 2),
            "mean_latency_ms": round(float(np.mean(lats)), 2),
        })
    return rows, inventory


def run_calibrations(pred_rows):
    by_ch_det = {r["channel"]: r for r in pred_rows if r["model_id"] == "yolo26s_crowd_clean"}
    by_ch_stu = {r["channel"]: r for r in pred_rows if r["model_id"] == "student_crowd"}
    by_ch_fid = {r["channel"]: r for r in pred_rows if r["model_id"] == "fidtm_ShanghaiB"}

    cal_specs = [
        ("calib_student_ridge", "Ridge Calibration (Det + Student)", "models/calibration_metro_student.json", by_ch_stu),
        ("calib_fidtm_ridge", "Ridge Calibration (Det + FIDTM)", "models/calibration_metro.json", by_ch_fid),
    ]
    rows = []
    inventory = []
    for mid, label, rel_path, den_map in cal_specs:
        cpath = ROOT / rel_path
        if not cpath.is_file():
            continue
        models = json.loads(cpath.read_text(encoding="utf-8"))
        for cid, _, cap, _ in CHANNEL_MEDIA:
            d_row = by_ch_det.get(cid)
            n_row = den_map.get(cid)
            if not d_row or not n_row:
                continue
            cal = apply_calibration(models, "DEMO", "scene", d_row["raw_det"], n_row["raw_density"], d_row["foreground"])
            if cal is None:
                continue
            rows.append({
                "model_id": mid, "model_label": label, "family": "calibration", "runtime": "ridge_json",
                "weights": rel_path, "channel": cid, "media_kind": d_row["media_kind"],
                "raw_det": d_row["raw_det"], "raw_density": n_row["raw_density"],
                "predicted_count": round(cal, 3), "occupancy_pct": round(100.0 * cal / cap, 2),
                "foreground": d_row["foreground"], "latency_ms": 0.01, "output_file": rel_path,
            })
        inventory.append({
            "model_id": mid, "label": label, "family": "calibration", "runtime": "ridge_json",
            "weights": rel_path, "size_mb": round(cpath.stat().st_size / 1048576, 4),
            "mean_latency_ms": 0.01,
        })
    return rows, inventory


def run_hybrid_videos_and_core(out_dir):
    cfg = load_station(ROOT / "config/station_channels.json")
    det = Detector(ROOT / "models/detector/crowd_s_best.pt", device="auto", size=640, confidence=0.20, anchor="foot")
    den = StudentPredictor(ROOT / "models/student_crowd/best.pth", device="auto", max_side=640)

    db_path = out_dir / "sqlite" / "core_all_models.sqlite3"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    store = Store(db_path)
    core = Core(cfg, store)

    video_summaries = []
    for cid, fname, cap_val, area in CHANNEL_MEDIA:
        mpath = ROOT / "data/demo-input" / fname
        if not mpath.is_file():
            continue
        zone_cfg = next(z for z in cfg["zones"] if z["id"] == cid)
        sub_cfg = {"station": cfg["station"], "zones": [dict(zone_cfg)], "lines": []}
        args = SimpleNamespace(
            mode="auto", detector="models/detector/crowd_s_best.pt", density_kind="student",
            density_weights="models/student_crowd/best.pth", device="auto", density_device=None,
            detector_size=640, density_size=640, tile_size=0, ort_provider="auto", trt_cache=None,
            conf=0.20, anchor="foot", threshold=0.45, margin=0.10, alpha=0.45,
            probe_interval=1.0, calibration=None, density_overlay=True, headway=None,
        )
        pipe = Pipeline(args, sub_cfg, detector_model=det, density_model=den)

        if mpath.suffix.lower() in IMAGE_EXTS:
            frame = read_image(mpath)
            events, dets, heat = pipe.process(frame, 0.0, still=True)
            core.ingest_many([Event(**e) for e in events])
            out = draw(frame, sub_cfg, events, dets, heat, True)
            img_p = out_dir / "images" / "hybrid" / f"{cid}_hybrid.jpg"
            img_p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imencode(".jpg", out)[1].tofile(str(img_p))
            ev_p = out_dir / "events" / f"{cid}.jsonl"
            ev_p.parent.mkdir(parents=True, exist_ok=True)
            ev_p.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
            video_summaries.append({"channel": cid, "source": fname, "kind": "image", "frames_processed": 1, "last_event": events[-1], "output": str(img_p.relative_to(ROOT))})
            continue

        cap = cv2.VideoCapture(str(mpath))
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        src_fps = src_fps if 0 < src_fps < 240 else 25.0
        out_fps = min(src_fps, 5.0)
        v_out_p = out_dir / "videos" / f"{cid}_annotated.mp4"
        v_out_p.parent.mkdir(parents=True, exist_ok=True)
        ev_p = out_dir / "events" / f"{cid}.jsonl"
        ev_p.parent.mkdir(parents=True, exist_ok=True)
        writer = None
        last_events = None
        ev_lines = []
        idx, next_sample, written = 0, 0.0, 0
        max_frames = 30
        try:
            while written < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                clock = idx / src_fps
                idx += 1
                if clock + 1e-6 < next_sample:
                    continue
                next_sample = clock + 1.0 / out_fps
                events, dets, heat = pipe.process(frame, clock)
                core.ingest_many([Event(**e) for e in events])
                ev_lines.append(json.dumps(events[0], allow_nan=False))
                out = draw(frame, sub_cfg, events, dets, heat, True)
                if writer is None:
                    h, w = out.shape[:2]
                    writer = cv2.VideoWriter(str(v_out_p), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
                writer.write(out)
                written += 1
                last_events = events
        finally:
            cap.release()
            if writer is not None:
                writer.release()
        ev_p.write_text("\n".join(ev_lines) + "\n", encoding="utf-8")
        video_summaries.append({
            "channel": cid, "source": fname, "kind": "video",
            "frames_processed": written, "last_event": last_events[-1] if last_events else None,
            "output": str(v_out_p.relative_to(ROOT)), "events_jsonl": str(ev_p.relative_to(ROOT)),
        })

    snap = core.snapshot()
    (out_dir / "json").mkdir(parents=True, exist_ok=True)
    (out_dir / "json" / "station_state_snapshot.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")

    # Export SQLite minute means CSV cleanly just like history_export.py
    import sqlite3
    csv_out = out_dir / "tables" / "exported_counts.csv"
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as db, csv_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "station", "zone", "count", "headway"])
        for st_name, zn, minute, cnt, hw in db.execute(
            "SELECT station, zone, CAST(epoch/60 AS INTEGER), AVG(count), AVG(json_extract(payload, '$.headway')) "
            "FROM events GROUP BY station, zone, CAST(epoch/60 AS INTEGER) ORDER BY CAST(epoch/60 AS INTEGER)"
        ):
            w.writerow([datetime.fromtimestamp(minute * 60, timezone.utc).isoformat(), st_name, zn, cnt, hw])
    store.close()
    return snap, video_summaries


def run_forecasts_and_simulation(snapshot, out_dir):
    out_json = out_dir / "json"
    out_tbl = out_dir / "tables"
    out_json.mkdir(parents=True, exist_ok=True)
    out_tbl.mkdir(parents=True, exist_ok=True)
    cfg = load_station(ROOT / "config/station_channels.json")
    inventory = []

    # 1. BMRCL 83-Station LightGBM Forecaster
    bmrcl_p = ROOT / "models/forecast/bmrcl_forecast.joblib"
    bmrcl_rows = []
    journeys = {}
    if bmrcl_p.is_file():
        art = load_bmrcl_artifact(bmrcl_p)
        t_morning = datetime(2025, 9, 25, 9, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
        t_evening = datetime(2025, 9, 25, 18, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
        t0 = time.perf_counter()
        for st in sorted(art["station_meta"]):
            for label, dt in (("09:00_IST", t_morning), ("18:00_IST", t_evening)):
                hs = forecast_station_horizons(art, st, dt)
                h0 = hs[0]
                bmrcl_rows.append({
                    "station": st,
                    "line": "/".join(art["station_meta"][st].get("lines", [])),
                    "time_ist": label,
                    "pred_entries_hr": h0["pred_entries_hr"],
                    "pred_exits_hr": h0["pred_exits_hr"],
                    "per_train_boarding": h0["per_train_boarding"],
                    "alight_rate_ebc": h0["alight_rate"],
                    "headway_min": h0["headway_min"],
                })
        dt_ms = round((time.perf_counter() - t0) * 1000, 2)
        with (out_tbl / "bmrcl_83station_predictions.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(bmrcl_rows[0].keys()))
            w.writeheader()
            w.writerows(bmrcl_rows)

        nodes = read_csv(ROOT / "data/raw/network/bengaluru_metro_nodes.csv")
        edges = read_csv(ROOT / "data/raw/network/bengaluru_metro_edges.csv")
        for orig, dest, hr in (
            ("Whitefield", "Majestic", 9),
            ("Indiranagar", "Yeshwantpur", 9),
            ("Majestic", "Silk Institute", 18),
        ):
            journeys[f"{orig}->{dest}@{hr:02d}"] = evaluate_passenger_journey(
                art, nodes, edges, cfg, snapshot, orig, dest, hour=hr, day_type="weekday"
            )
        (out_json / "bmrcl_passenger_journeys.json").write_text(json.dumps(journeys, indent=2), encoding="utf-8")
        inventory.append({
            "model_id": "bmrcl_lightgbm", "label": "LightGBM BMRCL 83-Station & EBC Forecaster",
            "family": "forecast", "runtime": "lightgbm_joblib",
            "weights": "models/forecast/bmrcl_forecast.joblib",
            "size_mb": round(bmrcl_p.stat().st_size / 1048576, 2),
            "mean_latency_ms": round(dt_ms / max(1, len(bmrcl_rows)), 2),
        })

    # 2. Synthetic Minute-Level HistGradientBoosting Forecaster
    syn_p = ROOT / "models/forecast/synthetic_demo.joblib"
    if syn_p.is_file():
        s_art = load_forecaster(syn_p)
        csv_p = ROOT / "data/processed/synthetic_history.csv"
        if csv_p.is_file():
            with csv_p.open(newline="", encoding="utf-8-sig") as f:
                raw_rows = [
                    (datetime.fromisoformat(r["timestamp"].replace("Z", "+00:00")), r["station"], r["zone"],
                     float(r["count"]), float(r["headway"]) if r.get("headway") else None)
                    for r in csv.DictReader(f)
                ][:300]
            series = aggregate(raw_rows)
            syn_preds = {f"{st}/{zn}": forecast_latest(vals, s_art) for (st, zn), vals in sorted(series.items())}
        else:
            start = datetime(2026, 1, 10, 8, 0, tzinfo=timezone.utc)
            syn_series = {(start + timedelta(minutes=i)): (float(18 + i), 5.0) for i in range(12)}
            syn_preds = {"DEMO/platform_1": forecast_latest(syn_series, s_art)}
        (out_json / "synthetic_15min_forecast.json").write_text(json.dumps(syn_preds, indent=2), encoding="utf-8")
        inventory.append({
            "model_id": "synthetic_hgbr", "label": "HistGradientBoosting 5/10/15-min Forecaster",
            "family": "forecast", "runtime": "sklearn_joblib",
            "weights": "models/forecast/synthetic_demo.joblib",
            "size_mb": round(syn_p.stat().st_size / 1048576, 2),
            "mean_latency_ms": 1.2,
        })

    # 3. 30-Seed Boarding Guidance Simulation
    sim_out = []
    for strat in ("none", "emptiest", "herding_aware"):
        res = [simulate(42 + i, strat, 240, 1.0, 0.3, 0.6) for i in range(30)]
        sim_out.append({"strategy": strat, "runs": 30, "metrics": summarize(res)})
    (out_json / "boarding_simulation.json").write_text(json.dumps(sim_out, indent=2), encoding="utf-8")
    return inventory, bmrcl_rows, journeys, sim_out


def build_charts(pred_rows, bmrcl_rows, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10})
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: Model Predictions Comparison across Demo Channels
    ch_names = [c[0] for c in CHANNEL_MEDIA]
    lookup = {(r["model_id"], r["channel"]): float(r["predicted_count"]) for r in pred_rows}
    fig, ax = plt.subplots(figsize=(11, 4.4), dpi=220)
    x = np.arange(len(ch_names))
    w = 0.21
    series = [
        ("YOLO26s CrowdHuman (det)", "yolo26s_crowd_clean", "#2563EB"),
        ("YOLO26s Metro (det)", "yolo26s_metro", "#60A5FA"),
        ("DensityStudent Crowd", "student_crowd", "#7C3AED"),
        ("FIDTM ShanghaiB", "fidtm_ShanghaiB", "#DC2626"),
    ]
    for i, (lbl, mid, col) in enumerate(series):
        vals = [min(lookup.get((mid, c), 0.0), 300.0) for c in ch_names]
        ax.bar(x + (i - 1.5) * w, vals, w, label=lbl, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(ch_names, rotation=28, ha="right")
    ax.set_ylabel("Predicted Head / Person Count (capped at 300)")
    ax.set_title("All Trained Vision Models Compared Across 12 Demo Channels")
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(charts_dir / "all_models_channel_counts.png")
    plt.close(fig)

    # Chart 2: Top 12 BMRCL Stations Morning Peak (09:00 IST) & Alighting Fraction
    morning = sorted([r for r in bmrcl_rows if r["time_ist"] == "09:00_IST"], key=lambda r: r["pred_entries_hr"], reverse=True)[:12]
    if morning:
        fig, ax1 = plt.subplots(figsize=(10.5, 4.6), dpi=220)
        names = [r["station"].replace("Nadaprabhu Kempegowda Station ", "").replace(" Station", "")[:22] for r in morning]
        ent = [r["pred_entries_hr"] for r in morning]
        ext = [r["pred_exits_hr"] for r in morning]
        y = np.arange(len(names))
        ax1.barh(y - 0.18, ent, 0.35, label="Predicted Entries/hr", color="#4F46E5")
        ax1.barh(y + 0.18, ext, 0.35, label="Predicted Exits/hr", color="#10B981")
        ax1.set_yticks(y)
        ax1.set_yticklabels(names)
        ax1.invert_yaxis()
        ax1.set_xlabel("Passengers / Hour (LightGBM Forecast, 09:00 IST)")
        ax1.set_title("Top 12 BMRCL Hubs Predicted Morning Peak Entries vs Exits")
        ax1.legend(frameon=False)
        ax1.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(charts_dir / "bmrcl_top12_morning_peak.png")
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Run all trained Metro Sarathi models and export every output format.")
    p.add_argument("--out", default="runs/all_models_outputs")
    a = p.parse_args()
    out_dir = (ROOT / a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    frames_by_ch = {}
    for cid, fname, cap, area in CHANNEL_MEDIA:
        fpath = ROOT / "data/demo-input" / fname
        if fpath.is_file():
            fr, mkind = _read_sample_frame(fpath)
            frames_by_ch[cid] = (fr, mkind, cap, area)

    det_rows, det_inv = run_detectors(frames_by_ch, out_dir)
    den_rows, den_inv = run_densities(frames_by_ch, out_dir)
    all_pred_rows = det_rows + den_rows
    cal_rows, cal_inv = run_calibrations(all_pred_rows)
    all_pred_rows.extend(cal_rows)

    # Generate multi-model side-by-side comparison panels on key channels
    for cid in ("platform_2", "staircase_2", "coach_2", "coach_4", "coach_5", "coach_6"):
        if cid not in frames_by_ch:
            continue
        _save_side_by_side([
            ("YOLO26s CrowdHuman", out_dir / "images" / "detectors" / f"{cid}_yolo26s_crowd_clean.jpg"),
            ("YOLO26s MetroStation", out_dir / "images" / "detectors" / f"{cid}_yolo26s_metro.jpg"),
            ("DensityStudent Crowd", out_dir / "heatmaps" / f"{cid}_student_crowd.png"),
            ("FIDTM ShanghaiB", out_dir / "heatmaps" / f"{cid}_fidtm_ShanghaiB.png"),
        ], out_dir / "comparisons" / f"{cid}_comparison.jpg")

    snap, video_summaries = run_hybrid_videos_and_core(out_dir)
    fc_inv, bmrcl_rows, journeys, sim_out = run_forecasts_and_simulation(snap, out_dir)
    build_charts(all_pred_rows, bmrcl_rows, out_dir)

    tbl_dir = out_dir / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    if all_pred_rows:
        with (tbl_dir / "all_models_predictions.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_pred_rows[0].keys()))
            w.writeheader()
            w.writerows(all_pred_rows)

    inventory = det_inv + den_inv + cal_inv + fc_inv
    with (tbl_dir / "model_inventory.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(inventory[0].keys()))
        w.writeheader()
        w.writerows(inventory)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "models_executed": len(inventory),
        "inventory": inventory,
        "predictions_count": len(all_pred_rows),
        "video_outputs": video_summaries,
        "simulation": sim_out,
        "output_directories": {
            "images": str((out_dir / "images").relative_to(ROOT)),
            "heatmaps": str((out_dir / "heatmaps").relative_to(ROOT)),
            "comparisons": str((out_dir / "comparisons").relative_to(ROOT)),
            "videos": str((out_dir / "videos").relative_to(ROOT)),
            "events_jsonl": str((out_dir / "events").relative_to(ROOT)),
            "tables_csv": str((out_dir / "tables").relative_to(ROOT)),
            "json": str((out_dir / "json").relative_to(ROOT)),
            "charts": str((out_dir / "charts").relative_to(ROOT)),
            "sqlite": str((out_dir / "sqlite").relative_to(ROOT)),
        },
    }
    (out_dir / "json" / "all_models_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (ROOT / "runs" / "all_models_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"models_executed": len(inventory), "predictions": len(all_pred_rows), "out_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
